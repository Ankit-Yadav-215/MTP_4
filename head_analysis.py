import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cosine
from torchvision import transforms

# ==========================================
# 1. CLASSICAL CV: TEXTURE & LANDMARKS
# ==========================================

def build_gabor_filters():
    """Builds a bank of Gabor filters to isolate hair/beard strands."""
    filters = []
    ksize = 21
    for theta in np.arange(0, np.pi, np.pi / 6):
        kern = cv2.getGaborKernel((ksize, ksize), 4.0, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
        kern /= 1.5 * kern.sum()
        filters.append(kern)
    return filters

def apply_texture_filter(img_crop, filters):
    """Applies the Gabor filter bank to highlight hair textures and flatten skin."""
    gray_crop = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    texture_img = np.zeros_like(gray_crop)
    for kern in filters:
        filtered = cv2.filter2D(gray_crop, cv2.CV_8UC3, kern)
        np.maximum(texture_img, filtered, texture_img)
    return texture_img

def extract_head_regions(head_crop):
    """
    Uses MediaPipe Face Mesh to find exact coordinates for the Hair and Beard.
    Returns the specific image crops for just the hair and just the beard.
    """
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
    
    h, w = head_crop.shape[:2]
    rgb_crop = cv2.cvtColor(head_crop, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_crop)
    
    regions = {"hair": None, "beard": None}
    
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        
        # --- Beard Extraction ---
        # Map the jawline (points 152 is the chin, 132/361 are the sides)
        # We create a bounding box around the lower third of the face
        chin_y = int(landmarks[152].y * h)
        left_jaw_x = int(landmarks[132].x * w)
        right_jaw_x = int(landmarks[361].x * w)
        nose_y = int(landmarks[2].y * h) # Start beard check below the nose
        
        # Expand the box slightly to catch thick beards
        beard_y1 = max(0, nose_y)
        beard_y2 = min(h, chin_y + int(h * 0.1))
        beard_x1 = max(0, left_jaw_x - int(w * 0.05))
        beard_x2 = min(w, right_jaw_x + int(w * 0.05))
        
        if beard_x2 > beard_x1 and beard_y2 > beard_y1:
            regions["beard"] = head_crop[beard_y1:beard_y2, beard_x1:beard_x2]
            
        # --- Top/Side Hair Extraction ---
        # Map the forehead (point 10 is the top of the forehead)
        forehead_y = int(landmarks[10].y * h)
        left_ear_x = int(landmarks[234].x * w)
        right_ear_x = int(landmarks[454].x * w)
        
        # Bounding box for everything above the forehead and around the sides
        hair_y1 = max(0, int(forehead_y - (h * 0.25))) # Go up to capture hair volume
        hair_y2 = max(0, forehead_y + int(h * 0.05))
        hair_x1 = max(0, left_ear_x - int(w * 0.1))
        hair_x2 = min(w, right_ear_x + int(w * 0.1))
        
        if hair_x2 > hair_x1 and hair_y2 > hair_y1:
            regions["hair"] = head_crop[hair_y1:hair_y2, hair_x1:hair_x2]

    return regions

# ==========================================
# 2. DEEP LEARNING: EMBEDDING NETWORK
# ==========================================

class GroomingEmbeddingNet(nn.Module):
    """A tiny Custom CNN that outputs a 128-dimensional mathematical signature."""
    def __init__(self):
        super(GroomingEmbeddingNet, self).__init__()
        # Input channels = 1 (Grayscale Gabor/Laplacian/Sobel output)
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1) 
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        
        self.fc1 = nn.Linear(64 * 8 * 8, 128) # 64x64 image reduced to 8x8

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 64 * 8 * 8)
        embedding = self.fc1(x)
        return F.normalize(embedding, p=2, dim=1) # Crucial for Cosine Similarity

def get_embedding(filtered_crop, model, device):
    """Converts a filtered image crop into a 128-d vector."""
    if filtered_crop is None or filtered_crop.size == 0:
        return None
        
    img_resized = cv2.resize(filtered_crop, (64, 64))
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    input_tensor = transform(img_resized).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        embedding = model(input_tensor).cpu().numpy()
    return embedding

# ==========================================
# 3. LOGIC: DYNAMIC MATCHING
# ==========================================

def verify_compliance(live_embedding, master_profile, threshold=0.85):
    """Compares the live embedding against the client's master standard."""
    if live_embedding is None or master_profile is None:
        return False, 0.0
        
    # Cosine distance: 0 means identical, 2 means completely opposite
    dist = cosine(master_profile.flatten(), live_embedding.flatten())
    similarity = 1 - dist
    
    is_compliant = similarity >= threshold
    return is_compliant, similarity

# ==========================================
# 4. MAIN EXECUTION PIPELINE
# ==========================================
if __name__ == "__main__":
    import os
    import glob
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize the AI Model
    model = GroomingEmbeddingNet().to(device)
    
    # Load the trained weights if they exist
    weights_path = "trained_hair_embedder.pth"
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        print(f"Successfully loaded trained weights from '{weights_path}'")
    else:
        print(f"Warning: '{weights_path}' not found! The model is using untrained random weights. Please run train_model.py first.")
        
    model.eval() # CRITICAL: Sets it to evaluation mode, freezing the weights
    
    # 2. Build the Gabor Filters
    gabor_bank = build_gabor_filters()
    
    # --- PROFILING IDEAL MASTER STANDARDS ---
    crew_cut_dir = os.path.join("hair", "crew cut")
    print(f"Loading Client's Approved Grooming Standards from '{crew_cut_dir}'...")
    
    ideal_hair_embeddings = []
    ideal_beard_embeddings = []

    if os.path.exists(crew_cut_dir):
        for img_path in glob.glob(os.path.join(crew_cut_dir, "*.*")):
            img = cv2.imread(img_path)
            if img is not None:
                regions = extract_head_regions(img)
                
                # Hair
                hair_crop = regions.get("hair")
                if hair_crop is not None and hair_crop.size > 0:
                    filtered_hair = apply_texture_filter(hair_crop, gabor_bank)
                    emb = get_embedding(filtered_hair, model, device)
                    if emb is not None:
                        ideal_hair_embeddings.append(emb)

                # Beard
                beard_crop = regions.get("beard")
                if beard_crop is not None and beard_crop.size > 0:
                    filtered_beard = apply_texture_filter(beard_crop, gabor_bank)
                    emb = get_embedding(filtered_beard, model, device)
                    if emb is not None:
                        ideal_beard_embeddings.append(emb)
    else:
        print(f"Directory '{crew_cut_dir}' not found.")
    
    if ideal_hair_embeddings:
        master_hair_profile = np.mean(ideal_hair_embeddings, axis=0)
        print(f"Created master hair profile from {len(ideal_hair_embeddings)} samples.")
    else:
        print("Warning: No valid hair embeddings found in 'crew cut', using random.")
        master_hair_profile = np.random.rand(1, 128) 
        
    if ideal_beard_embeddings:
        master_beard_profile = np.mean(ideal_beard_embeddings, axis=0)
        print(f"Created master beard profile from {len(ideal_beard_embeddings)} samples.")
    else:
        print("Warning: No valid beard embeddings found in 'crew cut', using random.")
        master_beard_profile = np.random.rand(1, 128)
    
    # --- TESTING PIPELINE ---
    test_dir = os.path.join("hair", "test images")
    print(f"\nProcessing Testing Images in '{test_dir}'...")

    if os.path.exists(test_dir):
        test_images = glob.glob(os.path.join(test_dir, "*.*"))
        if not test_images:
            print(f"No images found in '{test_dir}'.")
            
        for img_path in test_images:
            head_crop = cv2.imread(img_path) 
            if head_crop is not None:
                print(f"\n--- Testing Image: {os.path.basename(img_path)} ---")
                
                # Step A: Find the anatomical regions
                regions = extract_head_regions(head_crop)
                
                for region_name in ["hair", "beard"]:
                    crop = regions.get(region_name)
                    if crop is not None and crop.size > 0:
                        # Step B: Apply Texture Filter 
                        filtered_texture = apply_texture_filter(crop, gabor_bank)
                        
                        # Step C: Extract Deep Learning Embedding
                        live_embedding = get_embedding(filtered_texture, model, device)
                        
                        # Step D: Compare against Standard 
                        master_profile = master_hair_profile if region_name == "hair" else master_beard_profile
                        
                        is_compliant, score = verify_compliance(live_embedding, master_profile, threshold=0.82)
                        
                        status = "PASS" if is_compliant else "FAIL"
                        print(f"[{region_name.upper()}] Status: {status} | Similarity Score: {score*100:.1f}%")
                        
                        # Show original crop and preprocessed crop together for visualization
                        cv2.imshow(f"Original {region_name.capitalize()}", crop)
                        cv2.imshow(f"Preprocessed {region_name.capitalize()}", filtered_texture)
                        
                # Debug output to verify the filters are working
                cv2.imshow("Test Image", head_crop)
                cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"Please provide a valid '{test_dir}' directory to run the tests.")
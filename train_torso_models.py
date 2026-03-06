import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
import random
import cv2
import numpy as np
from PIL import Image
from head_analysis import GroomingEmbeddingNet 
from torso_analysis import extract_wrinkle_map, extract_collar_geometry

class TripletTorsoDataset(Dataset):
    def __init__(self, compliant_dir, non_compliant_dir, process_type, transform=None):

        self.compliant_images = self._get_all_images(compliant_dir)
        self.non_compliant_images = self._get_all_images(non_compliant_dir)
        
        self.process_type = process_type
        self.transform = transform
        
    def _get_all_images(self, directory):
        images = []
        for root, _, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    images.append(os.path.join(root, file))
        return images

    def __len__(self):
        return len(self.compliant_images)
        
    def _load_and_preprocess(self, path):
        img = cv2.imread(path)
        if img is None:
            # Fallback black image if loading fails
            return Image.fromarray(np.zeros((64, 64), dtype=np.uint8))
            
        img = cv2.resize(img, (400, 400)) # Standardize size before processing
        
        if self.process_type == "wrinkle":
            processed_map, _ = extract_wrinkle_map(img)
        elif self.process_type == "collar":
            processed_map = extract_collar_geometry(img)
        else:
            processed_map = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
        # Convert OpenCV numpy array to PIL Image for torchvision transforms
        return Image.fromarray(processed_map).convert('L')

    def __getitem__(self, idx):
        # 1. ANCHOR: Pick a compliant image
        anchor_path = self.compliant_images[idx]
        
        # 2. POSITIVE: Pick a DIFFERENT compliant image (or the same if only 1 exists)
        positive_path = random.choice(self.compliant_images)
        if len(self.compliant_images) > 1:
            while positive_path == anchor_path: 
                positive_path = random.choice(self.compliant_images)
            
        # 3. NEGATIVE: Pick a non-compliant image
        negative_path = random.choice(self.non_compliant_images)

        # Load and dynamically preprocess
        anchor_img = self._load_and_preprocess(anchor_path)
        positive_img = self._load_and_preprocess(positive_path)
        negative_img = self._load_and_preprocess(negative_path)

        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)

        return anchor_img, positive_img, negative_img

def train_specific_torso_model(model_name, compliant_dir, non_compliant_dir, process_type, output_weights_name, epochs=20):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Check if directories exist
    if not os.path.exists(compliant_dir) or not os.path.exists(non_compliant_dir):
        print(f"CRITICAL: Directories for '{model_name}' do not exist.")
        print(f"Please run `python image_download.py` first.")
        return
        
    model = GroomingEmbeddingNet().to(device)
    
    # Add Data Augmentation to prevent the model from memorizing the few training images
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    dataset = TripletTorsoDataset(compliant_dir=compliant_dir, 
                                  non_compliant_dir=non_compliant_dir, 
                                  process_type=process_type,
                                  transform=transform)
                                  
    if len(dataset) == 0:
         print(f"CRITICAL: No images found for {model_name}. Did you delete all of them?")
         return
                                 
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # CRITICAL: We use Cosine Distance in `torso_analysis.py`, so we MUST train using Cosine Distance.
    # The default TripletMarginLoss uses Euclidean (L2) distance, which causes a mismatch.
    cosine_distance = lambda x, y: 1.0 - nn.functional.cosine_similarity(x, y)
    criterion = nn.TripletMarginWithDistanceLoss(distance_function=cosine_distance, margin=0.5)
    
    # Lower learning rate slightly for better convergence with BatchNorm
    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    
    print(f"\n==============================================")
    print(f"Starting Triplet Training for {model_name} on {device}...")
    print(f"==============================================")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for anchor, positive, negative in dataloader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)
            
            optimizer.zero_grad()
            
            emb_anchor = model(anchor)
            emb_positive = model(positive)
            emb_negative = model(negative)
            
            loss = criterion(emb_anchor, emb_positive, emb_negative)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(dataloader):.4f}")
        
    torch.save(model.state_dict(), output_weights_name)
    print(f"Training complete for {model_name}. Weights saved to '{output_weights_name}'")

if __name__ == "__main__":
    # Ensure dataset dirs exist so os.walk doesn't crash if download wasn't run
    os.makedirs(os.path.join("raw_dataset", "ironed_shirts"), exist_ok=True)
    os.makedirs(os.path.join("raw_dataset", "wrinkled_shirts"), exist_ok=True)
    os.makedirs(os.path.join("raw_dataset", "neat_collars"), exist_ok=True)
    os.makedirs(os.path.join("raw_dataset", "messy_collars"), exist_ok=True)
    
    # --- 1. Train Wrinkle Embedder ---
    train_specific_torso_model(
        model_name="Wrinkle Embedding Network",
        compliant_dir=os.path.join("raw_dataset", "ironed_shirts"),
        non_compliant_dir=os.path.join("raw_dataset", "wrinkled_shirts"),
        process_type="wrinkle",
        output_weights_name="trained_wrinkle_embedder.pth",
        epochs=20
    )
    
    # --- 2. Train Collar Embedder ---
    train_specific_torso_model(
        model_name="Collar Geometry Network",
        compliant_dir=os.path.join("raw_dataset", "neat_collars"),
        non_compliant_dir=os.path.join("raw_dataset", "messy_collars"),
        process_type="collar",
        output_weights_name="trained_collar_embedder.pth",
        epochs=20
    )

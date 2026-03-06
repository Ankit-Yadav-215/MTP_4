import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cosine

# ==========================================
# 1. CLASSICAL CV: COLOR, WRINKLES, EDGES
# ==========================================

def analyze_shirt_color(torso_crop, target_hist=None):
    """
    Extracts the color profile of the shirt using HSV histograms.
    If a target_hist is provided, it returns a similarity score (0.0 to 1.0).
    """
    # Isolate the center of the torso to avoid arms/background
    h, w = torso_crop.shape[:2]
    center_torso = torso_crop[int(h*0.2):int(h*0.8), int(w*0.3):int(w*0.7)]
    
    # Convert to HSV
    hsv_torso = cv2.cvtColor(center_torso, cv2.COLOR_BGR2HSV)
    
    # Calculate Histogram (Using Hue and Saturation, ignoring Value/Brightness)
    # Hue range is 0-180, Saturation range is 0-256
    hist = cv2.calcHist([hsv_torso], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    
    score = 1.0
    if target_hist is not None:
        # Compare histograms using the Bhattacharyya distance
        # 0 means perfect match, 1 means complete mismatch, so we invert it for a similarity score
        distance = cv2.compareHist(target_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
        score = 1.0 - distance
        
    return hist, score

def extract_wrinkle_map(torso_crop):
    """
    Uses the Laplacian operator to highlight wrinkles and fabric folds.
    """
    gray = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2GRAY)
    
    # Blur slightly to remove the natural weave of the fabric
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply Laplacian to find 2nd derivative edges (wrinkles)
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
    laplacian_abs = cv2.convertScaleAbs(laplacian)
    
    # Optional: Calculate a quick mathematical "messiness" score
    # High variance = many wrinkles. Low variance = ironed/smooth.
    wrinkle_variance = laplacian.var()
    
    return laplacian_abs, wrinkle_variance

def extract_collar_geometry(torso_crop):
    """
    Crops the neck area and applies Sobel to find the structure of the collar/tie.
    """
    h, w = torso_crop.shape[:2]
    
    # The collar is usually in the top 35% and center 50% of the torso crop
    collar_region = torso_crop[0:int(h*0.35), int(w*0.25):int(w*0.75)]
    gray_collar = cv2.cvtColor(collar_region, cv2.COLOR_BGR2GRAY)
    
    # Use Sobel to find strong geometric lines (lapels, ties, buttons)
    sobel_x = cv2.Sobel(gray_collar, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_collar, cv2.CV_64F, 0, 1, ksize=3)
    
    # Combine X and Y gradients
    sobel_combined = cv2.magnitude(sobel_x, sobel_y)
    sobel_combined = cv2.convertScaleAbs(sobel_combined)
    
    return sobel_combined

def check_shirt_tuck(torso_crop):
    """
    Analyzes the bottom 20% of the torso to see if the shirt creates a flat 
    horizontal line (tucked in) or a wavy line (untucked).
    """
    h, w = torso_crop.shape[:2]
    waist_region = torso_crop[int(h*0.80):h, :]
    gray_waist = cv2.cvtColor(waist_region, cv2.COLOR_BGR2GRAY)
    
    # Detect strictly horizontal edges (dy=1, dx=0)
    sobel_y = cv2.Sobel(gray_waist, cv2.CV_64F, 0, 1, ksize=5)
    abs_sobel_y = cv2.convertScaleAbs(sobel_y)
    
    # If the strongest horizontal edge is very straight and spans the width,
    # it is likely a belt line (tucked). If it's fragmented, it's untucked.
    # We return the edge map to be evaluated by the neural network or threshold.
    return abs_sobel_y

# ==========================================
# 2. PIPELINE EXECUTION
# ==========================================
# Assuming `model` is your Triplet-Trained Embedding CNN (from the hair step)
# Assuming `torso_crop` is the numpy array from the camera feed

def prepare_torso_crop(img):
    """
    Standardizes the image by optionally isolating the torso using GrabCut 
    and enforcing a 400x400 size so classical CV filters behave predictably.
    """
    if img is None:
        return None
        
    try:
        from grooming_pipeline import extract_silhouette_grabcut, get_person_bounding_box, extract_anatomical_regions
        
        # 1. GrabCut to find the silhouette
        mask = extract_silhouette_grabcut(img)
        bbox = get_person_bounding_box(mask)
        
        if bbox:
            # 2. Slice the image into body parts
            regions = extract_anatomical_regions(img, bbox)
            torso_region = regions.get('torso')
            collar_region = regions.get('collar')
            
            # 3. Combine Collar and Torso into one image (since torso_analysis does both)
            if torso_region is not None and collar_region is not None and torso_region.size > 0 and collar_region.size > 0:
                # Vertically stack the collar (top) and torso (bottom)
                # Ensure they have the same width first
                target_w = max(collar_region.shape[1], torso_region.shape[1])
                collar_rsz = cv2.resize(collar_region, (target_w, collar_region.shape[0]))
                torso_rsz = cv2.resize(torso_region, (target_w, torso_region.shape[0]))
                
                img = np.vstack((collar_rsz, torso_rsz))
            elif torso_region is not None and torso_region.size > 0:
                img = torso_region
                
    except Exception as e:
        print(f"Warning: Anatomical cropping failed ({e}), using full image.")
        
    # CRITICAL: Always resize to 400x400 so kernel math is identical to training data
    return cv2.resize(img, (400, 400))

def process_torso(torso_crop, client_standards, wrinkle_model, collar_model, device):
    """
    Runs all torso checks and compares them to the client's master profile.
    """
    report = {}
    
    # Process the raw image into a standardized 400x400 torso crop
    std_crop = prepare_torso_crop(torso_crop)
    if std_crop is None:
        return {"Error": ("FAIL", 0.0)}
    
    # 1. Check Dress Code Color (Pure Math)
    if 'uniform_color_hist' in client_standards and client_standards['uniform_color_hist'] is not None:
        _, color_score = analyze_shirt_color(std_crop, target_hist=client_standards['uniform_color_hist'])
        report['Uniform Color'] = ("PASS" if color_score > 0.75 else "FAIL", color_score)
    else:
        report['Uniform Color'] = ("SKIP", 0.0)
    
    # 2. Check Wrinkles/Ironing (Classical Filter -> Deep Learning)
    wrinkle_map, variance = extract_wrinkle_map(std_crop)
    if 'ironed_profile' in client_standards and client_standards['ironed_profile'] is not None and wrinkle_model is not None:
        from head_analysis import get_embedding
        wrinkle_embedding = get_embedding(wrinkle_map, wrinkle_model, device) 
        if wrinkle_embedding is not None:
            dist = cosine(client_standards['ironed_profile'].flatten(), wrinkle_embedding.flatten())
            report['Ironing'] = ("PASS" if (1 - dist) > 0.80 else "FAIL", 1 - dist)
        else:
            report['Ironing'] = ("FAIL", 0.0)
    else:
        report['Ironing'] = ("SKIP", 0.0)
    
    # 3. Check Collar/Tie Status (Classical Filter -> Deep Learning)
    collar_map = extract_collar_geometry(std_crop)
    if 'collar_profile' in client_standards and client_standards['collar_profile'] is not None and collar_model is not None:
        from head_analysis import get_embedding
        collar_embedding = get_embedding(collar_map, collar_model, device)
        if collar_embedding is not None:
            dist = cosine(client_standards['collar_profile'].flatten(), collar_embedding.flatten())
            report['Collar Status'] = ("PASS" if (1 - dist) > 0.85 else "FAIL", 1 - dist)
        else:
            report['Collar Status'] = ("FAIL", 0.0)
    else:
         report['Collar Status'] = ("SKIP", 0.0)
         
    return report, std_crop

if __name__ == "__main__":
    import os
    import glob
    import random
    from head_analysis import GroomingEmbeddingNet, get_embedding
    
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- MODEL INTIALIZATION ---
    wrinkle_model = GroomingEmbeddingNet().to(device)
    wrinkle_weights = "trained_wrinkle_embedder.pth"
    if os.path.exists(wrinkle_weights):
        wrinkle_model.load_state_dict(torch.load(wrinkle_weights, map_location=device, weights_only=True))
        print(f"Loaded trained weights from '{wrinkle_weights}'")
    else:
        print(f"Warning: '{wrinkle_weights}' not found! Using untrained model for wrinkles.")
    wrinkle_model.eval()
    
    collar_model = GroomingEmbeddingNet().to(device)
    collar_weights = "trained_collar_embedder.pth"
    if os.path.exists(collar_weights):
        collar_model.load_state_dict(torch.load(collar_weights, map_location=device, weights_only=True))
        print(f"Loaded trained weights from '{collar_weights}'")
    else:
        print(f"Warning: '{collar_weights}' not found! Using untrained model for collars.")
    collar_model.eval()
    
    # --- PROFILING IDEAL MASTER STANDARDS ---
    standards_dir = os.path.join("torso", "standards")
    print(f"\nLoading Standards from '{standards_dir}'...")
    
    client_standards = {
        'uniform_color_hist': None,
        'ironed_profile': None,
        'collar_profile': None
    }
    
    uniform_hists = []
    ironed_embeddings = []
    collar_embeddings = []
    
    if os.path.exists(standards_dir):
        for img_path in glob.glob(os.path.join(standards_dir, "*.*")):
            img = cv2.imread(img_path)
            if img is not None:
                # PREPROCESS THE STANDARD IMAGE
                std_img = prepare_torso_crop(img)
                
                # 1. Color Standard
                hist, _ = analyze_shirt_color(std_img)
                uniform_hists.append(hist)
                
                # 2. Ironing Standard
                wrinkle_map, _ = extract_wrinkle_map(std_img)
                emb_wrinkle = get_embedding(wrinkle_map, wrinkle_model, device)
                if emb_wrinkle is not None:
                    ironed_embeddings.append(emb_wrinkle)
                    
                # 3. Collar Standard
                collar_map = extract_collar_geometry(std_img)
                emb_collar = get_embedding(collar_map, collar_model, device)
                if emb_collar is not None:
                    collar_embeddings.append(emb_collar)
    
    # Average the standards
    if uniform_hists:
        avg_hist = np.mean(uniform_hists, axis=0) 
        cv2.normalize(avg_hist, avg_hist, 0, 1, cv2.NORM_MINMAX)
        client_standards['uniform_color_hist'] = avg_hist
        print(f"Created Uniform Color standard from {len(uniform_hists)} samples.")
        
    if ironed_embeddings:
        client_standards['ironed_profile'] = np.mean(ironed_embeddings, axis=0)
        print(f"Created Ironing profile from {len(ironed_embeddings)} samples.")
        
    if collar_embeddings:
        client_standards['collar_profile'] = np.mean(collar_embeddings, axis=0)
        print(f"Created Collar profile from {len(collar_embeddings)} samples.")
        
    # --- TESTING PIPELINE ---
    test_dir = os.path.join("torso", "test_images")
    print(f"\nProcessing Testing Images in '{test_dir}'...")
    
    if os.path.exists(test_dir):
        test_images = glob.glob(os.path.join(test_dir, "*.*"))
        if not test_images:
             print(f"No images found in '{test_dir}'.")
             
        for img_path in test_images:
            raw_img = cv2.imread(img_path)
            if raw_img is not None:
                print(f"\n--- Testing Torso: {os.path.basename(img_path)} ---")
                
                # Run the pipeline
                report, std_crop = process_torso(raw_img, client_standards, wrinkle_model, collar_model, device)
                
                if std_crop is None: continue
                
                for metric, (status, score) in report.items():
                    print(f"[{metric.upper()}] Status: {status} | Score: {score*100:.1f}%")
                    
                # Visualizations
                cv2.imshow("Original Input", cv2.resize(raw_img, (400, 400))) # Show original scaled for UI
                cv2.imshow("Standardized Torso Crop", std_crop)
                wrinkle_map, _ = extract_wrinkle_map(std_crop)
                cv2.imshow("Wrinkle Analysis (Laplacian)", wrinkle_map)
                collar_map = extract_collar_geometry(std_crop)
                cv2.imshow("Collar Geometry (Sobel)", collar_map)
                tuck_map = check_shirt_tuck(std_crop)
                cv2.imshow("Shirt Tuck (Horizontal Sobel)", tuck_map)
                
                print("Press any key to continue...")
                cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"Please provide a valid '{test_dir}' directory to run the tests.")
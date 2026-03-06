import cv2
import numpy as np

def load_and_resize_image(image_path, max_width=800):
    """
    Loads an image and resizes it to a manageable width to speed up processing
    while maintaining the aspect ratio.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")
        
    h, w = img.shape[:2]
    if w > max_width:
        ratio = max_width / w
        new_h = int(h * ratio)
        img = cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)
        
    return img

def extract_silhouette_grabcut(img):
    """
    Uses the GrabCut algorithm to isolate the subject from the background 
    in a single static image. Returns a binary mask.
    """
    # Create an empty mask
    mask = np.zeros(img.shape[:2], np.uint8)
    
    # GrabCut requires these temporary arrays used internally
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    # Define a starting rectangle (assume the person is roughly in the center)
    h, w = img.shape[:2]
    rect = (int(w*0.1), int(h*0.05), int(w*0.8), int(h*0.9))
    
    # Run GrabCut for 5 iterations
    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    
    # GrabCut modifies the mask to have values 0-3. 
    # 0/2 = Background, 1/3 = Foreground. We convert this to a standard 0/255 binary mask.
    binary_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype('uint8')
    
    # Apply morphological closing to fill in any holes in the silhouette
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)
    
    return clean_mask

def get_person_bounding_box(binary_mask, min_area=5000):
    """
    Finds the largest contour in the mask and returns its bounding box.
    Returns (x, y, w, h) or None if no valid person is found.
    """
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    max_area = 0
    best_bbox = None
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area and area > max_area:
            max_area = area
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Sanity check: A standing person is taller than they are wide.
            # 
            aspect_ratio = float(h) / w
            if aspect_ratio > 1.2:  
                best_bbox = (x, y, w, h)
                
    return best_bbox

def extract_anatomical_regions(img, bbox):
    """
    Slices the original image into anatomical regions based on the bounding box.
    Returns a dictionary of image crops.
    """
    x, y, w, h = bbox
    img_h, img_w = img.shape[:2]
    
    regions = {}
    
    # Helper to ensure crops don't go out of bounds
    def get_crop(start_y, height):
        y1 = max(0, start_y)
        y2 = min(img_h, start_y + height)
        x1 = max(0, x)
        x2 = min(img_w, x + w)
        return img[y1:y2, x1:x2]

    # Head/Hair: Top 15%
    regions['head'] = get_crop(y, int(h * 0.15))
    
    # Collar/Neck: 15% to 25% 
    regions['collar'] = get_crop(y + int(h * 0.15), int(h * 0.10))
    
    # Torso/Shirt: 25% to 55%
    regions['torso'] = get_crop(y + int(h * 0.25), int(h * 0.30))
    
    # Legs/Trousers: 55% to 90%
    regions['legs'] = get_crop(y + int(h * 0.55), int(h * 0.35))
    
    # Shoes/Feet: Bottom 10%
    regions['shoes'] = get_crop(y + int(h * 0.90), int(h * 0.10))
    
    return regions

def draw_debug_visuals(img, bbox, regions):
    """
    Draws the bounding boxes on the image for debugging and visualization.
    """
    debug_img = img.copy()
    x, y, w, h = bbox
    
    # Colors (B, G, R)
    colors = {
        'head': (255, 0, 0),     # Blue
        'collar': (0, 255, 255), # Yellow
        'torso': (0, 0, 255),    # Red
        'legs': (0, 255, 0),     # Green
        'shoes': (255, 0, 255)   # Magenta
    }
    
    # Draw Main Box
    cv2.rectangle(debug_img, (x, y), (x + w, y + h), (255, 255, 255), 2)
    
    # Draw Region Boxes
    current_y = y
    for name, crop in regions.items():
        if crop.size > 0:
            crop_h = crop.shape[0]
            cv2.rectangle(debug_img, (x, current_y), (x + w, current_y + crop_h), colors[name], 2)
            cv2.putText(debug_img, name.upper(), (x + 5, current_y + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[name], 2)
            current_y += crop_h
            
    return debug_img



if __name__ == "__main__":
    # 1. Provide a test image path
    IMAGE_PATH = "man1.png" # Replace with your image
    
    try:
        # 2. Load Image
        original_img = load_and_resize_image(IMAGE_PATH)
        
        # 3. Process: Get Silhouette Mask
        print("Extracting silhouette...")
        mask = extract_silhouette_grabcut(original_img)
        
        # 4. Find Person
        bbox = get_person_bounding_box(mask)
        
        if bbox:
            print(f"Person found at coordinates: {bbox}")
            
            # 5. Extract Regions
            body_parts = extract_anatomical_regions(original_img, bbox)
            
            # 6. Visualize
            visual_output = draw_debug_visuals(original_img, bbox, body_parts)
            
            cv2.imshow("Original Mask", mask)
            cv2.imshow("Anatomical Regions", visual_output)
            
            # Show individual crops (Optional)
            cv2.imshow("Head Crop", body_parts['head'])
            cv2.imshow("Torso Crop", body_parts['torso'])
            
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        else:
            print("No person detected in the image.")
            
    except Exception as e:
        print(f"Error: {e}")
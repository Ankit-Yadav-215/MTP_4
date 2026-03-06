from bing_image_downloader import downloader

from bing_image_downloader import downloader

def download_raw(query, limit, output_dir):
    print(f"\n--- Downloading {limit} raw images for '{query}' ---")
    downloader.download(query, 
                        limit=limit,  
                        output_dir=output_dir, 
                        adult_filter_off=False, 
                        force_replace=False)

if __name__ == "__main__":
    NUM_IMAGES = 50
    
    print("WARNING: This will download raw images for manual review.")
    
    # 1. Wrinkle Embedder Raw Data
    download_raw(
        query="man wearing smooth ironed formal shirt torso", 
        limit=NUM_IMAGES, 
        output_dir="raw_dataset/ironed_shirts"
    )
    
    download_raw(
        query="man wearing messy wrinkled untucked shirt torso", 
        limit=NUM_IMAGES, 
        output_dir="raw_dataset/wrinkled_shirts"
    )
    
    # 2. Collar Embedder Raw Data
    download_raw(
        query="man wearing neat corporate tie knot suit collar", 
        limit=NUM_IMAGES, 
        output_dir="raw_dataset/neat_collars"
    )
    
    download_raw(
        query="man wearing unbuttoned sloppy open collar shirt", 
        limit=NUM_IMAGES, 
        output_dir="raw_dataset/messy_collars"
    )
    
    print("\nRaw downloads complete. Please review and delete incorrect images.")
    print("Then run 'python train_torso_models.py' to preprocess and train.")
import os
import random
import shutil
from pathlib import Path
from tqdm import tqdm

def process_dped_dataset(dped_base_dir, target_dataset_dir):
    """
    Safely copies non-overlapping smartphone images from DPED into train/val/test splits.
    Prevents data leakage by ensuring a scene is only assigned to one split.
    """
    dped_base = Path(dped_base_dir)
    target_base = Path(target_dataset_dir)
    
    # The folders we want to pull from
    phone_folders = ['iphone', 'sony', 'blackberry']
    
    print("Scanning DPED folders...")
    
    # Map every scene ID to the phones that captured it
    scene_map = {}
    
    # DPED original_images contains 'train' and 'test' subfolders
    for split_folder in ['train', 'test']:
        for phone in phone_folders:
            phone_path = dped_base / split_folder / phone
            if not phone_path.exists():
                continue
                
            for file in os.listdir(phone_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    # Use a combination of the split folder and filename as the unique scene ID
                    scene_id = f"{split_folder}/{file}"
                    if scene_id not in scene_map:
                        scene_map[scene_id] = []
                    scene_map[scene_id].append(phone)
                
    all_scenes = list(scene_map.keys())
    total_scenes = len(all_scenes)
    print(f"Found {total_scenes} unique scenes across the smartphones.")
    
    if total_scenes < 5700:
        print(f"Note: You requested ~5700 images, but only {total_scenes} unique scenes exist.")
        print("We will use all available scenes.")
    
    # Shuffle scenes randomly to ensure diverse distributions
    random.seed(42) # Fixed seed for reproducibility
    random.shuffle(all_scenes)
    
    # Define exact split sizes based on your request
    test_size = 1000
    val_size = 700
    # The rest goes to train
    
    # Distribute the scenes
    test_scenes = all_scenes[:test_size]
    val_scenes = all_scenes[test_size : test_size + val_size]
    train_scenes = all_scenes[test_size + val_size :]
    
    splits = {
        'test': test_scenes,
        'val': val_scenes,
        'train': train_scenes
    }
    
    print("\nStarting the copying process...")
    images_copied = 0
    
    for split_name, scenes in splits.items():
        # Destination folder: dataset/train/nature, dataset/val/nature, dataset/test/nature
        dest_dir = target_base / split_name / 'nature'
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nProcessing {split_name} split ({len(scenes)} images) -> {dest_dir}")
        
        for scene_id in tqdm(scenes):
            # scene_id looks like "train/1.jpg"
            split_folder, scene_file = scene_id.split('/')
            
            # 1. Look up which phones captured this exact scene
            available_phones = scene_map[scene_id]
            
            # 2. Randomly pick ONE phone to use for this scene (mixes camera artifacts)
            chosen_phone = random.choice(available_phones)
            
            # 3. Source and Destination paths
            src_file = dped_base / split_folder / chosen_phone / scene_file
            
            # To avoid naming collisions if you have other files, we prefix with the phone name
            dest_file = dest_dir / f"dped_{chosen_phone}_{scene_file}"
            
            # 4. Copy the file
            shutil.copy2(src_file, dest_file)
            images_copied += 1
            
    print(f"\n✅ Success! Safely integrated {images_copied} smartphone photos into your dataset.")

if __name__ == '__main__':
    # Path to your DPED download
    DPED_DOWNLOAD_DIR = r"D:\DOCUMENTS\RAIN\AIML\third_semester\deepfake_detection\original_images\original_images"
    
    # Your project's dataset directory
    TARGET_DATASET_DIR = "dataset"
    
    process_dped_dataset(DPED_DOWNLOAD_DIR, TARGET_DATASET_DIR)

    # Your project's dataset directory
    TARGET_DATASET_DIR = "dataset"
    
    process_dped_dataset(DPED_DOWNLOAD_DIR, TARGET_DATASET_DIR)

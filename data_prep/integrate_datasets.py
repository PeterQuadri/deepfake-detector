import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

def setup_directories(base_dir):
    """Create the new directory structure."""
    splits = ['train', 'val', 'test']
    classes = ['ai', 'nature']
    
    for split in splits:
        for cls in classes:
            os.makedirs(base_dir / split / cls, exist_ok=True)

def get_image_files(directory):
    """Recursively get all image files in a directory."""
    valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff')
    files = []
    if not directory.exists():
        return files
    for path in directory.rglob('*'):
        if path.is_file() and path.suffix.lower() in valid_exts:
            files.append(path)
    return files

def main():
    # Fix random seed for reproducible splits
    random.seed(42)

    BASE_DIR = Path(".")
    OLD_DATASET_DIR = BASE_DIR / "dataset"
    NEW_DATASET_DIR = BASE_DIR / "dataset_new"

    # Define generators and their sources
    generators_map = {
        'train': [
            BASE_DIR / 'diffusiondb_images',
            BASE_DIR / 'stylegan_faces',
            BASE_DIR / 'synthbuster' / 'dalle2',
            BASE_DIR / 'synthbuster' / 'stable-diffusion-1-4',
            BASE_DIR / 'synthbuster' / 'stable-diffusion-2',
            BASE_DIR / 'synthbuster' / 'glide',
            # New: AI generators from combined sets
            BASE_DIR / 'combined sets' / 'imagenet_ai_0419_biggan',
            BASE_DIR / 'combined sets' / 'imagenet_ai_0424_sdv5',
            BASE_DIR / 'combined sets' / 'imagenet_midjourney',
        ],
        'val': [
            BASE_DIR / 'synthbuster' / 'stable-diffusion-1-3',
            BASE_DIR / 'synthbuster' / 'firefly'
        ],
        'test': [
            BASE_DIR / 'synthbuster' / 'dalle3',
            BASE_DIR / 'synthbuster' / 'midjourney-v5',
            BASE_DIR / 'synthbuster' / 'stable-diffusion-xl'
        ]
    }

    print("Setting up new directory structure...")
    setup_directories(NEW_DATASET_DIR)

    # ---------------------------------------------------------
    # 1. Process FAKE (AI) Images
    # ---------------------------------------------------------
    print("\n--- Processing FAKE (AI) Images ---")
    
    # Process explicitly mapped generators
    for split, dirs in generators_map.items():
        for d in dirs:
            if not d.exists():
                print(f"Warning: Directory not found: {d}")
                continue
            images = get_image_files(d)
            print(f"Copying {len(images)} images from {d.name} -> {split}/ai")
            for img in tqdm(images, leave=False):
                shutil.copy2(img, NEW_DATASET_DIR / split / 'ai' / f"{d.name}_{img.name}")

    # Process legacy AI images from existing dataset (put all in train to prevent leakage)
    legacy_ai_images = []
    for split in ['train', 'val']:
        legacy_ai_dir = OLD_DATASET_DIR / split / 'ai'
        legacy_ai_images.extend(get_image_files(legacy_ai_dir))
    
    print(f"Copying {len(legacy_ai_images)} legacy AI images -> train/ai")
    for img in tqdm(legacy_ai_images, leave=False):
        # ensure unique name
        shutil.copy2(img, NEW_DATASET_DIR / 'train' / 'ai' / f"legacy_{img.parent.parent.name}_{img.name}")

    # ---------------------------------------------------------
    # 2. Process REAL (Nature) Images
    # ---------------------------------------------------------
    print("\n--- Processing REAL (Nature) Images ---")
    
    # Gather all real images
    real_images = []
    real_images.extend(get_image_files(BASE_DIR / 'raise_4k_images'))
    
    # New: Flickr photos from 'New folder'
    flickr_dir = BASE_DIR / 'New folder'
    flickr_images = get_image_files(flickr_dir)
    print(f"Found {len(flickr_images)} Flickr images from 'New folder'")
    real_images.extend(flickr_images)

    # New: Imagenette real photos from 'combined sets'
    imagenette_dir = BASE_DIR / 'combined sets' / 'imagenette-master'
    imagenette_images = get_image_files(imagenette_dir)
    print(f"Found {len(imagenette_images)} Imagenette images from 'combined sets'")
    real_images.extend(imagenette_images)

    for split in ['train', 'val']:
        legacy_real_dir = OLD_DATASET_DIR / split / 'nature'
        real_images.extend(get_image_files(legacy_real_dir))
        
    print(f"Total REAL images found: {len(real_images)}")
    
    # Shuffle and split 70/15/15
    random.shuffle(real_images)
    total_real = len(real_images)
    train_end = int(0.7 * total_real)
    val_end = int(0.85 * total_real)
    
    real_splits = {
        'train': real_images[:train_end],
        'val': real_images[train_end:val_end],
        'test': real_images[val_end:]
    }
    
    for split, images in real_splits.items():
        print(f"Copying {len(images)} real images -> {split}/nature")
        for i, img in enumerate(tqdm(images, leave=False)):
            shutil.copy2(img, NEW_DATASET_DIR / split / 'nature' / f"real_{i}_{img.name}")

    # ---------------------------------------------------------
    # 3. Finalize
    # ---------------------------------------------------------
    print("\n--- Finalizing ---")
    print("Moving old dataset to 'dataset_old_backup'...")
    if OLD_DATASET_DIR.exists():
        if (BASE_DIR / "dataset_old_backup").exists():
            shutil.rmtree(BASE_DIR / "dataset_old_backup")
        os.rename(OLD_DATASET_DIR, BASE_DIR / "dataset_old_backup")
        
    print("Renaming 'dataset_new' to 'dataset'...")
    os.rename(NEW_DATASET_DIR, OLD_DATASET_DIR)
    
    print("\nDataset integration complete! Directory structure:")
    for split in ['train', 'val', 'test']:
        for cls in ['ai', 'nature']:
            count = len(list((OLD_DATASET_DIR / split / cls).glob('*')))
            print(f"  {split}/{cls}: {count} images")

if __name__ == "__main__":
    main()

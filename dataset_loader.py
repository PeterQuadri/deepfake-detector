import os
import io
import random
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from PIL import Image

class DeepfakeDataset(Dataset):
    """
    Custom wrapper around torchvision's ImageFolder.
    It overrides the class_to_idx mapping to ensure:
    - nature -> REAL -> 0
    - ai -> FAKE -> 1
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Valid extensions for images
        valid_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff')
        
        self.image_paths = []
        self.labels = []
        
        # Mapping definition
        # class folders
        ai_dir = os.path.join(root_dir, 'ai')
        nature_dir = os.path.join(root_dir, 'nature')
        
        if os.path.exists(nature_dir):
            for file in os.listdir(nature_dir):
                if file.lower().endswith(valid_extensions):
                    self.image_paths.append(os.path.join(nature_dir, file))
                    self.labels.append(0) # nature -> 0
                    
        if os.path.exists(ai_dir):
            for file in os.listdir(ai_dir):
                if file.lower().endswith(valid_extensions):
                    self.image_paths.append(os.path.join(ai_dir, file))
                    self.labels.append(1) # ai -> 1

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            # Add Image.LOAD_TRUNCATED_IMAGES to prevent some basic corruption errors
            from PIL import ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Skipping corrupted image {img_path} ({e})")
            return self.__getitem__(random.randint(0, len(self.image_paths) - 1))
            
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

class JpegCompression:
    """
    Simulates JPEG compression artifacts as an augmentation.
    """
    def __init__(self, quality_lower=60, quality_upper=100):
        self.quality_lower = quality_lower
        self.quality_upper = quality_upper

    def __call__(self, img):
        quality = random.randint(self.quality_lower, self.quality_upper)
        output = io.BytesIO()
        img.save(output, format='JPEG', quality=quality)
        output.seek(0)
        return Image.open(output).convert('RGB')

def get_dataloaders(data_dir, batch_size=32, num_workers=4):
    """
    Setup data loaders for training and evaluation.
    Includes data augmentation for training, and basic transforms for eval.
    Returns: train_loader, val_loader, test_loader
    """
    # Define transforms
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        JpegCompression(60, 100),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Datasets
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val') 
    test_dir = os.path.join(data_dir, 'test')
    
    if not os.path.exists(val_dir) and os.path.exists(os.path.join(data_dir, 'eval')):
        val_dir = os.path.join(data_dir, 'eval')

    train_dataset = DeepfakeDataset(train_dir, transform=train_transforms)
    val_dataset = DeepfakeDataset(val_dir, transform=val_transforms)

    # Dataset is now balanced — no sampler needed, just shuffle
    labels = train_dataset.labels
    class_counts = [labels.count(0), labels.count(1)]
    print(f"Train Class Counts: REAL={class_counts[0]}, FAKE={class_counts[1]}")

    # DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = None
    if os.path.exists(test_dir):
        test_dataset = DeepfakeDataset(test_dir, transform=val_transforms)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test the loader if this script is run directly
    data_directory = "dataset"
    if os.path.exists(data_directory):
        print(f"Testing the dataset loader on directory: {data_directory}")
        train_loader, val_loader, test_loader = get_dataloaders(data_directory, batch_size=4, num_workers=0)
        
        print(f"Number of training batches: {len(train_loader)}")
        print(f"Number of validation batches: {len(val_loader)}")
        if test_loader:
            print(f"Number of test batches: {len(test_loader)}")
        
        if len(train_loader) > 0:
            images, labels = next(iter(train_loader))
            print(f"Batch images shape: {images.shape}")
            print(f"Batch labels: {labels}")
            print(f"Mapping: 0=nature (REAL), 1=ai (FAKE)")
    else:
        print(f"Dataset directory '{data_directory}' not found. Please ensure it exists.")


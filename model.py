import torch
import torch.nn as nn
from torchvision import models

def get_deepfake_model(pretrained=True):
    """
    Loads a pretrained EfficientNet-B0 model and modifies the final layer for binary classification.
    
    Args:
        pretrained (bool): Whether to use ImageNet pretrained weights.
        
    Returns:
        model (nn.Module): The modified PyTorch model.
    """
    # Load the EfficientNet-B0 model.
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    
    # Get the number of input features to the final fully connected layer
    # EfficientNet's final classification layer is stored in model.classifier
    # model.classifier[1] is the actual Linear layer.
    num_ftrs = model.classifier[1].in_features
    
    # Replace the final layer with a new one that has 2 output nodes.
    # Node 0 -> REAL (nature)
    # Node 1 -> FAKE (ai)
    model.classifier[1] = nn.Linear(num_ftrs, 2)
    
    return model

if __name__ == "__main__":
    # Test model initialization and output shape
    print("Initializing the Deepfake Detection Model (EfficientNet-B0)...")
    model = get_deepfake_model(pretrained=True)
    
    print("\nModel Architecture Summary (Final Layer replaced):")
    print(model.classifier)
    
    # Create a dummy batch of 4 images (batch_size, channels, height, width)
    print("\nTesting with dummy tensor (shape: [4, 3, 224, 224])...")
    dummy_input = torch.randn(4, 3, 224, 224)
    
    # Run a forward pass
    output = model(dummy_input)
    print(f"Output shape: {output.shape}  -> (batch_size, num_classes)")
    print("Forward pass successful!")

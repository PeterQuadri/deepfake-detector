import argparse
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os

from model import get_deepfake_model

def predict(image_path, model_path="deepfake_detector.pth"):
    # Check if the file exists
    if not os.path.exists(image_path):
        print(f"Error: Image '{image_path}' not found.")
        return

    # Check if the model exists
    if not os.path.exists(model_path):
        print(f"Error: Model '{model_path}' not found. Please train the model first.")
        return
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Validation transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Load model
    model = get_deepfake_model(pretrained=False) # Don't need pretrained weights, we load our own
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    class_mapping = checkpoint.get('class_mapping', {0: 'REAL', 1: 'FAKE'})
    
    model = model.to(device)
    model.eval()
    
    # Inference
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
        
        # Get prediction
        confidence, predicted_idx = torch.max(probabilities, 1)
        predicted_idx = predicted_idx.item()
        confidence = confidence.item() * 100
        
        prediction_label = class_mapping[predicted_idx]
        
    print(f"--- Prediction Results ---")
    print(f"Image: {image_path}")
    print(f"Prediction: {prediction_label}")
    print(f"Confidence Score: {confidence:.2f}%")
    
    return prediction_label, confidence, input_tensor, image

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deepfake Image Detector CLI")
    parser.add_argument("image", type=str, help="Path to the image to classify")
    parser.add_argument("--model", type=str, default="deepfake_detector.pth", help="Path to the trained model")
    
    args = parser.parse_args()
    
    predict(args.image, args.model)

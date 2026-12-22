import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os

from model import get_deepfake_model
from gradcam import generate_gradcam_heatmap

# Page configuration
st.set_page_config(page_title="Deepfake Image Detector", page_icon="🕵️", layout="centered")

st.title("🕵️ AI-Generated Image Detector")
st.write("Upload an image to detect whether it is a Real Photograph (Nature) or an AI-Generated Image.")

@st.cache_resource
def load_model(model_path="deepfake_detector.pth"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(model_path):
        return None, None
        
    model = get_deepfake_model(pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    class_mapping = checkpoint.get('class_mapping', {0: 'REAL', 1: 'FAKE'})
    
    model = model.to(device)
    model.eval()
    return model, class_mapping

model, class_mapping = load_model()

if model is None:
    st.warning("Model file 'deepfake_detector.pth' not found. Please train the model first.")
else:
    # File uploader
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
        with st.spinner("Analyzing image..."):
            # Preprocessing
            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            # Inference
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                
                confidence, predicted_idx = torch.max(probabilities, 1)
                predicted_idx = predicted_idx.item()
                confidence_score = confidence.item() * 100
                
                prediction_label = class_mapping[predicted_idx]
                
            # Display Results
            with col2:
                st.subheader("Prediction Result")
                if prediction_label == 'REAL':
                    st.success(f"**{prediction_label}** Photographic Image")
                else:
                    st.error(f"**{prediction_label}** AI-Generated Image")
                    
                st.metric("Confidence Score", f"{confidence_score:.2f}%")
                
                st.progress(confidence_score / 100.0)
                
        # Optional: Display Grad-CAM
        st.markdown("---")
        st.subheader("Model Explainability (Grad-CAM Insights)")
        st.write("This heatmap shows which parts of the image the neural network focused on to make its decision.")
        
        with st.spinner("Generating Grad-CAM heatmap..."):
            # Prepare image array for Grad-CAM overlay
            # Convert PIL image to numpy array in [0, 1] range
            # Note: We resize it to 224x224 to match the tensor processing size
            image_resized = image.resize((224, 224))
            img_array = np.array(image_resized, dtype=np.float32) / 255.0
            
            heatmap_img = generate_gradcam_heatmap(
                model=model, 
                input_tensor=input_tensor, 
                original_image=img_array,
                target_class=predicted_idx
            )
            
            st.image(heatmap_img, caption=f"Grad-CAM Heatmap for {prediction_label}", use_container_width=True)
            
st.markdown("---")
st.caption("Deepfake Detection System built with PyTorch, EfficientNet-B0, and Grad-CAM.")

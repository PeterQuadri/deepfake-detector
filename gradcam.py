import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.cm as cm
from PIL import Image

def generate_gradcam_heatmap(model, input_tensor, original_image, target_class=None):
    """
    Generates a Grad-CAM heatmap overlay using pure PyTorch and Matplotlib.
    No OpenCV (cv2) or pytorch-grad-cam library required.
    """
    model.eval()
    
    # 1. Hook to capture forward activations and backward gradients
    feature_maps = []
    gradients = []

    def forward_hook(module, input, output):
        feature_maps.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    # Target the last convolutional layer of EfficientNet-B0
    target_layer = model.features[-1]
    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    # 2. Forward pass
    output = model(input_tensor)
    if target_class is None:
        target_class = output.argmax(dim=1).item()
    
    # 3. Backward pass
    model.zero_grad()
    loss = output[0, target_class]
    loss.backward()

    # 4. Remove hooks
    handle_f.remove()
    handle_b.remove()

    # 5. Generate Heatmap
    grads = gradients[0]
    maps = feature_maps[0]
    
    # Global average pooling of gradients
    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
    
    # Weighted combination of feature maps
    cam = torch.sum(weights * maps, dim=1).squeeze()
    
    # ReLU and normalization
    cam = F.relu(cam)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cam.cpu().detach().numpy()

    # 6. Overlay using Matplotlib (No OpenCV needed!)
    # Resize heatmap to match image size
    cam_img = Image.fromarray(np.uint8(255 * cam)).resize((original_image.shape[1], original_image.shape[0]), resample=Image.BILINEAR)
    cam_numpy = np.array(cam_img) / 255.0
    
    # Apply JET colormap using Matplotlib
    heatmap = cm.jet(cam_numpy)[..., :3]
    
    # Superimpose the heatmap on original image
    # original_image is expected to be in [0, 1]
    visualization = 0.5 * heatmap + 0.5 * original_image
    visualization = np.clip(visualization, 0, 1)
    
    return visualization

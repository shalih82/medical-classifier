import os
import gdown
import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from model import build_model, GradCAM, overlay_heatmap

# Download weights from Google Drive if not present
WEIGHTS_PATH = 'model_weights.pth'
FILE_ID = 'YOUR_FILE_ID_HERE'  # Replace with your actual file ID

if not os.path.exists(WEIGHTS_PATH):
    with st.spinner('Downloading model weights...'):
        gdown.download(f'https://drive.google.com/uc?id={FILE_ID}',
                      WEIGHTS_PATH, quiet=False)

@st.cache_resource
def load_model():
    model = build_model(num_classes=2)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location='cpu'))
    model.eval()
    return model

model    = load_model()
grad_cam = GradCAM(model, target_layer=model.layer4[-1])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

st.title("Chest X-Ray Classifier")
st.markdown("Upload a chest X-ray image to get a prediction and a Grad-CAM explanation.")

uploaded = st.file_uploader("Upload X-ray (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Input X-ray", use_container_width=True)

    input_tensor = val_transforms(image).unsqueeze(0)
    with torch.no_grad():
        output = model(input_tensor)
        probs  = torch.softmax(output, dim=1)[0]

    classes    = ['NORMAL', 'PNEUMONIA']
    label      = classes[probs.argmax().item()]
    confidence = probs.max().item()

    st.metric("Prediction",  label)
    st.metric("Confidence", f"{confidence:.1%}")

    cam     = grad_cam.generate(input_tensor)
    img_np  = np.array(image.resize((224, 224)))
    overlay = overlay_heatmap(img_np, cam)
    with col2:
        st.image(overlay, caption="Grad-CAM heatmap", use_container_width=True)
        
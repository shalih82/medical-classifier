"""
app.py  —  Merged Medical Image Classifier
Supports:
  Tab 1: Binary classifier  (Pneumonia vs Normal)    — ResNet18
  Tab 2: Multi-class detector (14 NIH diseases)      — EfficientNet-B0
  Tab 3: Training history charts
  Tab 4: Model comparison
"""

import os
import json
import torch
import numpy as np
import streamlit as st
from PIL import Image
from torchvision import transforms
import plotly.graph_objects as go
import plotly.express as px

from model import (
    build_binary_model, build_multiclass_model,
    GradCAM, overlay_heatmap,
    BINARY_CLASSES, NIH_CLASSES
)

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chest X-Ray AI Classifier",
    page_icon="🫁",
    layout="wide"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-title {
    font-size: 2.2rem; font-weight: 700;
    background: linear-gradient(90deg, #0ea5e9, #6366f1);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0;
  }
  .subtitle { color: #94a3b8; font-size: 1rem; margin-top: 0.2rem; }
  .pred-box {
    background: #0f172a; border-radius: 12px;
    padding: 1.2rem 1.5rem; margin: 1rem 0;
    border: 1px solid #1e293b;
  }
  .pred-label { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; }
  .pred-value { font-size: 2rem; font-weight: 700; color: #f1f5f9; }
  .disease-pill {
    display: inline-block; padding: 4px 12px; margin: 3px;
    border-radius: 999px; font-size: 13px; font-weight: 500;
  }
  .pill-detected { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
  .pill-normal   { background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0; }
  .section-header { font-size: 1rem; font-weight: 600; color: #cbd5e1; margin: 1rem 0 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ─── Transforms ──────────────────────────────────────────────────────────────
IMG_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ─── Model loaders ───────────────────────────────────────────────────────────
@st.cache_resource
def load_binary():
    m = build_binary_model(num_classes=2)
    if os.path.exists('binary_weights.pth'):
        m.load_state_dict(torch.load('binary_weights.pth', map_location='cpu'))
    m.eval()
    return m

@st.cache_resource
def load_multiclass():
    m = build_multiclass_model(num_classes=14)
    if os.path.exists('multiclass_weights.pth'):
        m.load_state_dict(torch.load('multiclass_weights.pth', map_location='cpu'))
    m.eval()
    return m

binary_model     = load_binary()
multiclass_model = load_multiclass()

binary_cam     = GradCAM(binary_model,     binary_model.layer4[-1])
multiclass_cam = GradCAM(multiclass_model, multiclass_model.features[-1])

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🫁 Chest X-Ray AI Classifier</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Deep learning powered diagnosis with Grad-CAM explainability</p>', unsafe_allow_html=True)
st.divider()

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Binary Classifier",
    "🧬 14-Disease Detector",
    "📈 Training History",
    "⚖️ Model Comparison"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Binary Classifier (Pneumonia vs Normal)
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Pneumonia vs Normal — ResNet18")
    st.caption("Upload a chest X-ray to classify as Normal or Pneumonia with Grad-CAM explanation.")

    if not os.path.exists('binary_weights.pth'):
        st.warning("⚠️ Model weights not found. Please run `python train_binary.py` first.")

    uploaded = st.file_uploader("Upload X-ray (JPG / PNG)", type=["jpg", "jpeg", "png"], key="binary_upload")

    if uploaded:
        image  = Image.open(uploaded).convert("RGB")
        tensor = IMG_TF(image).unsqueeze(0)

        with torch.no_grad():
            out   = binary_model(tensor)
            probs = torch.softmax(out, dim=1)[0].numpy()

        pred  = BINARY_CLASSES[probs.argmax()]
        conf  = probs.max() * 100

        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            st.markdown('<p class="section-header">Input X-Ray</p>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)

        with col2:
            st.markdown('<p class="section-header">Grad-CAM Heatmap</p>', unsafe_allow_html=True)
            cam     = binary_cam.generate(tensor)
            img_np  = np.array(image.resize((224, 224)))
            overlay = overlay_heatmap(img_np, cam)
            st.image(overlay, caption="Red = model focus area", use_container_width=True)

        with col3:
            st.markdown('<p class="section-header">Prediction</p>', unsafe_allow_html=True)
            color = "#ef4444" if pred == "Pneumonia" else "#22c55e"
            st.markdown(f"""
            <div class="pred-box">
                <div class="pred-label">Diagnosis</div>
                <div class="pred-value" style="color:{color}">{pred}</div>
                <div class="pred-label" style="margin-top:1rem">Confidence</div>
                <div class="pred-value">{conf:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

            # Probability bar chart
            fig = go.Figure(go.Bar(
                x=list(probs * 100),
                y=BINARY_CLASSES,
                orientation='h',
                marker_color=['#22c55e', '#ef4444'],
                text=[f"{p*100:.1f}%" for p in probs],
                textposition='auto'
            ))
            fig.update_layout(
                title="Class Probabilities",
                xaxis_title="Probability (%)",
                margin=dict(l=10, r=10, t=40, b=10),
                height=200,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8'
            )
            st.plotly_chart(fig, use_container_width=True)

            st.info("⚠️ For educational purposes only. Not a medical diagnosis.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Multi-class (14 diseases)
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 14-Disease Detector — EfficientNet-B0")
    st.caption("Detects 14 thoracic diseases from NIH ChestX-ray14 dataset.")

    if not os.path.exists('multiclass_weights.pth'):
        st.warning("⚠️ Model weights not found. Please run `python train_multiclass.py` first.")

    threshold = st.slider("Detection threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Lower = more sensitive, Higher = more specific")

    uploaded2 = st.file_uploader("Upload X-ray (JPG / PNG)", type=["jpg", "jpeg", "png"], key="multi_upload")

    if uploaded2:
        image2  = Image.open(uploaded2).convert("RGB")
        tensor2 = IMG_TF(image2).unsqueeze(0)

        with torch.no_grad():
            out2  = multiclass_model(tensor2)
            probs2 = torch.sigmoid(out2[0]).numpy()

        detected = [(NIH_CLASSES[i], probs2[i]) for i in range(14) if probs2[i] >= threshold]
        detected.sort(key=lambda x: x[1], reverse=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown('<p class="section-header">Input X-Ray</p>', unsafe_allow_html=True)
            st.image(image2, use_container_width=True)

            if detected:
                top_class_idx = NIH_CLASSES.index(detected[0][0])
                cam2     = multiclass_cam.generate(tensor2, class_idx=top_class_idx, multilabel=True)
                img2_np  = np.array(image2.resize((224, 224)))
                overlay2 = overlay_heatmap(img2_np, cam2)
                st.markdown(f'<p class="section-header">Grad-CAM — {detected[0][0]}</p>', unsafe_allow_html=True)
                st.image(overlay2, use_container_width=True)

        with col2:
            st.markdown('<p class="section-header">Detected Conditions</p>', unsafe_allow_html=True)
            if detected:
                pills = "".join([
                    f'<span class="disease-pill pill-detected">🔴 {d} ({p*100:.0f}%)</span>'
                    for d, p in detected
                ])
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.markdown('<span class="disease-pill pill-normal">✅ No findings detected above threshold</span>',
                            unsafe_allow_html=True)

            st.markdown('<p class="section-header">All Disease Probabilities</p>', unsafe_allow_html=True)
            fig2 = go.Figure(go.Bar(
                x=list(probs2 * 100),
                y=NIH_CLASSES,
                orientation='h',
                marker_color=['#ef4444' if p >= threshold else '#334155' for p in probs2],
                text=[f"{p*100:.0f}%" for p in probs2],
                textposition='auto'
            ))
            fig2.update_layout(
                xaxis_title="Probability (%)",
                margin=dict(l=10, r=10, t=10, b=10),
                height=420,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8'
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.info("⚠️ For educational purposes only. Not a medical diagnosis.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Training History
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Training History")
    st.caption("Learning curves from both models.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Binary Model (ResNet18)**")
        if os.path.exists('binary_history.json'):
            with open('binary_history.json') as f:
                bh = json.load(f)
            epochs = list(range(1, len(bh['train_loss']) + 1))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=epochs, y=bh['train_acc'], name='Train Acc', line=dict(color='#6366f1')))
            fig.add_trace(go.Scatter(x=epochs, y=bh['val_acc'],   name='Val Acc',   line=dict(color='#22c55e')))
            fig.update_layout(
                xaxis_title='Epoch', yaxis_title='Accuracy (%)',
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8', height=300
            )
            st.plotly_chart(fig, use_container_width=True)

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=epochs, y=bh['train_loss'], name='Train Loss', line=dict(color='#f59e0b')))
            fig2.update_layout(
                xaxis_title='Epoch', yaxis_title='Loss',
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8', height=300
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Run `python train_binary.py` to generate history.")

    with col2:
        st.markdown("**Multi-class Model (EfficientNet-B0)**")
        if os.path.exists('multiclass_history.json'):
            with open('multiclass_history.json') as f:
                mh = json.load(f)
            epochs = list(range(1, len(mh['train_loss']) + 1))
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=epochs, y=mh['train_loss'], name='Train Loss', line=dict(color='#6366f1')))
            fig3.add_trace(go.Scatter(x=epochs, y=mh['val_loss'],   name='Val Loss',   line=dict(color='#ef4444')))
            fig3.update_layout(
                xaxis_title='Epoch', yaxis_title='Loss (BCE)',
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8', height=300
            )
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Run `python train_multiclass.py` to generate history.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Model Comparison")
    st.caption("Side-by-side comparison of both models.")

    data = {
        "Property":        ["Architecture", "Task", "Classes", "Loss Function",
                            "Dataset", "Parameters", "Input Size", "Output"],
        "Binary (ResNet18)": ["ResNet18", "Binary Classification", "2 (Normal, Pneumonia)",
                              "CrossEntropyLoss", "Kaggle Chest X-Ray (~5,863 images)",
                              "~11M", "224×224", "Softmax probabilities"],
        "Multi-class (EfficientNet-B0)": ["EfficientNet-B0", "Multi-label Detection",
                                          "14 (NIH diseases)", "BCEWithLogitsLoss",
                                          "NIH ChestX-ray14 (~112,000 images)",
                                          "~5.3M", "224×224", "Sigmoid per class"]
    }

    import pandas as pd
    df = pd.DataFrame(data)
    st.dataframe(df.set_index("Property"), use_container_width=True)

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    metrics = [
        ("Parameters",  "~11M",      "~5.3M"),
        ("Task Type",   "Single label", "Multi label"),
        ("Best For",    "Quick screening", "Detailed diagnosis"),
    ]

    for col, (label, b_val, m_val) in zip([col1, col2, col3], metrics):
        col.metric(f"{label} — Binary",     b_val)
        col.metric(f"{label} — Multi-class", m_val)

    st.markdown("""
    ---
    **How to use both together for best results:**
    1. Run the X-ray through the **Binary Classifier** first as a quick screen
    2. If it flags **Pneumonia**, confirm with the **14-Disease Detector** for detailed breakdown
    3. Use **Grad-CAM heatmaps** to verify the model is looking at the right lung regions
    """)

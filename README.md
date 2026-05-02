# 🫁 Chest X-Ray AI Classifier

A dual-model medical image classification system built with PyTorch and Streamlit.

## Features
- **Binary Classifier** — ResNet18 detecting Pneumonia vs Normal
- **14-Disease Detector** — EfficientNet-B0 on NIH ChestX-ray14 (Atelectasis, Cardiomegaly, Effusion, and 11 more)
- **Grad-CAM heatmaps** — visual explainability showing where the model looks
- **Training history charts** — loss and accuracy curves with Plotly
- **Model comparison tab** — side-by-side architecture comparison

## Setup

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

## Datasets

**Binary model:**
- Download from: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Place at: `data/chest_xray/train`, `data/chest_xray/val`, `data/chest_xray/test`

**Multi-class model:**
- Download from: https://www.kaggle.com/datasets/nih-chest-xrays/data
- Place images at: `data/nih/images/`
- Place CSV at: `data/nih/Data_Entry_2017.csv`

## Train

```bash
# Train binary model (Pneumonia vs Normal)
python train_binary.py

# Train multi-class model (14 diseases)
python train_multiclass.py
```

## Run

```bash
streamlit run app.py
```

## Tech Stack
| Component | Technology |
|---|---|
| Binary Model | ResNet18 (PyTorch) |
| Multi-class Model | EfficientNet-B0 (PyTorch) |
| Explainability | Grad-CAM |
| UI | Streamlit + Plotly |
| Deployment | Streamlit Cloud |

## Disclaimer
This project is for educational purposes only and is not intended for clinical use.

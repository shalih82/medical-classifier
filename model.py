import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
import cv2

# ─── Disease labels for multi-class NIH model ───────────────────────────────
NIH_CLASSES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]

BINARY_CLASSES = ['Normal', 'Pneumonia']


# ─── Binary model (Pneumonia vs Normal) ─────────────────────────────────────
def build_binary_model(num_classes=2):
    model = models.resnet18(weights='IMAGENET1K_V1')
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )
    return model


# ─── Multi-class model (14 diseases - NIH) ──────────────────────────────────
def build_multiclass_model(num_classes=14):
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    return model


# ─── Grad-CAM ────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None, multilabel=False, threshold=0.5):
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        output = self.model(input_tensor)

        if multilabel:
            # For multi-label: use class_idx directly
            if class_idx is None:
                probs = torch.sigmoid(output[0])
                class_idx = probs.argmax().item()
            score = output[0, class_idx]
        else:
            if class_idx is None:
                class_idx = output.argmax(dim=1).item()
            score = output[0, class_idx]

        self.model.zero_grad()
        score.backward()

        if self.gradients is None or self.activations is None:
            return np.zeros((224, 224))

        pooled_grads = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (pooled_grads * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, (224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        mn, mx = cam.min(), cam.max()
        if mx - mn > 1e-8:
            cam = (cam - mn) / (mx - mn)
        return cam

    def remove_hooks(self):
        self._fwd.remove()
        self._bwd.remove()


def overlay_heatmap(original_img, cam, alpha=0.45):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    original_img = np.array(original_img, dtype=np.float32)
    heatmap = np.array(heatmap, dtype=np.float32)
    overlay = heatmap * alpha + original_img * (1 - alpha)
    return np.uint8(overlay)

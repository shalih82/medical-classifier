"""
train_binary.py
Trains ResNet18 on the Kaggle Chest X-Ray Pneumonia dataset.
Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Place dataset at: data/chest_xray/train, data/chest_xray/val, data/chest_xray/test
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import build_binary_model
import os, json

# ─── Remove Mac junk files ───────────────────────────────────────────────────
print("Cleaning junk files...")
for root, dirs, files in os.walk('data/chest_xray'):
    for f in files:
        if f.startswith('._') or f == '.DS_Store':
            os.remove(os.path.join(root, f))

# ─── Transforms ─────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ─── Datasets ────────────────────────────────────────────────────────────────
train_data = datasets.ImageFolder('data/chest_xray/train', transform=train_tf)
val_data   = datasets.ImageFolder('data/chest_xray/val',   transform=val_tf)

# Use subset for quick testing — remove these 2 lines for full training
train_data = Subset(train_data, range(min(1000, len(train_data))))
val_data   = Subset(val_data,   range(min(200,  len(val_data))))

train_loader = DataLoader(train_data, batch_size=32, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_data,   batch_size=32, shuffle=False, num_workers=0)

# ─── Model ───────────────────────────────────────────────────────────────────
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model     = build_binary_model(num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ─── Training loop ───────────────────────────────────────────────────────────
EPOCHS  = 10
history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

print(f"Training on: {device}")
print(f"Train samples: {len(train_data)} | Val samples: {len(val_data)}\n")

for epoch in range(EPOCHS):
    # Train
    model.train()
    total_loss, correct = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (outputs.argmax(1) == labels).sum().item()

    train_acc = correct / len(train_data) * 100

    # Validate
    model.eval()
    val_correct = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs     = model(images)
            val_correct += (outputs.argmax(1) == labels).sum().item()
    val_acc = val_correct / len(val_data) * 100

    scheduler.step()
    history['train_loss'].append(round(total_loss, 3))
    history['train_acc'].append(round(train_acc, 2))
    history['val_acc'].append(round(val_acc, 2))

    print(f"Epoch {epoch+1:02d}/{EPOCHS}  "
          f"Loss: {total_loss:.3f}  "
          f"Train Acc: {train_acc:.1f}%  "
          f"Val Acc: {val_acc:.1f}%")

# ─── Save model & history ────────────────────────────────────────────────────
torch.save(model.state_dict(), 'binary_weights.pth')
with open('binary_history.json', 'w') as f:
    json.dump(history, f)

print("\nDone! Saved: binary_weights.pth and binary_history.json")

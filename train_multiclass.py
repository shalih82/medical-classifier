"""
train_multiclass.py
Trains EfficientNet-B0 on NIH ChestX-ray14 dataset (14 diseases, multi-label).
Dataset: https://www.kaggle.com/datasets/nih-chest-xrays/data
Place images at: data/nih/images/
Place labels CSV at: data/nih/Data_Entry_2017.csv
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
import os, json
from model import build_multiclass_model, NIH_CLASSES

# ─── Custom Dataset ──────────────────────────────────────────────────────────
class NIHChestDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df        = df.reset_index(drop=True)
        self.img_dir   = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['Image Index'])
        image    = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # Multi-hot label vector
        labels      = torch.zeros(14)
        finding     = row['Finding Labels']
        if finding != 'No Finding':
            for disease in finding.split('|'):
                disease = disease.strip()
                if disease in NIH_CLASSES:
                    labels[NIH_CLASSES.index(disease)] = 1.0
        return image, labels


# ─── Transforms ──────────────────────────────────────────────────────────────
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

# ─── Load CSV ─────────────────────────────────────────────────────────────────
CSV_PATH = 'data/nih/sample_labels.csv'
IMG_DIR  = 'data/nih/images'

df = pd.read_csv(CSV_PATH)
# Sample CSV uses these exact column names
df = df[['Image Index', 'Finding Labels']]
df.columns = df.columns.str.strip()  # remove any extra spaces

df = df.sample(n=min(5000, len(df)), random_state=42).reset_index(drop=True)

split     = int(0.8 * len(df))
train_df  = df[:split]
val_df    = df[split:]

train_dataset = NIHChestDataset(train_df, IMG_DIR, transform=train_tf)
val_dataset   = NIHChestDataset(val_df,   IMG_DIR, transform=val_tf)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False, num_workers=0)

# ─── Model ───────────────────────────────────────────────────────────────────
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model     = build_multiclass_model(num_classes=14).to(device)
criterion = nn.BCEWithLogitsLoss()    # Multi-label loss
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ─── Training loop ────────────────────────────────────────────────────────────
EPOCHS  = 10
history = {'train_loss': [], 'val_loss': []}

print(f"Training on: {device}")
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")
print(f"Classes: {NIH_CLASSES}\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Validation loss
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs   = model(images)
            val_loss += criterion(outputs, labels).item()

    scheduler.step()
    history['train_loss'].append(round(total_loss, 3))
    history['val_loss'].append(round(val_loss, 3))

    print(f"Epoch {epoch+1:02d}/{EPOCHS}  "
          f"Train Loss: {total_loss:.3f}  "
          f"Val Loss: {val_loss:.3f}")

# ─── Save ─────────────────────────────────────────────────────────────────────
torch.save(model.state_dict(), 'multiclass_weights.pth')
with open('multiclass_history.json', 'w') as f:
    json.dump(history, f)

print("\nDone! Saved: multiclass_weights.pth and multiclass_history.json")

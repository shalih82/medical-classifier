import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import build_model
import os

# Delete all junk Mac files before loading
for root, dirs, files in os.walk('data/chest_xray'):
    for f in files:
        if f.startswith('._') or f == '.DS_Store':
            os.remove(os.path.join(root, f))
            print(f"Removed junk file: {f}")

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_data = datasets.ImageFolder('data/chest_xray/train', transform=train_transforms)
val_data   = datasets.ImageFolder('data/chest_xray/val',   transform=val_transforms)

# Use 500 images for quick training (remove these 2 lines for full training later)
train_data = Subset(train_data, range(min(500, len(train_data))))
val_data   = Subset(val_data,   range(min(100, len(val_data))))

train_loader = DataLoader(train_data, batch_size=16, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_data,   batch_size=16, shuffle=False, num_workers=0)

model     = build_model(num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    total_loss, correct = 0, 0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()

    acc = correct / len(train_data) * 100
    print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {total_loss:.3f}  Accuracy: {acc:.1f}%")

torch.save(model.state_dict(), 'model_weights.pth')
print("Done! Model saved as model_weights.pth")

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ---------- Settings ----------
DATA_DIR = Path(__file__).resolve().parent.parent / "dataset"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 5
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)

# ---------- Image preprocessing ----------
train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(3),
    transforms.ColorJitter(brightness=0.08, contrast=0.08),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

eval_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# ---------- Load dataset ----------
train_data = datasets.ImageFolder(
    DATA_DIR / "train", transform=train_transforms
)
val_data = datasets.ImageFolder(
    DATA_DIR / "val", transform=eval_transforms
)
test_data = datasets.ImageFolder(
    DATA_DIR / "test", transform=eval_transforms
)

print("Classes:", train_data.class_to_idx)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Test images:", len(test_data))

if train_data.class_to_idx != val_data.class_to_idx:
    raise ValueError("Training and validation class folders do not match.")
if train_data.class_to_idx != test_data.class_to_idx:
    raise ValueError("Training and test class folders do not match.")

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

# ---------- Build MobileNetV3 Small ----------
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)

# Freeze the pretrained feature extractor for this first experiment.
for parameter in model.features.parameters():
    parameter.requires_grad = False

input_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(input_features, len(train_data.classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.classifier.parameters(), lr=0.001
)

# ---------- Evaluation function ----------
def evaluate(loader):
    model.eval()
    correct = 0
    total = 0
    loss_total = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_total += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total if total else 0.0
    average_loss = loss_total / total if total else 0.0
    return average_loss, accuracy

# ---------- Training ----------
best_val_accuracy = -1.0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_accuracy = correct / total
    val_loss, val_accuracy = evaluate(val_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Train accuracy: {train_accuracy:.2%} | "
        f"Val loss: {val_loss:.4f} | "
        f"Val accuracy: {val_accuracy:.2%}"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        torch.save(model.state_dict(), MODEL_DIR / "mobilenet_best.pth")

# ---------- Test the best saved model ----------
model.load_state_dict(
    torch.load(
        MODEL_DIR / "mobilenet_best.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

test_loss, test_accuracy = evaluate(test_loader)

with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as file:
    json.dump(train_data.classes, file, indent=2)

print("\nTraining finished.")
print(f"Best validation accuracy: {best_val_accuracy:.2%}")
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.2%}")
print("Model saved to:", MODEL_DIR / "mobilenet_best.pth")

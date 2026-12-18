
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

# Project locations
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "train_model.py" / "models"
MODEL_PATH = MODEL_DIR / "mobilenet_best.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
TEST_DIR = PROJECT_DIR / "dataset" / "test"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16

# Load class names
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

# Prepare test images
image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=image_transform
)

if test_dataset.classes != class_names:
    raise ValueError(
        f"Class mismatch! Dataset: {test_dataset.classes}, "
        f"Model: {class_names}"
    )

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Rebuild the trained model
model = models.mobilenet_v3_small(weights=None)
input_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(input_features, len(class_names))

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# Evaluate all test images
confusion = [
    [0 for _ in class_names]
    for _ in class_names
]

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

        for actual, predicted in zip(labels, predictions):
            confusion[actual.item()][predicted.item()] += 1

# Overall accuracy
accuracy = correct / total * 100

print("\n========== MODEL EVALUATION ==========")
print("Device:", DEVICE)
print("Total test images:", total)
print(f"Accuracy: {accuracy:.2f}%")

# Confusion matrix
print("\nConfusion Matrix")
print("Rows = Actual | Columns = Predicted")
print("Classes:", class_names)

for row in confusion:
    print(row)

# Precision, recall and F1-score for each class
print("\nClass-wise Metrics")

for i, name in enumerate(class_names):
    true_positive = confusion[i][i]
    false_positive = sum(confusion[row][i] for row in range(len(class_names))) - true_positive
    false_negative = sum(confusion[i]) - true_positive

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n{name}")
    print(f"  Precision: {precision * 100:.2f}%")
    print(f"  Recall:    {recall * 100:.2f}%")
    print(f"  F1-score:  {f1 * 100:.2f}%")

print("\nNote: Results apply only to this synthetic test dataset.")

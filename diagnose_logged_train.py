
import csv
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models_v2v3"

CHECKPOINT = MODEL_DIR / "mobilenet_v2v3_448_logged_best.pth"
CLASSES = ["synthetically_altered", "unaltered"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    ROOT / "dataset_v3" / "train",
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)

model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(
    model.classifier[3].in_features, 2
)

state = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state)
model.to(DEVICE)
model.eval()

confusion = [[0, 0], [0, 0]]
confidence_sum = [0.0, 0.0]
prediction_counts = [0, 0]
correct = 0
total = 0
rows = []

with torch.no_grad():
    for images, labels in loader:
        images = images.to(DEVICE)
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        predictions = outputs.argmax(dim=1)
        confidences = probabilities.max(dim=1).values

        for index, (actual, predicted, confidence) in enumerate(
            zip(
                labels.tolist(),
                predictions.cpu().tolist(),
                confidences.cpu().tolist()
            )
        ):
            image_path = dataset.samples[total][0]

            confusion[actual][predicted] += 1
            prediction_counts[predicted] += 1
            confidence_sum[actual] += confidence
            correct += int(actual == predicted)
            total += 1

            rows.append({
                "filename": Path(image_path).name,
                "relative_path": str(Path(image_path).relative_to(ROOT)),
                "actual": CLASSES[actual],
                "predicted": CLASSES[predicted],
                "confidence": round(confidence * 100, 2),
                "correct": actual == predicted
            })

csv_path = ROOT / "logged_train_predictions.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== LOGGED 448px TRAIN DIAGNOSTIC ==========")
print("Checkpoint:", CHECKPOINT.name)
print("Images:", total)
print(f"Accuracy: {correct / total * 100:.2f}%")

print("\nConfusion matrix:")
print(confusion)

print("\nPrediction distribution:")
for i, name in enumerate(CLASSES):
    print(name, prediction_counts[i])

print("\nAverage confidence by actual class:")
for i, name in enumerate(CLASSES):
    print(name, f"{confidence_sum[i] / sum(confusion[i]) * 100:.2f}%")

print("\nPer-image predictions saved to:", csv_path.name)

import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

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

print("Classes:", dataset.classes)

selected = []
for class_index in range(2):
    indices = [
        i for i, (_, label) in enumerate(dataset.samples)
        if label == class_index
    ]
    selected.extend(indices[:16])

small_dataset = Subset(dataset, selected)

loader = DataLoader(
    small_dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0
)

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)
model.classifier[3] = nn.Linear(
    model.classifier[3].in_features, 2
)
model.to(DEVICE)

# Keep BatchNorm running statistics fixed.
def set_training_mode():
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0003
)
criterion = nn.CrossEntropyLoss()

print("\nStarting 448px overfit test...")
print("Images:", len(small_dataset))
print("Device:", DEVICE)

for epoch in range(50):
    set_training_mode()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch {epoch + 1:02d}/50 | "
            f"Loss: {total_loss / total:.4f} | "
            f"Accuracy: {correct / total * 100:.2f}%"
        )

print("\n448px overfit test complete.")

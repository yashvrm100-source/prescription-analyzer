import gc
import random
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
EPOCHS = 50
BATCH_SIZE = 2
LEARNING_RATE = 0.0003

CLASSES = ["synthetically_altered", "unaltered"]

class PrescriptionSubset(Dataset):
    def __init__(self, samples, image_size):
        self.samples = samples
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


base = datasets.ImageFolder(ROOT / "dataset_v3" / "train")

selected = []
for class_index in range(2):
    indices = [
        i for i, (_, label) in enumerate(base.samples)
        if label == class_index
    ]
    selected.extend(indices[:16])

samples = [base.samples[i] for i in selected]

print("Classes:", base.classes)
print("Images:", len(samples))
print("Device:", DEVICE)

def run_experiment(image_size):
    print(f"\n========== {image_size}px EXPERIMENT ==========")

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    dataset = PrescriptionSubset(samples, image_size)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    eval_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT
    )

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features, 2
    )
    model.to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()

        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total_loss = 0.0
        total = 0

        with torch.no_grad():
            for images, labels in eval_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                total_loss += loss.item() * labels.size(0)
                correct += (
                    outputs.argmax(1) == labels
                ).sum().item()
                total += labels.size(0)

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1:02d}/{EPOCHS} | "
                f"Loss: {total_loss / total:.4f} | "
                f"Accuracy: {correct / total * 100:.2f}%"
            )

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


run_experiment(224)
run_experiment(448)

print("\nCOMPARISON COMPLETE")

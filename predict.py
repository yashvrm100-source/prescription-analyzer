
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Project locations
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "train_model.py" / "models"
MODEL_PATH = MODEL_DIR / "mobilenet_best.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224

# Check required files
if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
    raise FileNotFoundError(
        f"Model files not found in: {MODEL_DIR}"
    )

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

# Rebuild the same model architecture used during training
model = models.mobilenet_v3_small(weights=None)
input_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(input_features, len(class_names))

state_dict = torch.load(
    MODEL_PATH, map_location=DEVICE, weights_only=True
)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# Use the same image normalization as training
image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

def predict_image(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        print(f"Image not found: {image_path}")
        return

    image = Image.open(image_path).convert("RGB")
    image_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = probabilities.argmax().item()
    predicted_class = class_names[predicted_index]
    confidence = probabilities[predicted_index].item() * 100

    print("\n--- Image Analysis ---")
    print("Image:", image_path.name)
    print("Predicted class:", predicted_class)
    print(f"Model confidence: {confidence:.2f}%")
    print("\nClass probabilities:")

    for index, name in enumerate(class_names):
        print(f"  {name}: {probabilities[index].item() * 100:.2f}%")

    print(
        "\nNote: This prototype detects patterns in synthetic examples. "
        "It cannot establish whether a real prescription is counterfeit."
    )

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python predict.py "path-to-image.png"')
        sys.exit(1)

    predict_image(sys.argv[1])

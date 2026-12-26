
import json
from pathlib import Path
from text_analyzer import analyze_text
from decision_engine import generate_report

import torch
import torch.nn as nn
import pytesseract
from PIL import Image
from torchvision import models, transforms
import time

# =====================================
# 1. PROJECT CONFIGURATION
# =====================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_DIR / "train_model.py" / "models"
MODEL_PATH = MODEL_DIR / "mobilenet_best.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
MODEL_NAME = "MobileNetV3-Small"
MODEL_VERSION = "v1.0-baseline"

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

model = models.mobilenet_v3_small(weights=None)

input_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(
    input_features, len(class_names)
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# =====================================
# 3. IMAGE PREPROCESSING
# =====================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# 4. UNIFIED ANALYSIS
# =====================================

def analyze_prescription(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:
        return analyze_image(image)


def analyze_image(image):
    start_time = time.perf_counter()

    image = image.convert("RGB")
    # AI classification
    image_tensor = (
        image_transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = probabilities.argmax().item()
    predicted_class = class_names[predicted_index]
    confidence = probabilities[predicted_index].item() * 100

    # OCR text extraction
    extracted_text = pytesseract.image_to_string(image)
    text_findings = analyze_text(extracted_text)
    # =================================
    # 5. DISPLAY REPORT
    # =================================

    print("\n" + "=" * 45)
    print("       PRESCRIPTION ANALYZER")
    print("=" * 45)

    print("\nIMAGE CLASSIFICATION")
    print("--------------------")
    print("Predicted class:", predicted_class)
    print(f"Model confidence: {confidence:.2f}%")

    print("\nCLASS PROBABILITIES")

    for index, name in enumerate(class_names):
        percentage = probabilities[index].item() * 100
        print(f"{name}: {percentage:.2f}%")

    print("\nEXTRACTED PRESCRIPTION TEXT")
    print("---------------------------")

    if extracted_text.strip():
        print(extracted_text)
    else:
        print("No readable text detected.")

    report = generate_report(predicted_class, confidence, text_findings)

    report["extracted_text"] = extracted_text

    report["class_probabilities"] = {
        name: round(probabilities[index].item() * 100, 2)
        for index, name in enumerate(class_names)
    }

    report["model_name"] = MODEL_NAME
    report["model_version"] = MODEL_VERSION

    report["processing_time_ms"] = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    return report

    print("\n" + "=" * 45)
    print("Analysis complete.")
    print("This is an experimental synthetic-data prototype.")
    print("It cannot establish prescription authenticity.")
    print("=" * 45)

    return report


# =====================================
# 6. RUN PROGRAM
# =====================================

if __name__ == "__main__":

    image_path = input(
        "\nEnter prescription image path: "
    ).strip().strip('"')

    analyze_prescription(image_path)

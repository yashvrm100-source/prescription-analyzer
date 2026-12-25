
import json
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_DIR / "models_v2v3"
CHECKPOINT_PATH = MODEL_DIR / "mobilenet_v2v3_448_best.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names_448.json"

V2_TEST_DIR = PROJECT_DIR / "dataset_v2" / "test"
V3_TEST_DIR = PROJECT_DIR / "dataset_v3" / "test"

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image preprocessing (matches 448px training evaluation)
TRANSFORM = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load class names
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    CLASS_NAMES = json.load(file)


def load_model():

    model = models.mobilenet_v3_small(weights=None)

    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(input_features, len(CLASS_NAMES))

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    return model


def predict_image(model, image_path):

    image = Image.open(image_path).convert("RGB")
    image_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    predicted_index = torch.argmax(probabilities, dim=1).item()

    predicted_class = CLASS_NAMES[predicted_index]
    confidence = probabilities[0][predicted_index].item() * 100

    return predicted_class, confidence


def inspect_dataset(model, dataset_dir, dataset_name):

    results = []

    for actual_class in CLASS_NAMES:

        class_dir = dataset_dir / actual_class

        if not class_dir.is_dir():
            raise FileNotFoundError(class_dir)

        for image_path in sorted(class_dir.iterdir()):

            if image_path.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
                continue

            predicted_class, confidence = predict_image(
                model, image_path
            )

            results.append({
                "dataset": dataset_name,
                "image": image_path.name,
                "actual": actual_class,
                "predicted": predicted_class,
                "confidence": round(confidence, 2),
                "correct": actual_class == predicted_class
            })

    return results


def main():

    print(f"Using device: {DEVICE}")
    print("Loading 448px trained model...")

    model = load_model()

    print("\nInspecting V2 test dataset...")
    v2_results = inspect_dataset(model, V2_TEST_DIR, "V2")

    print("Inspecting V3 test dataset...")
    v3_results = inspect_dataset(model, V3_TEST_DIR, "V3")

    all_results = v2_results + v3_results

    output_path = PROJECT_DIR / "prediction_inspection_448.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset",
                "image",
                "actual",
                "predicted",
                "confidence",
                "correct"
            ]
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\n--- 448px INSPECTION SUMMARY ---")

    for dataset_name, results in [
        ("V2", v2_results),
        ("V3", v3_results)
    ]:

        correct = sum(result["correct"] for result in results)
        total = len(results)

        print(f"\n{dataset_name}: {correct}/{total} correct")
        print(f"Accuracy: {correct / total:.2%}" if total else "No images found")

        for actual_class in CLASS_NAMES:
            for predicted_class in CLASS_NAMES:

                count = sum(
                    1 for result in results
                    if result["actual"] == actual_class
                    and result["predicted"] == predicted_class
                )

                print(
                    f"Actual: {actual_class} | "
                    f"Predicted: {predicted_class} | "
                    f"Count: {count}"
                )

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()

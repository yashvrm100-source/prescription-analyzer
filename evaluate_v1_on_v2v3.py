from pathlib import Path

import torch
from PIL import Image

from analyze_prescription import (
    model,
    image_transform,
    class_names,
    DEVICE,
    MODEL_VERSION
)

PROJECT_DIR = Path(__file__).resolve().parent

DATASETS = {
    "V2": PROJECT_DIR / "dataset_v2" / "test",
    "V3": PROJECT_DIR / "dataset_v3" / "test"
}


@torch.inference_mode()
def evaluate(dataset_name, dataset_path):

    tp = tn = fp = fn = 0

    for actual_class in class_names:

        class_dir = dataset_path / actual_class

        if not class_dir.is_dir():
            raise FileNotFoundError(class_dir)

        for image_path in sorted(class_dir.iterdir()):

            if image_path.suffix.lower() not in [
                ".png", ".jpg", ".jpeg"
            ]:
                continue

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = image_transform(image).unsqueeze(0).to(DEVICE)

            output = model(tensor)
            predicted = class_names[output.argmax(dim=1).item()]

            if actual_class == "synthetically_altered":
                if predicted == "synthetically_altered":
                    tp += 1
                else:
                    fn += 1
            else:
                if predicted == "unaltered":
                    tn += 1
                else:
                    fp += 1

    total = tp + tn + fp + fn

    if total == 0:
        raise ValueError("No test images found.")

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n========== {dataset_name} RESULTS ==========")

    print("Total images:", total)
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-score:  {f1:.2%}")

    print("\nConfusion Matrix")
    print("True Positives:", tp)
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)


if __name__ == "__main__":

    print("Model:", MODEL_VERSION)
    print("Device:", DEVICE)
    print("Classes:", class_names)

    for name, path in DATASETS.items():
        evaluate(name, path)

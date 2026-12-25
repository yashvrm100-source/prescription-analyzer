
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms, models


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

V2_DIR = PROJECT_DIR / "dataset_v2"
V3_DIR = PROJECT_DIR / "dataset_v3"

MODEL_DIR = PROJECT_DIR / "models_v2v3"

CHECKPOINT_PATH = MODEL_DIR / "mobilenet_v2v3_448_logged_best.pth"
HISTORY_PATH = MODEL_DIR / "training_history_448_logged.json"
CLASS_NAMES_PATH = MODEL_DIR / "class_names_448_logged.json"

BATCH_SIZE = 2

HEAD_EPOCHS = 5
FINE_TUNE_EPOCHS = 10

IMAGE_SIZE = 448

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "synthetically_altered",
    "unaltered",
]

EXPECTED_COUNTS = {
    "v2_train": (336, 168),
    "v2_val": (72, 36),
    "v2_test": (72, 36),

    "v3_train": (840, 420),
    "v3_val": (180, 90),
    "v3_test": (180, 90),
}


# ==================================================
# 2. SAFETY AND REPRODUCIBILITY
# ==================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if not V2_DIR.is_dir():
    raise FileNotFoundError(V2_DIR)

if not V3_DIR.is_dir():
    raise FileNotFoundError(V3_DIR)

if (
    CHECKPOINT_PATH.exists()
    or CLASS_NAMES_PATH.exists()
    or HISTORY_PATH.exists()
):
    raise FileExistsError(
        "An existing V2+V3 model was found. "
        "The existing model will not be overwritten."
    )

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("   MOBILE NET V2 + V3 TRAINING")
print("======================================")

print("Using device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Batch size:", BATCH_SIZE)
print("Image size:", IMAGE_SIZE)


# ==================================================
# 3. IMAGE PREPROCESSING
# ==================================================

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomRotation(3),

    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08
    ),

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


# ==================================================
# 4. DATASET LOADING AND VALIDATION
# ==================================================

def load_split(dataset_root, split, version, transform):

    folder = dataset_root / split

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    dataset = datasets.ImageFolder(
        folder,
        transform=transform
    )

    expected_total, expected_per_class = EXPECTED_COUNTS[
        f"{version}_{split}"
    ]

    if dataset.classes != CLASS_NAMES:
        raise ValueError(
            f"{version}/{split} class ordering mismatch: "
            f"{dataset.classes}"
        )

    if len(dataset) != expected_total:
        raise ValueError(
            f"{version}/{split}: expected "
            f"{expected_total} images, found {len(dataset)}"
        )

    class_counts = Counter(dataset.targets)

    for class_name, class_index in dataset.class_to_idx.items():

        actual_count = class_counts[class_index]

        if actual_count != expected_per_class:
            raise ValueError(
                f"{version}/{split}/{class_name}: expected "
                f"{expected_per_class}, found {actual_count}"
            )

    print(
        f"{version.upper()} {split}: "
        f"{len(dataset)} images | "
        f"Classes: {dataset.class_to_idx}"
    )

    return dataset


print("\n========== LOADING DATASETS ==========")

# Dataset V2
v2_train = load_split(
    V2_DIR, "train", "v2", train_transforms
)

v2_val = load_split(
    V2_DIR, "val", "v2", eval_transforms
)

v2_test = load_split(
    V2_DIR, "test", "v2", eval_transforms
)


# Dataset V3
v3_train = load_split(
    V3_DIR, "train", "v3", train_transforms
)

v3_val = load_split(
    V3_DIR, "val", "v3", eval_transforms
)

v3_test = load_split(
    V3_DIR, "test", "v3", eval_transforms
)


# ==================================================
# 5. COMBINE TRAINING AND VALIDATION DATASETS
# ==================================================

train_data = ConcatDataset([
    v2_train,
    v3_train
])

val_data = ConcatDataset([
    v2_val,
    v3_val
])

print("\n========== COMBINED DATA ==========")

print("Training images:", len(train_data))
print("Validation images:", len(val_data))

print("\nTest datasets remain separate.")

print("V2 test images:", len(v2_test))
print("V3 test images:", len(v3_test))


# ==================================================
# 6. CREATE DATA LOADERS
# ==================================================

PIN_MEMORY = DEVICE.type == "cuda"

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=PIN_MEMORY
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=PIN_MEMORY
)

v2_test_loader = DataLoader(
    v2_test,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=PIN_MEMORY
)

v3_test_loader = DataLoader(
    v3_test,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=PIN_MEMORY
)


# ==================================================
# 7. BUILD MOBILENETV3
# ==================================================

print("\n========== BUILDING MODEL ==========")

weights = models.MobileNet_V3_Small_Weights.DEFAULT

model = models.mobilenet_v3_small(
    weights=weights
)

# Freeze the feature extractor initially.
for parameter in model.features.parameters():
    parameter.requires_grad = False


# Replace the final classification layer.
input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(CLASS_NAMES)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()


# ==================================================
# 8. TRAINING FUNCTION
# ==================================================

def train_one_epoch(model, loader, optimizer, stage):

    model.train()

    if stage == "head":

        # Keep the pretrained feature extractor fixed,
        # including its BatchNorm running statistics.
        model.features.eval()

    else:

        # Keep earlier feature blocks in evaluation mode.
        # The final three blocks remain trainable.
        feature_blocks = list(model.features.children())

        for block in feature_blocks[:-3]:
            block.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    average_loss = running_loss / total

    accuracy = correct / total

    return average_loss, accuracy


# ==================================================
# 9. EVALUATION FUNCTION
# ==================================================

def evaluate(model, loader):

    model.eval()

    running_loss = 0.0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            running_loss += (
                loss.item() * labels.size(0)
            )

            total += labels.size(0)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    average_loss = running_loss / total if total else 0.0

    correct = sum(
        p == y
        for p, y in zip(all_predictions, all_labels)
    )

    accuracy = correct / total if total else 0.0

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "predictions": all_predictions,
        "labels": all_labels,
    }


# ==================================================
# 10. SAVE BEST MODEL
# ==================================================

def save_best_model(model, validation_accuracy):

    torch.save(
        model.state_dict(),
        CHECKPOINT_PATH
    )

    print(
        f"Best checkpoint updated: "
        f"{validation_accuracy:.2%}"
    )


best_val_accuracy = -1.0
training_history = []


def run_training_stage(
    stage_name,
    epochs,
    optimizer,
    stage
):

    global best_val_accuracy

    print(f"\n========== {stage_name} ==========")

    for epoch in range(epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            stage
        )

        validation = evaluate(
            model,
            val_loader
        )

        val_loss = validation["loss"]
        val_accuracy = validation["accuracy"]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.2%} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_accuracy:.2%}"
        )

        training_history.append({
            "stage": stage_name,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        with open(HISTORY_PATH, "w") as f:
            json.dump(training_history, f, indent=4)

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            save_best_model(
                model,
                best_val_accuracy
            )


# ==================================================
# 11. STAGE 1: TRAIN CLASSIFICATION LAYER
# ==================================================

head_optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)

run_training_stage(
    stage_name="STAGE 1: CLASSIFIER TRAINING",
    epochs=HEAD_EPOCHS,
    optimizer=head_optimizer,
    stage="head"
)


# ==================================================
# 12. STAGE 2: FINE-TUNE LAST THREE FEATURE BLOCKS
# ==================================================

feature_blocks = list(model.features.children())

last_blocks = feature_blocks[-3:]

for block in last_blocks:

    for parameter in block.parameters():
        parameter.requires_grad = True


feature_parameters = [
    parameter
    for block in last_blocks
    for parameter in block.parameters()
]

fine_tune_optimizer = torch.optim.Adam([
    {
        "params": feature_parameters,
        "lr": 0.0001,
    },
    {
        "params": model.classifier.parameters(),
        "lr": 0.0003,
    },
])


run_training_stage(
    stage_name="STAGE 2: FEATURE FINE-TUNING",
    epochs=FINE_TUNE_EPOCHS,
    optimizer=fine_tune_optimizer,
    stage="fine_tune"
)


# ==================================================
# 13. LOAD BEST VALIDATION CHECKPOINT
# ==================================================

print("\n========== LOADING BEST MODEL ==========")

best_state = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(best_state)


# ==================================================
# 14. FINAL TEST METRICS
# ==================================================

def calculate_metrics(results):

    predictions = results["predictions"]
    labels = results["labels"]

    altered_index = CLASS_NAMES.index(
        "synthetically_altered"
    )

    true_positive = sum(
        actual == altered_index and predicted == altered_index
        for actual, predicted in zip(labels, predictions)
    )

    false_negative = sum(
        actual == altered_index and predicted != altered_index
        for actual, predicted in zip(labels, predictions)
    )

    false_positive = sum(
        actual != altered_index and predicted == altered_index
        for actual, predicted in zip(labels, predictions)
    )

    true_negative = sum(
        actual != altered_index and predicted != altered_index
        for actual, predicted in zip(labels, predictions)
    )

    accuracy = (
        (true_positive + true_negative) / len(labels)
        if labels else 0.0
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "tp": true_positive,
        "fn": false_negative,
        "fp": false_positive,
        "tn": true_negative,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def print_test_report(name, loader):

    results = evaluate(model, loader)

    metrics = calculate_metrics(results)

    print(f"\n========== {name} ==========")

    print("Confusion Matrix")
    print("Rows = Actual | Columns = Predicted")
    print("Columns: Altered, Unaltered")

    print(
        "Actual Altered:   ",
        metrics["tp"],
        metrics["fn"]
    )

    print(
        "Actual Unaltered: ",
        metrics["fp"],
        metrics["tn"]
    )

    print(f"Accuracy:  {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall:    {metrics['recall']:.2%}")
    print(f"F1-score:  {metrics['f1']:.2%}")


print("\n======================================")
print("       FINAL MODEL EVALUATION")
print("======================================")

print("Best validation accuracy:", f"{best_val_accuracy:.2%}")

# Evaluate independently.
print_test_report(
    "DATASET V2 TEST RESULTS",
    v2_test_loader
)

print_test_report(
    "DATASET V3 TEST RESULTS",
    v3_test_loader
)


# ==================================================
# 15. SAVE CLASS MAPPING
# ==================================================

with open(
    CLASS_NAMES_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        CLASS_NAMES,
        file,
        indent=2
    )


print("\n======================================")
print("       TRAINING COMPLETED")
print("======================================")

print("Best validation accuracy:", f"{best_val_accuracy:.2%}")

print("New model:", CHECKPOINT_PATH)

print("Class names:", CLASS_NAMES_PATH)

print("Original V1 model remains untouched.")

print("V2 and V3 test results were kept separate.")
print("======================================")


from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR / "dataset_v2"

W, H = 640, 800
COUNT = 240
SEED = 42

CLASSES = ["unaltered", "synthetically_altered"]
SPLITS = ["train", "val", "test"]

# Never overwrite an existing dataset.
if ROOT.exists():
    raise FileExistsError(
        "dataset_v2 already exists. "
        "Rename or back it up before generating again."
    )

random.seed(SEED)


# ==========================================
# 2. DOCUMENT GENERATION
# ==========================================

def make_document(seed):

    rng = random.Random(seed)

    paper = rng.choice([
        "white",
        "#fcfcf7",
        "#f8f8f4"
    ])

    image = Image.new("RGB", (W, H), paper)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    border_width = rng.choice([1, 2, 3])

    draw.rectangle(
        (20, 20, 620, 780),
        outline="black",
        width=border_width
    )

    draw.text(
        (45, 40),
        "FICTIONAL TRAINING DOCUMENT",
        fill="black",
        font=font
    )

    draw.text(
        (45, 65),
        "NOT A REAL PRESCRIPTION",
        fill="red",
        font=font
    )

    draw.line(
        (40, 100, 600, 100),
        fill="black",
        width=2
    )

    fields = [
        (
            "clinic",
            "Training clinic",
            rng.choice([
                "North Demo Centre",
                "West Training Unit",
                "Central Sample Clinic"
            ])
        ),
        (
            "sample_id",
            "Sample ID",
            f"DEMO-{seed:04d}"
        ),
        (
            "subject",
            "Fictional subject",
            f"Sample Person {seed}"
        ),
        (
            "date",
            "Training date",
            f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        ),
        (
            "reference",
            "Reference code",
            f"REF-{rng.randint(1000, 9999)}"
        ),
        (
            "notes",
            "Document notes",
            "Training copy only"
        )
    ]

    field_positions = []
    y = 140

    for key, label, value in fields:

        draw.text(
            (45, y),
            label + ":",
            fill="black",
            font=font
        )

        draw.text(
            (235, y),
            value,
            fill="black",
            font=font
        )

        field_positions.append(
            (key, 235, y, value)
        )

        y += rng.randint(38, 44)

    draw.line(
        (40, 430, 600, 430),
        fill="gray",
        width=1
    )

    draw.text(
        (45, 450),
        "Additional training information",
        fill="black",
        font=font
    )

    draw.text(
        (45, 485),
        "No real medical instructions or medicines",
        fill="black",
        font=font
    )

    draw.text(
        (45, 755),
        "FOR AI TRAINING ONLY",
        fill="red",
        font=font
    )

    return image, field_positions, paper, font


# ==========================================
# 3. BENIGN VISUAL VARIATIONS
# ==========================================

def add_benign_marks(image, seed, field_positions, font):

    rng = random.Random(seed + 50000)
    draw = ImageDraw.Draw(image)

    # Harmless RECEIVED stamp
    if rng.random() < 0.40:

        stamp_color = rng.choice([
            "#245a9b",
            "#26734d",
            "#7a4b91"
        ])

        draw.rectangle(
            (420, 60, 570, 95),
            outline=stamp_color,
            width=2
        )

        draw.text(
            (435, 72),
            "RECEIVED",
            fill=stamp_color,
            font=font
        )

    # Harmless underline
    if rng.random() < 0.30:

        key, x, y, value = rng.choice(field_positions)

        draw.line(
            (x, y + 12, x + 55, y + 12),
            fill="#245a9b",
            width=1
        )

    # A neutral training note that can trigger
    # the current basic keyword detector.
    if rng.random() < 0.30:

        draw.text(
            (45, 700),
            "TRAINING NOTE: ALTERED IS A CLASS LABEL",
            fill="black",
            font=font
        )

    return image


# ==========================================
# 4. ALTERATION VARIATIONS
# ==========================================

def get_replacement(key, seed, rng):

    if key == "clinic":
        return rng.choice([
            "South Demo Centre",
            "East Training Unit"
        ])

    if key == "sample_id":
        return f"DEMO-{seed + 500:04d}"

    if key == "subject":
        return f"Sample Person {seed + 500}"

    if key == "date":
        return f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"

    if key == "reference":
        return f"REF-{rng.randint(1000, 9999)}"

    return rng.choice([
        "Updated training copy",
        "Revised sample record"
    ])


def apply_alteration(
    image,
    field_positions,
    paper,
    font,
    seed
):

    rng = random.Random(seed + 100000)

    key, x, y, old_value = rng.choice(field_positions)

    new_value = get_replacement(key, seed, rng)

    draw = ImageDraw.Draw(image)

    bbox = draw.textbbox(
        (x, y),
        old_value,
        font=font
    )

    method = rng.choice([
        "cover_replace",
        "strike_rewrite",
        "overprint",
        "append_correction"
    ])

    ink = rng.choice([
        "#202020",
        "#18385b",
        "#303030"
    ])

    # Method 1: Cover old text and replace it
    if method == "cover_replace":

        draw.rectangle(
            (
                bbox[0] - 2,
                bbox[1] - 1,
                bbox[2] + 4,
                bbox[3] + 2
            ),
            fill=paper
        )

        draw.text(
            (x, y),
            new_value,
            fill=ink,
            font=font
        )

    # Method 2: Strike through and rewrite
    elif method == "strike_rewrite":

        draw.line(
            (x, y + 6, bbox[2], y + 6),
            fill="#333333",
            width=1
        )

        draw.text(
            (x, y + 9),
            new_value,
            fill=ink,
            font=font
        )

    # Method 3: Write over existing text
    elif method == "overprint":

        draw.text(
            (
                x + rng.randint(1, 3),
                y + rng.randint(1, 3)
            ),
            new_value,
            fill=ink,
            font=font
        )

    # Method 4: Append a correction
    elif method == "append_correction":

        draw.text(
            (bbox[2] + 5, y),
            "/ " + new_value,
            fill=ink,
            font=font
        )

    return image


# ==========================================
# 5. CREATE TRAIN / VAL / TEST SPLITS
# ==========================================

indices = list(range(COUNT))
random.shuffle(indices)

train_end = int(COUNT * 0.70)
val_end = int(COUNT * 0.85)

splits = {
    "train": indices[:train_end],
    "val": indices[train_end:val_end],
    "test": indices[val_end:]
}


# ==========================================
# 6. GENERATE DATASET V2
# ==========================================

for split in SPLITS:

    for label in CLASSES:

        (ROOT / split / label).mkdir(
            parents=True,
            exist_ok=True
        )


for split, ids in splits.items():

    for idx in ids:

        image, fields, paper, font = make_document(idx)

        # Both versions share the same harmless
        # background annotations.
        image = add_benign_marks(
            image,
            idx,
            fields,
            font
        )

        unaltered = image.copy()
        altered = image.copy()

        altered = apply_alteration(
            altered,
            fields,
            paper,
            font,
            idx
        )

        unaltered.save(
            ROOT / split / "unaltered" / f"{idx:04d}.png"
        )

        altered.save(
            ROOT / split / "synthetically_altered" / f"{idx:04d}.png"
        )


# ==========================================
# 7. DATASET SUMMARY
# ==========================================

print("\nDATASET V2 GENERATED SUCCESSFULLY")

print("Total original documents:", COUNT)
print("Total images:", COUNT * 2)

for split in SPLITS:

    for label in CLASSES:

        folder = ROOT / split / label

        image_count = len(
            list(folder.glob("*.png"))
        )

        print(f"{split}/{label}: {image_count}")

print("\nOriginal dataset preserved.")
print("No real prescriptions or patient data used.")

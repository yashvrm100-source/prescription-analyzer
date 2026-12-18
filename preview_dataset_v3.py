
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_DIR / "dataset_v3"

MANIFEST_PATH = DATASET_ROOT / "manifest.csv"
OUTPUT_PATH = PROJECT_DIR / "dataset_v3_contact_sheet.png"

SPLIT = "test"

LAYOUTS = [
    "single_column",
    "two_column",
    "table",
    "boxed_cards",
    "compact_register",
    "sectioned",
]

CLASSES = [
    "unaltered",
    "synthetically_altered",
]

THUMBNAIL_SIZE = (280, 350)


# ==========================================
# 2. LOAD MANIFEST
# ==========================================

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(MANIFEST_PATH)

with open(
    MANIFEST_PATH,
    "r",
    newline="",
    encoding="utf-8",
) as file:

    records = list(csv.DictReader(file))

test_records = [
    record for record in records
    if record["split"] == SPLIT
]


# ==========================================
# 3. GROUP DOCUMENT PAIRS
# ==========================================

groups = {}

for record in test_records:

    key = (record["layout"], record["source_id"])

    groups.setdefault(key, {})[record["label"]] = record


selected_pairs = []

for layout in LAYOUTS:

    candidates = []

    for (current_layout, source_id), pair in groups.items():

        if current_layout != layout:
            continue

        if set(pair.keys()) != set(CLASSES):
            continue

        candidates.append((int(source_id), pair))

    if not candidates:
        raise RuntimeError(
            f"No complete test pair found for layout: {layout}"
        )

    source_id, pair = min(candidates, key=lambda item: item[0])

    selected_pairs.append((layout, source_id, pair))


# ==========================================
# 4. CREATE CONTACT SHEET
# ==========================================

WIDTH = 640
ROW_HEIGHT = 430
HEADER_HEIGHT = 75

HEIGHT = HEADER_HEIGHT + len(selected_pairs) * ROW_HEIGHT

sheet = Image.new(
    "RGB",
    (WIDTH, HEIGHT),
    "#eeeeee",
)

draw = ImageDraw.Draw(sheet)

title_font = ImageFont.load_default()
label_font = ImageFont.load_default()

draw.text(
    (20, 20),
    "DATASET V3 - VISUAL QUALITY AUDIT",
    fill="black",
    font=title_font,
)

draw.text(
    (20, 45),
    "Test split | Altered vs Unaltered",
    fill="black",
    font=label_font,
)


# ==========================================
# 5. DRAW EACH DOCUMENT PAIR
# ==========================================

for index, (layout, source_id, pair) in enumerate(selected_pairs):

    row_y = HEADER_HEIGHT + index * ROW_HEIGHT

    draw.text(
        (20, row_y),
        f"LAYOUT: {layout.upper()} | SOURCE ID: {source_id}",
        fill="black",
        font=title_font,
    )

    for column, label in enumerate(CLASSES):

        record = pair[label]

        image_path = DATASET_ROOT / record["relative_path"]

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image.thumbnail(
                THUMBNAIL_SIZE,
                getattr(Image, "Resampling", Image).LANCZOS,
            )

        x = 20 + column * 305
        image_y = row_y + 55

        caption = (
            f"ALTERED: {record['alteration_type']}"
            if label == "synthetically_altered"
            else "UNALTERED"
        )

        draw.text(
            (x, row_y + 30),
            caption,
            fill="black",
            font=label_font,
        )

        sheet.paste(image, (x, image_y))

        draw.rectangle(
            (
                x,
                image_y,
                x + image.width,
                image_y + image.height,
            ),
            outline="black",
            width=1,
        )


# ==========================================
# 6. SAVE CONTACT SHEET
# ==========================================

sheet.save(OUTPUT_PATH)

print("\nVISUAL PREVIEW GENERATED")
print("Layouts inspected:", len(selected_pairs))
print("Output:", OUTPUT_PATH)
print("Original dataset was not modified.")

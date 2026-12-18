
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_DIR / "dataset_v3"

EXPECTED_COUNTS = {
    "train": 420,
    "val": 90,
    "test": 90,
}

CLASSES = [
    "unaltered",
    "synthetically_altered",
]

EXPECTED_LAYOUTS = {
    "single_column",
    "two_column",
    "table",
    "boxed_cards",
    "compact_register",
    "sectioned",
}

EXPECTED_ALTERATIONS = {
    "cover_replace",
    "strike_rewrite",
    "overprint",
    "append_correction",
    "multi_field",
}

SHARED_METADATA = [
    "split",
    "layout",
    "header_style",
    "font_family",
    "font_size",
    "benign_marks",
    "rotation_degrees",
    "brightness_factor",
    "contrast_factor",
    "blur_radius",
    "jpeg_quality",
]

ERRORS = []
WARNINGS = []


def error(message):
    ERRORS.append(message)


def warning(message):
    WARNINGS.append(message)


# ==========================================
# 2. CHECK DATASET STRUCTURE
# ==========================================

def check_structure():

    print("\n[1] CHECKING DATASET STRUCTURE")

    if not DATASET_ROOT.is_dir():
        error("dataset_v3 folder does not exist.")
        return False

    for split in EXPECTED_COUNTS:

        for label in CLASSES:

            folder = DATASET_ROOT / split / label

            if not folder.is_dir():
                error(f"Missing folder: {folder}")

    manifest = DATASET_ROOT / "manifest.csv"

    if not manifest.is_file():
        error("manifest.csv is missing.")

    info = DATASET_ROOT / "DATASET_INFO.txt"

    if not info.is_file():
        error("DATASET_INFO.txt is missing.")

    if not ERRORS:
        print("Dataset folders and documentation found.")

    return not ERRORS


# ==========================================
# 3. READ AND VALIDATE MANIFEST
# ==========================================

def load_manifest():

    print("\n[2] CHECKING MANIFEST")

    manifest_path = DATASET_ROOT / "manifest.csv"

    if not manifest_path.is_file():
        return []

    try:
        with open(
            manifest_path,
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            records = list(csv.DictReader(file))

    except Exception as exc:
        error(f"Unable to read manifest: {exc}")
        return []

    if len(records) != 1200:
        error(
            f"Expected 1200 manifest entries, "
            f"found {len(records)}."
        )

    required_columns = {
        "filename",
        "relative_path",
        "source_id",
        "split",
        "label",
        "layout",
        "header_style",
        "font_family",
        "font_size",
        "alteration_type",
        "changed_fields",
        "benign_marks",
        "rotation_degrees",
        "brightness_factor",
        "contrast_factor",
        "blur_radius",
        "jpeg_quality",
    }

    if records:
        missing = required_columns - set(records[0].keys())

        if missing:
            error(f"Missing manifest columns: {sorted(missing)}")

    print("Manifest entries:", len(records))

    return records


# ==========================================
# 4. CHECK COUNTS AND FILES
# ==========================================

def check_files(records):

    print("\n[3] CHECKING IMAGE FILES")

    expected_paths = set()

    for split in EXPECTED_COUNTS:

        for label in CLASSES:

            folder = DATASET_ROOT / split / label

            if not folder.is_dir():
                continue

            actual_files = list(folder.glob("*.png"))

            expected = EXPECTED_COUNTS[split]

            print(
                f"{split}/{label}: "
                f"{len(actual_files)} images"
            )

            if len(actual_files) != expected:
                error(
                    f"{split}/{label}: expected "
                    f"{expected}, found {len(actual_files)}."
                )

    for record in records:

        relative_path = record.get("relative_path", "")

        if not relative_path:
            error("Manifest entry has an empty relative_path.")
            continue

        if relative_path in expected_paths:
            error(f"Duplicate manifest path: {relative_path}")

        expected_paths.add(relative_path)

        file_path = DATASET_ROOT / relative_path

        if not file_path.is_file():
            error(f"Missing image: {relative_path}")

    actual_paths = {
        path.relative_to(DATASET_ROOT).as_posix()
        for path in DATASET_ROOT.rglob("*.png")
    }

    missing = expected_paths - actual_paths
    unexpected = actual_paths - expected_paths

    if missing:
        error(f"{len(missing)} manifest images are missing.")

    if unexpected:
        error(f"{len(unexpected)} unlisted PNG files found.")

    print("Manifest-to-file comparison completed.")


# ==========================================
# 5. CHECK IMAGE INTEGRITY
# ==========================================

def check_images(records):

    print("\n[4] CHECKING IMAGE INTEGRITY")

    checked = 0
    damaged = 0

    for record in records:

        path = DATASET_ROOT / record["relative_path"]

        if not path.is_file():
            continue

        try:
            with Image.open(path) as image:

                image.load()

                if image.size != (640, 800):
                    error(
                        f"Incorrect dimensions: "
                        f"{record['relative_path']} "
                        f"{image.size}"
                    )

                if image.mode != "RGB":
                    error(
                        f"Incorrect image mode: "
                        f"{record['relative_path']} "
                        f"{image.mode}"
                    )

            checked += 1

        except Exception as exc:

            damaged += 1

            error(
                f"Damaged image: {record['relative_path']} "
                f"({exc})"
            )

    print("Images inspected:", checked)
    print("Damaged images:", damaged)


# ==========================================
# 6. CHECK PAIRED DOCUMENTS
# ==========================================

def check_pairs(records):

    print("\n[5] CHECKING ALTERED/UNALTERED PAIRS")

    grouped = defaultdict(list)

    for record in records:

        try:
            source_id = int(record["source_id"])
        except (ValueError, TypeError):
            error("Invalid source_id in manifest.")
            continue

        grouped[source_id].append(record)

    paired = 0

    for source_id, pair in grouped.items():

        if len(pair) != 2:
            error(
                f"Source {source_id} does not have exactly "
                f"two entries."
            )
            continue

        by_label = {
            record["label"]: record
            for record in pair
        }

        if set(by_label) != set(CLASSES):
            error(
                f"Source {source_id} has an incorrect class pair."
            )
            continue

        original = by_label["unaltered"]
        altered = by_label["synthetically_altered"]

        for field in SHARED_METADATA:

            if original[field] != altered[field]:
                error(
                    f"Source {source_id}: "
                    f"mismatched metadata '{field}'."
                )

        if original["alteration_type"] != "none":
            error(
                f"Source {source_id}: "
                "unaltered image has an alteration type."
            )

        if not altered["alteration_type"]:
            error(
                f"Source {source_id}: "
                "altered image has no alteration type."
            )

        if altered["alteration_type"] not in EXPECTED_ALTERATIONS:
            error(
                f"Source {source_id}: "
                "unknown alteration type."
            )

        if not altered["changed_fields"]:
            error(
                f"Source {source_id}: "
                "altered image has no changed fields."
            )

        original_path = (
            DATASET_ROOT / original["relative_path"]
        )

        altered_path = (
            DATASET_ROOT / altered["relative_path"]
        )

        if original_path.is_file() and altered_path.is_file():

            try:
                with Image.open(original_path) as image_a:
                    image_a.load()
                    original_image = image_a.copy()

                with Image.open(altered_path) as image_b:
                    image_b.load()
                    altered_image = image_b.copy()

                difference = ImageChops.difference(
                    original_image,
                    altered_image,
                )

                if difference.getbbox() is None:
                    error(
                        f"Source {source_id}: "
                        "altered and unaltered images are identical."
                    )

            except Exception as exc:
                error(
                    f"Source {source_id}: "
                    f"pair comparison failed ({exc})"
                )

        paired += 1

    print("Document pairs checked:", paired)

    if len(grouped) != 600:
        error(
            f"Expected 600 unique documents, "
            f"found {len(grouped)}."
        )


# ==========================================
# 7. CHECK DATA LEAKAGE AND VARIETY
# ==========================================

def check_splits_and_variety(records):

    print("\n[6] CHECKING SPLITS AND VARIETY")

    split_sources = defaultdict(set)

    layout_counts = Counter()
    alteration_counts = Counter()

    for record in records:

        try:
            source_id = int(record["source_id"])
        except (ValueError, TypeError):
            continue

        split = record["split"]

        split_sources[split].add(source_id)

        if record["layout"] not in EXPECTED_LAYOUTS:
            error(f"Unknown layout: {record['layout']}")

        if record["label"] == "unaltered":
            layout_counts[(split, record["layout"])] += 1

        if record["label"] == "synthetically_altered":

            alteration_counts[
                record["alteration_type"]
            ] += 1

    all_splits = list(split_sources.keys())

    for i, split_a in enumerate(all_splits):

        for split_b in all_splits[i + 1:]:

            overlap = (
                split_sources[split_a]
                & split_sources[split_b]
            )

            if overlap:
                error(
                    f"Data leakage between {split_a} "
                    f"and {split_b}: {len(overlap)} shared IDs."
                )

    print("\nUnique documents per split:")

    for split in EXPECTED_COUNTS:

        count = len(split_sources[split])

        print(f"{split}: {count}")

        if count != EXPECTED_COUNTS[split]:
            error(
                f"{split}: expected "
                f"{EXPECTED_COUNTS[split]} unique documents."
            )

        layouts_present = {
            layout
            for (current_split, layout), amount
            in layout_counts.items()
            if current_split == split and amount > 0
        }

        missing_layouts = EXPECTED_LAYOUTS - layouts_present

        if missing_layouts:
            error(
                f"{split} is missing layouts: "
                f"{sorted(missing_layouts)}"
            )

    print("\nAlteration method coverage:")

    for method in sorted(EXPECTED_ALTERATIONS):

        count = alteration_counts[method]

        print(f"{method}: {count}")

        if count == 0:
            error(f"Alteration method not represented: {method}")

    print("\nDocument layout coverage:")

    for layout in sorted(EXPECTED_LAYOUTS):

        total = sum(
            amount
            for (split, current_layout), amount
            in layout_counts.items()
            if current_layout == layout
        )

        print(f"{layout}: {total}")


# ==========================================
# 8. FINAL VALIDATION REPORT
# ==========================================

def main():

    print("\n====================================")
    print("       DATASET V3 QUALITY AUDIT")
    print("====================================")

    if not check_structure():
        print("\nDataset structure is incomplete.")
        return 1

    records = load_manifest()

    if not records:
        error("Manifest contains no records.")

    if records:

        check_files(records)
        check_images(records)
        check_pairs(records)
        check_splits_and_variety(records)

    print("\n====================================")
    print("            AUDIT RESULTS")
    print("====================================")

    print("Total errors:", len(ERRORS))
    print("Total warnings:", len(WARNINGS))

    for message in ERRORS:
        print("[ERROR]", message)

    for message in WARNINGS:
        print("[WARNING]", message)

    if ERRORS:

        print("\nDATASET V3 VALIDATION FAILED.")
        print("Do not train the model yet.")

        return 1

    print("\nDATASET V3 STRUCTURAL VALIDATION PASSED.")
    print("Image and metadata checks completed.")
    print("====================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())

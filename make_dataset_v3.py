
import csv
import io
import random
from pathlib import Path

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    ImageEnhance,
    ImageFilter,
)

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_ROOT = PROJECT_DIR / "dataset_v3"
BUILD_ROOT = PROJECT_DIR / "_dataset_v3_build_tmp"

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 800

TOTAL_DOCUMENTS = 600
SEED = 2026

CLASSES = [
    "unaltered",
    "synthetically_altered",
]

SPLITS = ["train", "val", "test"]

LAYOUTS = [
    "single_column",
    "two_column",
    "table",
    "boxed_cards",
    "compact_register",
    "sectioned",
]

ALTERATION_TYPES = [
    "cover_replace",
    "strike_rewrite",
    "overprint",
    "append_correction",
    "multi_field",
]


# Never overwrite an existing dataset or incomplete build.
if DATASET_ROOT.exists():
    raise FileExistsError(
        "dataset_v3 already exists. "
        "Existing data will not be overwritten."
    )

if BUILD_ROOT.exists():
    raise FileExistsError(
        "An earlier temporary build folder exists. "
        "Inspect it before proceeding: "
        f"{BUILD_ROOT}"
    )


# ==================================================
# 2. FONT CONFIGURATION
# ==================================================

FONT_PATHS = {
    "Arial": "C:/Windows/Fonts/arial.ttf",
    "Times New Roman": "C:/Windows/Fonts/times.ttf",
    "Courier New": "C:/Windows/Fonts/cour.ttf",
    "Georgia": "C:/Windows/Fonts/georgia.ttf",
    "Verdana": "C:/Windows/Fonts/verdana.ttf",
    "Calibri": "C:/Windows/Fonts/calibri.ttf",
}

BOLD_FONT_PATHS = {
    "Arial": "C:/Windows/Fonts/arialbd.ttf",
    "Times New Roman": "C:/Windows/Fonts/timesbd.ttf",
    "Courier New": "C:/Windows/Fonts/courbd.ttf",
    "Georgia": "C:/Windows/Fonts/georgiab.ttf",
    "Verdana": "C:/Windows/Fonts/verdanab.ttf",
    "Calibri": "C:/Windows/Fonts/calibrib.ttf",
}


AVAILABLE_FONTS = [
    name
    for name, path in FONT_PATHS.items()
    if Path(path).is_file()
]

if not AVAILABLE_FONTS:
    AVAILABLE_FONTS = ["PillowDefault"]


def load_font(font_name, size, bold=False):

    if font_name == "PillowDefault":
        return ImageFont.load_default()

    path = (
        BOLD_FONT_PATHS.get(font_name)
        if bold
        else FONT_PATHS.get(font_name)
    )

    if path and Path(path).is_file():
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass

    return ImageFont.load_default()


# ==================================================
# 3. FICTIONAL DOCUMENT INFORMATION
# ==================================================

def create_fields(source_id, rng):

    return [
        {
            "key": "clinic",
            "label": "Training clinic",
            "value": rng.choice([
                "North Demo Centre",
                "West Training Unit",
                "Central Sample Clinic",
                "East Demo Office",
            ]),
        },
        {
            "key": "record_id",
            "label": "Sample ID",
            "value": f"DEMO-{source_id:04d}",
        },
        {
            "key": "subject",
            "label": "Fictional subject",
            "value": f"Sample Person {source_id + 100}",
        },
        {
            "key": "date",
            "label": "Training date",
            "value": (
                f"2026-{rng.randint(1, 12):02d}-"
                f"{rng.randint(1, 28):02d}"
            ),
        },
        {
            "key": "reference",
            "label": "Reference code",
            "value": f"REF-{rng.randint(1000, 9999)}",
        },
        {
            "key": "purpose",
            "label": "Document purpose",
            "value": rng.choice([
                "Training copy only",
                "Computer vision exercise",
                "Sample record",
                "Educational use only",
            ]),
        },
    ]


# ==================================================
# 4. DOCUMENT FIELD DRAWING
# ==================================================

def draw_field(
    draw,
    field,
    label_x,
    label_y,
    value_x,
    value_y,
    label_font,
    value_font,
    text_color,
    label_color,
):

    draw.text(
        (label_x, label_y),
        field["label"],
        fill=label_color,
        font=label_font,
    )

    draw.text(
        (value_x, value_y),
        field["value"],
        fill=text_color,
        font=value_font,
    )

    bbox = draw.textbbox(
        (value_x, value_y),
        field["value"],
        font=value_font,
    )

    result = field.copy()

    result["x"] = value_x
    result["y"] = value_y
    result["bbox"] = bbox

    return result


# ==================================================
# 5. DOCUMENT GENERATOR
# ==================================================

def make_document(source_id, rng):

    paper_color = rng.choice([
        (255, 255, 255),
        (251, 250, 245),
        (248, 248, 242),
        (253, 251, 247),
    ])

    border_color = rng.choice([
        (30, 30, 30),
        (65, 65, 65),
        (45, 65, 85),
    ])

    accent_color = rng.choice([
        (40, 70, 105),
        (70, 90, 110),
        (90, 75, 65),
    ])

    image = Image.new(
        "RGB",
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        paper_color,
    )

    draw = ImageDraw.Draw(image)

    font_name = rng.choice(AVAILABLE_FONTS)
    font_size = rng.choice([14, 15, 16, 17])

    body_font = load_font(font_name, font_size)
    small_font = load_font(font_name, 12)
    label_font = load_font(font_name, 14, bold=True)
    header_font = load_font(font_name, 21, bold=True)

    # Different outer page styles.
    border_width = rng.choice([1, 2, 3])

    draw.rectangle(
        (18, 18, 622, 782),
        outline=border_color,
        width=border_width,
    )

    # Header styles.
    header_style = rng.choice([
        "plain",
        "banner",
        "double_line",
    ])

    if header_style == "banner":

        draw.rectangle(
            (35, 30, 605, 115),
            fill=(235, 238, 240),
            outline=border_color,
            width=1,
        )

    title = rng.choice([
        "FICTIONAL TRAINING RECORD",
        "SAMPLE DOCUMENT SHEET",
        "DEMO INFORMATION FORM",
        "TRAINING RECORD COPY",
    ])

    draw.text(
        (45, 40),
        title,
        fill=border_color,
        font=header_font,
    )

    draw.text(
        (45, 78),
        "NOT A REAL PRESCRIPTION",
        fill=(160, 35, 35),
        font=small_font,
    )

    if header_style == "double_line":

        draw.line(
            (40, 108, 600, 108),
            fill=accent_color,
            width=2,
        )

        draw.line(
            (40, 113, 600, 113),
            fill=accent_color,
            width=1,
        )

    else:

        draw.line(
            (40, 125, 600, 125),
            fill=border_color,
            width=2,
        )

    fields = create_fields(source_id, rng)
    layout = source_id % len(LAYOUTS)

    layout_name = LAYOUTS[layout]
    positioned_fields = []

    # ------------------------------------------------
    # LAYOUT 1: SINGLE COLUMN
    # ------------------------------------------------

    if layout_name == "single_column":

        draw.text(
            (50, 140),
            "DOCUMENT INFORMATION",
            fill=accent_color,
            font=label_font,
        )

        for i, field in enumerate(fields):

            y = 180 + i * 82

            record = draw_field(
                draw,
                field,
                55,
                y,
                55,
                y + 23,
                small_font,
                body_font,
                border_color,
                accent_color,
            )

            positioned_fields.append(record)

            draw.line(
                (50, y + 57, 590, y + 57),
                fill=(205, 205, 205),
                width=1,
            )

    # ------------------------------------------------
    # LAYOUT 2: TWO COLUMN GRID
    # ------------------------------------------------

    elif layout_name == "two_column":

        draw.text(
            (50, 140),
            "GENERAL INFORMATION",
            fill=accent_color,
            font=label_font,
        )

        positions = [
            (55, 175),
            (335, 175),
            (55, 340),
            (335, 340),
            (55, 505),
            (335, 505),
        ]

        for field, (x, y) in zip(fields, positions):

            record = draw_field(
                draw,
                field,
                x,
                y,
                x,
                y + 25,
                small_font,
                body_font,
                border_color,
                accent_color,
            )

            positioned_fields.append(record)

            draw.line(
                (x, y + 62, x + 235, y + 62),
                fill=(200, 200, 200),
                width=1,
            )

    # ------------------------------------------------
    # LAYOUT 3: TABLE
    # ------------------------------------------------

    elif layout_name == "table":

        draw.rectangle(
            (45, 145, 595, 185),
            fill=(225, 231, 236),
            outline=border_color,
            width=1,
        )

        draw.text(
            (65, 158),
            "FIELD",
            fill=border_color,
            font=label_font,
        )

        draw.text(
            (310, 158),
            "TRAINING VALUE",
            fill=border_color,
            font=label_font,
        )

        for i, field in enumerate(fields):

            y = 195 + i * 70

            if i % 2 == 0:
                draw.rectangle(
                    (45, y - 5, 595, y + 48),
                    fill=(245, 246, 246),
                )

            record = draw_field(
                draw,
                field,
                65,
                y,
                310,
                y,
                small_font,
                body_font,
                border_color,
                accent_color,
            )

            positioned_fields.append(record)

            draw.line(
                (45, y + 52, 595, y + 52),
                fill=(190, 190, 190),
                width=1,
            )

    # ------------------------------------------------
    # LAYOUT 4: BOXED CARDS
    # ------------------------------------------------

    elif layout_name == "boxed_cards":

        draw.text(
            (50, 140),
            "RECORD DETAILS",
            fill=accent_color,
            font=label_font,
        )

        for i, field in enumerate(fields):

            column = i % 2
            row = i // 2

            x = 45 + column * 280
            y = 175 + row * 180

            draw.rectangle(
                (x, y, x + 260, y + 145),
                outline=border_color,
                width=1,
            )

            record = draw_field(
                draw,
                field,
                x + 13,
                y + 20,
                x + 13,
                y + 52,
                small_font,
                body_font,
                border_color,
                accent_color,
            )

            positioned_fields.append(record)

    # ------------------------------------------------
    # LAYOUT 5: COMPACT REGISTER
    # ------------------------------------------------

    elif layout_name == "compact_register":

        draw.rectangle(
            (40, 145, 600, 200),
            fill=(233, 235, 238),
            outline=border_color,
            width=1,
        )

        draw.text(
            (55, 164),
            "COMPACT RECORD REGISTER",
            fill=border_color,
            font=header_font,
        )

        positions = [
            (50, 235),
            (245, 235),
            (440, 235),
            (50, 455),
            (245, 455),
            (440, 455),
        ]

        for field, (x, y) in zip(fields, positions):

            record = draw_field(
                draw,
                field,
                x,
                y,
                x,
                y + 25,
                small_font,
                small_font,
                border_color,
                accent_color,
            )

            positioned_fields.append(record)

            draw.line(
                (x, y + 65, x + 170, y + 65),
                fill=(180, 180, 180),
                width=1,
            )

    # ------------------------------------------------
    # LAYOUT 6: SECTIONED DOCUMENT
    # ------------------------------------------------

    elif layout_name == "sectioned":

        groups = [
            {
                "title": "IDENTIFICATION DETAILS",
                "y": 150,
                "fields": fields[:3],
            },
            {
                "title": "RECORD DETAILS",
                "y": 405,
                "fields": fields[3:],
            },
        ]

        for group in groups:

            y = group["y"]

            draw.rectangle(
                (40, y, 600, y + 35),
                fill=(230, 234, 237),
                outline=border_color,
                width=1,
            )

            draw.text(
                (55, y + 9),
                group["title"],
                fill=border_color,
                font=label_font,
            )

            group_positions = [
                (55, y + 55),
                (335, y + 55),
                (55, y + 145),
            ]

            for field, (x, field_y) in zip(
                group["fields"],
                group_positions,
            ):

                record = draw_field(
                    draw,
                    field,
                    x,
                    field_y,
                    x,
                    field_y + 23,
                    small_font,
                    body_font,
                    border_color,
                    accent_color,
                )

                positioned_fields.append(record)

    draw.text(
        (45, 755),
        "FOR AI TRAINING ONLY",
        fill=(155, 45, 45),
        font=small_font,
    )

    return (
        image,
        positioned_fields,
        layout_name,
        font_name,
        font_size,
        paper_color,
        body_font,
        small_font,
        header_style,
    )


# ==================================================
# 6. HARMLESS VISUAL MARKS
# ==================================================

def add_benign_marks(
    image,
    fields,
    rng,
    font_name,
):

    draw = ImageDraw.Draw(image)
    marks = []

    small_font = load_font(font_name, 12)

    # Harmless received stamp.
    if rng.random() < 0.40:

        color = rng.choice([
            (35, 85, 135),
            (35, 115, 75),
            (105, 65, 125),
        ])

        stamp_text = rng.choice([
            "RECEIVED",
            "COPY CHECKED",
            "FOR RECORD",
        ])

        draw.rectangle(
            (435, 55, 590, 91),
            outline=color,
            width=2,
        )

        draw.text(
            (444, 66),
            stamp_text,
            fill=color,
            font=small_font,
        )

        marks.append("stamp_" + stamp_text.lower().replace(" ", "_"))

    # Harmless underline.
    if fields and rng.random() < 0.35:

        field = rng.choice(fields)
        x, y = field["x"], field["y"]
        bbox = field["bbox"]

        draw.line(
            (x, bbox[3] + 3, bbox[2], bbox[3] + 3),
            fill=(35, 85, 145),
            width=1,
        )

        marks.append("underline")

    # Harmless check mark.
    if fields and rng.random() < 0.25:

        field = rng.choice(fields)
        bbox = field["bbox"]

        x = min(bbox[2] + 15, 580)
        y = field["y"] + 3

        draw.line(
            (x, y + 5, x + 5, y + 10),
            fill=(35, 95, 65),
            width=2,
        )

        draw.line(
            (x + 5, y + 10, x + 14, y - 3),
            fill=(35, 95, 65),
            width=2,
        )

        marks.append("check_mark")

    # Harmless text containing the keyword ALTERED.
    if rng.random() < 0.30:

        draw.text(
            (45, 700),
            'TRAINING NOTE: "ALTERED" IS A CLASS LABEL',
            fill=(65, 65, 65),
            font=small_font,
        )

        marks.append("benign_altered_keyword")

    return image, marks


# ==================================================
# 7. ALTERATION GENERATION
# ==================================================

def get_replacement_value(field, source_id, rng):

    replacements = {
        "clinic": [
            "South Demo Office",
            "East Training Unit",
            "Central Sample Centre",
        ],
        "record_id": [
            f"DEMO-{source_id + 700:04d}",
            f"DEMO-{source_id + 900:04d}",
        ],
        "subject": [
            f"Sample Person {source_id + 700}",
            f"Sample Person {source_id + 900}",
        ],
        "date": [
            "2027-04-18",
            "2027-09-12",
            "2028-02-21",
        ],
        "reference": [
            f"REF-{source_id + 3000:04d}",
            f"REF-{source_id + 5000:04d}",
        ],
        "purpose": [
            "Revised training copy",
            "Updated sample record",
            "New educational version",
        ],
    }

    new_value = rng.choice(replacements[field["key"]])

    if new_value == field["value"]:
        new_value += " R"

    return new_value


def apply_single_alteration(
    draw,
    field,
    source_id,
    rng,
    paper_color,
    font_name,
    method,
):

    old_bbox = field["bbox"]

    x = field["x"]
    y = field["y"]

    new_value = get_replacement_value(
        field,
        source_id,
        rng,
    )

    correction_font = load_font(font_name, 12)
    ink_color = rng.choice([
        (25, 40, 65),
        (30, 30, 30),
        (45, 55, 65),
    ])

    if method == "cover_replace":

        draw.rectangle(
            (
                old_bbox[0] - 3,
                old_bbox[1] - 2,
                old_bbox[2] + 5,
                old_bbox[3] + 3,
            ),
            fill=paper_color,
        )

        draw.text(
            (x, y),
            new_value,
            fill=ink_color,
            font=correction_font,
        )

    elif method == "strike_rewrite":

        middle_y = (old_bbox[1] + old_bbox[3]) // 2

        draw.line(
            (
                old_bbox[0],
                middle_y,
                old_bbox[2],
                middle_y,
            ),
            fill=(35, 45, 65),
            width=2,
        )

        draw.text(
            (x, y + 16),
            new_value,
            fill=ink_color,
            font=correction_font,
        )

    elif method == "overprint":

        draw.text(
            (x + 2, y + 2),
            new_value,
            fill=ink_color,
            font=correction_font,
        )

    elif method == "append_correction":

        draw.text(
            (x, y + 16),
            "Correction: " + new_value,
            fill=ink_color,
            font=correction_font,
        )

    return new_value


def apply_alteration(
    image,
    fields,
    source_id,
    rng,
    paper_color,
    font_name,
):

    draw = ImageDraw.Draw(image)

    alteration_type = rng.choice(ALTERATION_TYPES)

    if alteration_type == "multi_field":

        selected_fields = rng.sample(fields, 2)

        changed_fields = []

        for i, field in enumerate(selected_fields):

            method = (
                "cover_replace"
                if i == 0
                else "overprint"
            )

            new_value = apply_single_alteration(
                draw,
                field,
                source_id,
                rng,
                paper_color,
                font_name,
                method,
            )

            changed_fields.append(field["key"])

    else:

        field = rng.choice(fields)

        apply_single_alteration(
            draw,
            field,
            source_id,
            rng,
            paper_color,
            font_name,
            alteration_type,
        )

        changed_fields = [field["key"]]

    return alteration_type, changed_fields


# ==================================================
# 8. IDENTICAL IMAGE-QUALITY TRANSFORMATIONS
# ==================================================

def create_quality_profile(rng):

    return {
        "rotation_degrees": round(
            rng.uniform(-2.0, 2.0), 2
        ),

        "brightness_factor": round(
            rng.uniform(0.88, 1.12), 2
        ),

        "contrast_factor": round(
            rng.uniform(0.90, 1.10), 2
        ),

        "blur_radius": rng.choice([
            0.0,
            0.0,
            0.25,
            0.40,
            0.60,
        ]),

        "jpeg_quality": rng.choice([
            None,
            None,
            65,
            75,
            85,
            95,
        ]),
    }


def apply_quality_profile(image, profile, paper_color):

    resampling = getattr(Image, "Resampling", Image)

    image = image.rotate(
        profile["rotation_degrees"],
        resample=resampling.BICUBIC,
        expand=False,
        fillcolor=paper_color,
    )

    image = ImageEnhance.Brightness(image).enhance(
        profile["brightness_factor"]
    )

    image = ImageEnhance.Contrast(image).enhance(
        profile["contrast_factor"]
    )

    if profile["blur_radius"] > 0:

        image = image.filter(
            ImageFilter.GaussianBlur(
                profile["blur_radius"]
            )
        )

    quality = profile["jpeg_quality"]

    if quality is not None:

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=quality,
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed_image:
            image = compressed_image.convert("RGB")

    return image


# ==================================================
# 9. DATASET SPLITTING
# ==================================================

def create_splits():

    ids = list(range(TOTAL_DOCUMENTS))

    split_rng = random.Random(SEED)
    split_rng.shuffle(ids)

    train_end = int(TOTAL_DOCUMENTS * 0.70)
    val_end = int(TOTAL_DOCUMENTS * 0.85)

    return {
        "train": ids[:train_end],
        "val": ids[train_end:val_end],
        "test": ids[val_end:],
    }


# ==================================================
# 10. DATASET GENERATION
# ==================================================

def generate_dataset():

    print("\nStarting Dataset V3 generation...")

    BUILD_ROOT.mkdir(parents=True)

    for split in SPLITS:

        for label in CLASSES:

            (
                BUILD_ROOT / split / label
            ).mkdir(parents=True)

    splits = create_splits()

    manifest_rows = []

    total_images = 0

    for split, source_ids in splits.items():

        print(f"\nGenerating {split} split...")

        for source_id in source_ids:

            # Separate deterministic random streams.
            doc_rng = random.Random(
                SEED + source_id * 9973
            )

            marks_rng = random.Random(
                SEED + source_id * 20011
            )

            alteration_rng = random.Random(
                SEED + source_id * 30013
            )

            quality_rng = random.Random(
                SEED + source_id * 40009
            )

            # Generate original document.
            (
                base_image,
                fields,
                layout_name,
                font_name,
                font_size,
                paper_color,
                body_font,
                small_font,
                header_style,
            ) = make_document(
                source_id,
                doc_rng,
            )

            # Apply harmless marks to the shared original.
            # Create clean copies first.
            unaltered_image = base_image.copy()
            altered_image = base_image.copy()

            # Apply alteration to one copy only.
            alteration_type, changed_fields = apply_alteration(
                altered_image,
                fields,
                source_id,
                alteration_rng,
                paper_color,
                font_name,
            )

            # Apply identical benign marks AFTER alteration.
            marks_seed = SEED + source_id * 20011

            unaltered_image, benign_marks = add_benign_marks(
                unaltered_image,
                fields,
                random.Random(marks_seed),
                font_name,
            )

            altered_image, _ = add_benign_marks(
                altered_image,
                fields,
                random.Random(marks_seed),
                font_name,
            )
                        # Apply identical image-quality transformations.
            quality_profile = create_quality_profile(quality_rng)

            unaltered_image = apply_quality_profile(
                unaltered_image, quality_profile, paper_color
            )

            altered_image = apply_quality_profile(
                altered_image, quality_profile, paper_color
            )
            
            filename = f"{source_id:04d}.png"

            image_records = [
                (
                    "unaltered",
                    unaltered_image,
                    "none",
                    "",
                ),
                (
                    "synthetically_altered",
                    altered_image,
                    alteration_type,
                    ";".join(changed_fields),
                ),
            ]

            for label, image, applied_type, changed in image_records:

                relative_path = (
                    Path(split) / label / filename
                )

                output_path = BUILD_ROOT / relative_path

                image.save(
                    output_path,
                    format="PNG",
                    optimize=True,
                )

                manifest_rows.append({
                    "filename": filename,
                    "relative_path": relative_path.as_posix(),
                    "source_id": source_id,
                    "split": split,
                    "label": label,
                    "layout": layout_name,
                    "header_style": header_style,
                    "font_family": font_name,
                    "font_size": font_size,
                    "alteration_type": applied_type,
                    "changed_fields": changed,
                    "benign_marks": ";".join(benign_marks),
                    "rotation_degrees": quality_profile[
                        "rotation_degrees"
                    ],
                    "brightness_factor": quality_profile[
                        "brightness_factor"
                    ],
                    "contrast_factor": quality_profile[
                        "contrast_factor"
                    ],
                    "blur_radius": quality_profile[
                        "blur_radius"
                    ],
                    "jpeg_quality": quality_profile[
                        "jpeg_quality"
                    ],
                })

                total_images += 1

    # ------------------------------------------------
    # Save metadata manifest.
    # ------------------------------------------------

    manifest_path = BUILD_ROOT / "manifest.csv"

    manifest_columns = [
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
    ]

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=manifest_columns,
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    # ------------------------------------------------
    # Save dataset documentation.
    # ------------------------------------------------

    info_path = BUILD_ROOT / "DATASET_INFO.txt"

    with open(
        info_path,
        "w",
        encoding="utf-8",
    ) as info_file:

        info_file.write(
            "PRESCRIPTION ANALYZER - DATASET V3\n"
            "==================================\n\n"
            "All documents are fictional training samples.\n"
            "No real prescriptions or patient information are used.\n\n"
            "Original documents: 600\n"
            "Total generated images: 1200\n\n"
            "Training: 420 paired documents / 840 images\n"
            "Validation: 90 paired documents / 180 images\n"
            "Testing: 90 paired documents / 180 images\n\n"
            "Each altered and unaltered pair belongs to the same split.\n"
            "Both versions receive identical benign marks and\n"
            "image-quality transformation settings.\n\n"
            "See manifest.csv for per-image metadata.\n"
        )

    # Promote completed temporary dataset.
    BUILD_ROOT.rename(DATASET_ROOT)

    print("\n======================================")
    print("DATASET V3 GENERATED SUCCESSFULLY")
    print("======================================")

    print("Original documents:", TOTAL_DOCUMENTS)
    print("Total images:", total_images)

    for split in SPLITS:

        for label in CLASSES:

            folder = DATASET_ROOT / split / label

            count = len(list(folder.glob("*.png")))

            print(f"{split}/{label}: {count}")

    print("\nAdditional files:")
    print("manifest.csv")
    print("DATASET_INFO.txt")

    print("\nV1 and V2 were not modified.")
    print("======================================")


if __name__ == "__main__":
    generate_dataset()

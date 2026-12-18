
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
import shutil

random.seed(42)

ROOT = Path("dataset")
W, H = 640, 800
COUNT = 120

# Create a clean dataset each time.
if ROOT.exists():
    shutil.rmtree(ROOT)

for split in ["train", "val", "test"]:
    for label in ["unaltered", "synthetically_altered"]:
        (ROOT / split / label).mkdir(parents=True, exist_ok=True)

def make_document(seed):
    rng = random.Random(seed)
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)

    font = ImageFont.load_default()
    draw.rectangle((20, 20, 620, 780), outline="black", width=2)
    draw.text((45, 40), "FICTIONAL TRAINING DOCUMENT", fill="black", font=font)
    draw.text((45, 65), "NOT A REAL PRESCRIPTION", fill="red", font=font)
    draw.line((40, 95, 600, 95), fill="black", width=2)

    fields = [
        "Training clinic: Example Demo Centre",
        f"Sample ID: DEMO-{seed:04d}",
        f"Fictional patient: Sample Person {seed}",
        f"Training date: 2026-{rng.randint(1,12):02d}-01",
        "Purpose: Computer vision class exercise",
        "No real medical instructions or medicines",
    ]

    y = 125
    for field in fields:
        draw.text((45, y), field, fill="black", font=font)
        y += rng.randint(35, 48)

    draw.line((40, 430, 600, 430), fill="gray", width=1)
    draw.text((45, 450), "Synthetic layout and text test area", fill="black", font=font)

    for _ in range(5):
        y = rng.randint(490, 710)
        draw.line(
            (45, y, rng.randint(250, 580), y),
            fill="gray",
            width=1,
        )

    draw.text((45, 745), "FOR AI TRAINING ONLY", fill="red", font=font)
    return image

# Split source templates BEFORE creating altered variants.
indices = list(range(COUNT))
random.shuffle(indices)

train_end = int(COUNT * 0.70)
val_end = int(COUNT * 0.85)

splits = {
    "train": indices[:train_end],
    "val": indices[train_end:val_end],
    "test": indices[val_end:],
}

for split, ids in splits.items():
    for idx in ids:
        image = make_document(idx)
        image.save(ROOT / split / "unaltered" / f"{idx:04d}.png")

        # Obvious artificial alteration for pipeline testing only.
        altered = image.copy()
        draw = ImageDraw.Draw(altered)
        draw.rectangle((300, 280, 555, 345), fill="#d02020")
        draw.text((310, 300), "TEST MARK", fill="white")

        altered.save(
            ROOT / split / "synthetically_altered" / f"{idx:04d}.png"
        )

print("Dataset generated successfully.")
for split in splits:
    for label in ["unaltered", "synthetically_altered"]:
        count = len(list((ROOT / split / label).glob("*.png")))
        print(f"{split}/{label}: {count} images")

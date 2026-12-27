"""Local, synthetic V3 patch experiment. Requires only NumPy and Pillow.

Run from the prescription-analyzer folder. Reads train and val only.
Writes no files or checkpoints. No OCR or API calls.
Use --compare-v1 to also read your V1 checkpoint via analyze_prescription.
This experiment is designed
for the 640 x 800 V3 template family. It cannot verify authenticity.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("dataset_v3")
POS = "synthetically_altered"
NEG = "unaltered"


def features(path):
    """Score regions on ONE page. No paired original or metadata as input."""
    with Image.open(path) as im:
        if im.size != (640, 800):
            raise ValueError(f"{path} has size {im.size}, expected V3 640x800")
        # V3 fields are in the page body. Exclude the header and footer.
        gray = np.asarray(im.crop((32, 176, 608, 672)).convert("L"))
    values = []
    for cutoff in (110, 170):
        ink = gray < cutoff
        # Number of dark pixels per row in 96px-wide strips, stride 32px.
        blocks = ink.reshape(len(ink), -1, 32).sum(axis=2, dtype=np.int32)
        rows = blocks[:, :-2] + blocks[:, 1:-1] + blocks[:, 2:]
        # Overlapping 32x96 windows, stride 8px vertically.
        patches = np.lib.stride_tricks.sliding_window_view(rows, 32, axis=0)[::8]
        # Compare nearby lines, dark strokes and strike-throughs.
        for metric in (
            patches.sum(axis=-1),
            (patches >= 8).sum(axis=-1),
            (patches >= 20).sum(axis=-1),
            (patches ** 2).sum(axis=-1),
            np.minimum(patches[..., :16], patches[..., 16:]).sum(axis=-1),
            np.minimum(patches[..., :-3], patches[..., 3:]).sum(axis=-1),
            np.minimum(patches[..., :-8], patches[..., 8:]).sum(axis=-1),
        ):
            top = np.partition(metric.ravel(), -16)[-16:]
            values.extend((top.max(), top.mean()))
    return np.asarray(values, dtype=float)


def paired_names(split):
    folder = ROOT / split
    files = [{p.name for p in (folder / label).glob("*.png")} for label in (NEG, POS)]
    if not files[0] or files[0] != files[1]:
        raise ValueError(f"Expected matching original and edited PNG files in {folder}")
    return sorted(files[0])


def extract(split, names):
    print(f"Reading {len(names)} {split} pairs ...", flush=True)
    return np.array([[features(ROOT / split / label / name) for label in (NEG, POS)]
                     for name in names])


def fit(train):
    # Quadratic kernel ridge regression. The two target scores are -1 and +1.
    x = train.reshape(-1, train.shape[-1])
    y = np.tile([-1., 1.], len(train))
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = (x - center) / scale
    # This kernel can combine two cues, such as density and row spacing.
    def kernel(samples):
        return (1 + (samples @ z.T) / z.shape[1]) ** 2

    weights = np.linalg.solve(kernel(z) + 0.1 * np.eye(len(x)), y)

    def predict(pages):
        return kernel((pages - center) / scale) @ weights

    return predict


def compare_v1(names):
    # Optional local control. Use the same preprocessing and weights as FastAPI.
    import torch
    from analyze_prescription import DEVICE, class_names, image_transform, model, MODEL_VERSION

    if sorted(class_names) != sorted([NEG, POS]):
        raise ValueError(f"Unexpected V1 classes: {class_names}")
    pos = class_names.index(POS)
    neg = class_names.index(NEG)
    model.eval()

    def gap(image):
        x = image_transform(image).unsqueeze(0).to(DEVICE)
        logits = model(x)[0]
        return (logits[pos] - logits[neg]).item()

    def marked(image, color):
        # Add the V1 marker to an in-memory copy only.
        copy = image.copy()
        pen = ImageDraw.Draw(copy)
        pen.rectangle((300, 280, 555, 345), fill=color)
        pen.text((310, 300), "TEST MARK", fill="white")
        return copy

    rows = []
    print(f"Checking {MODEL_VERSION} on the same validation images ...", flush=True)
    with torch.inference_mode():
        for name in names:
            with Image.open(ROOT / "val" / NEG / name) as im:
                original = im.convert("RGB")
            with Image.open(ROOT / "val" / POS / name) as im:
                edit = im.convert("RGB")
            rows.append([gap(original), gap(edit),
                         gap(marked(original, "#d02020")),
                         gap(marked(original, "#555555"))])
    scores = np.asarray(rows)
    if not np.isfinite(scores).all():
        raise ValueError("V1 produced a non-finite logit.")
    report(scores[:, :2], names, MODEL_VERSION, pos < neg)
    calls = scores >= 0 if pos < neg else scores > 0
    print("V1 altered calls on copies of the same unaltered validation pages")
    for i, desc in [(0, "As-is"), (2, "With red V1 marker"), (3, "With gray marker")]:
        print(f"  {desc}: {calls[:, i].sum()}/{len(names)}")


def report(scores, names, title="Patch model", positive_on_tie=False):
    neg, pos = scores.T
    calls = scores >= 0 if positive_on_tie else scores > 0
    tp, fp = int(calls[:, 1].sum()), int(calls[:, 0].sum())
    tn, fn = len(neg) - fp, len(pos) - tp
    comparisons = pos[:, None] - neg[None, :]
    auc = (comparisons > 0).mean() + 0.5 * (comparisons == 0).mean()
    print(f"\n{title} | V3 validation | one page per prediction")
    print(f"TP {tp}   FN {fn}   FP {fp}   TN {tn}")
    print(f"Accuracy {(tp+tn)/scores.size:.1%}   Recall {tp/len(pos):.1%}   "
          f"False positive rate {fp/len(neg):.1%}   AUC {auc:.3f}")
    print(f"Edited page scored higher in {(pos > neg).sum()}/{len(pos)} pairs; "
          f"ties {(pos == neg).sum()}.")
    manifest = ROOT / "manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            types = {r["filename"]: r["alteration_type"] for r in csv.DictReader(f)
                     if r["split"] == "val" and r["label"] == POS}
        if set(names) <= types.keys():
            print("Edits detected by type")
            for kind in sorted(set(types.values())):
                mask = np.array([types[name] == kind for name in names])
                print(f"  {kind}: {calls[mask, 1].sum()}/{mask.sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-v1", action="store_true", help="Also check the local V1 model and marker sensitivity")
    args = parser.parse_args()
    train, val = paired_names("train"), paired_names("val")
    if set(train) & set(val):
        raise ValueError("Source IDs overlap between train and val. Check the split.")
    score = fit(extract("train", train))
    report(score(extract("val", val)), val)
    if args.compare_v1:
        compare_v1(val)


if __name__ == "__main__":
    main()

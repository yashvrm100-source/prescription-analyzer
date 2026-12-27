"""Check whether V3 detection depends on mismatched font size or ink.

Run beside patch_pilot.py, field_pilot.py, and make_dataset_v3.py.
Uses train and validation only. No model, dataset or project writes.
"""
import csv
import importlib.util
import inspect
import random
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import field_pilot as field
import patch_pilot as pilot

PROJECT = Path(__file__).resolve().parent
CONDITIONS = ("Original unedited pages", "Standard V3 replacements",
              "Font size matched", "Ink matched", "Both matched")


def generator(temp):
    # The generator checks for existing datasets relative to its own location.
    # Load a temporary copy and call only its page-rendering helpers.
    source = PROJECT / "make_dataset_v3.py"
    copy = temp / source.name
    shutil.copyfile(source, copy)
    spec = importlib.util.spec_from_file_location("v3_render", copy)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def render(g, row):
    sid = int(row["source_id"])

    def rng(factor):
        return random.Random(g.SEED + sid * factor)

    # Capture the actual font and color used to draw each field.
    originals = {}
    draw_field = g.draw_field
    signature = inspect.signature(draw_field)

    def record(*args, **kwargs):
        info = signature.bind(*args, **kwargs).arguments
        originals[info["field"]["key"]] = info["value_font"], info["text_color"]
        return draw_field(*args, **kwargs)

    with patch.object(g, "draw_field", record):
        base, fields, layout, family, size, paper, *_ = g.make_document(sid, rng(9973))
    r = rng(30013)
    if r.choice(g.ALTERATION_TYPES) != "cover_replace":
        raise ValueError("Generator and V3 manifest have different edit types.")
    target = r.choice(fields)
    if target["key"] != row["changed_fields"]:
        raise ValueError("Generator and V3 manifest have different target fields.")
    value = g.get_replacement_value(target, sid, r)
    font = g.load_font(family, 12)
    ink = r.choice([(25, 40, 65), (30, 30, 30), (45, 55, 65)])
    old_font, old_ink = originals[target["key"]]
    quality = g.create_quality_profile(rng(40009))
    x0, y0, x1, y1 = target["bbox"]
    for style in (None, (font, ink), (old_font, ink), (font, old_ink), (old_font, old_ink)):
        page = base.copy()
        if style is not None:
            pen = ImageDraw.Draw(page)
            pen.rectangle((x0-3, y0-2, x1+5, y1+3), fill=paper)
            pen.text((target["x"], target["y"]), value, font=style[0], fill=style[1])
        page, _ = g.add_benign_marks(page, fields, rng(20011), family)
        yield g.apply_quality_profile(page, quality, paper)


def validation_features(g, rows, temp):
    data = []
    path = temp / "copy.png"
    for row in rows:
        block = []
        for idx, image in enumerate(render(g, row)):
            if idx < 2:
                label = (pilot.NEG, pilot.POS)[idx]
                ref = pilot.ROOT / "val" / label / row["filename"]
                with Image.open(ref) as original:
                    if not np.array_equal(np.asarray(original.convert("RGB")), np.asarray(image)):
                        raise ValueError(f"Control mismatch for {ref}. Check your original V3 generator, fonts and Pillow version. No comparison made.")
            image.save(path)
            block.append(np.r_[pilot.features(path), field.field_features(path)])
        data.append(block)
    return np.asarray(data)


def main():
    pilot.ROOT = PROJECT / "dataset_v3"
    train, val = pilot.paired_names("train"), pilot.paired_names("val")
    if len(train) != 420 or len(val) != 90 or set(train) & set(val):
        raise ValueError("Expected separate V3 training and validation pairs.")
    with (pilot.ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and
                r["label"] == pilot.POS and r["alteration_type"] == "cover_replace"]
    names = {r["filename"] for r in rows}
    if len(rows) != 21 or len(names) != len(rows) or not names.issubset(val):
        raise ValueError("Expected 21 unique V3 validation cover replacements.")
    print("Recreating validation controls before training ...", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        data = validation_features(generator(temp), rows, temp)
    print("All 21 original and 21 edited controls match exactly.", flush=True)
    x = field.extract("train", train)
    no_rgb = np.r_[np.ones(28, dtype=bool), np.tile(np.arange(14) < 11, 3)]
    for title, mask in [("Field model without extra RGB features", no_rgb),
                        ("Field model with extra RGB features", slice(None))]:
        score = pilot.fit(x[:, :, mask])(data[:, :, mask])
        if not np.isfinite(score).all():
            raise ValueError("Non-finite predictions")
        calls = score > 0
        print("\n" + title + " | V3 validation | flagged as altered")
        for condition, count in zip(CONDITIONS, calls.sum(axis=0)):
            print(f"  {condition}: {count}/{len(rows)}")
        lost = (calls[:,1] & ~calls[:,4]).sum()
        gained = (~calls[:,1] & calls[:,4]).sum()
        print(f"  Standard to both matched: {lost} detections lost, {gained} gained")
    print("\nFirst row = false alarms. Other rows = edits caught, not accuracy.")
    print("Same 21 source pages in every row. Synthetic experiment only.")


if __name__ == "__main__":
    main()

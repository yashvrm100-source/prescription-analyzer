"""Compare an aligned synthetic V3 page to an independently trusted original.
Run without arguments for the synthetic benchmark. No changes to the API.
"""
import argparse
import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def read(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def compare(reference, candidate):
    """Caller must establish the correct original. Coordinates are image pixels."""
    if reference is None or reference.size != (640, 800) or candidate.size != reference.size:
        return {"status": "inconclusive", "reason": "Need aligned 640x800 V3 images and a trusted original."}
    a, b = [np.asarray(im.convert("L"), dtype=np.int16) for im in (reference, candidate)]
    changed = np.abs(a-b) >= 48
    # Reject widespread differences such as shifted scans or mismatched templates.
    edges = changed.copy()
    edges[160:680, 32:608] = False
    if edges.sum() > 80 or changed.sum() > 10000 or a.std() < 5:
        return {"status": "inconclusive", "reason": "Check page identity, quality and alignment."}
    # Overlapping 16x32 windows, every four pixels.
    grid = changed.reshape(200,4,160,4).sum(axis=(1,3))
    sums = np.lib.stride_tricks.sliding_window_view(grid,(4,8)).sum(axis=(-2,-1))
    y, x = (int(n)*4 for n in np.unravel_index(sums.argmax(), sums.shape))
    peak = int(sums.max())
    if peak >= 20:
        return {"status": "review_required", "peak_changed_pixels": peak,
                "strongest_region_xyxy": [x,y,x+32,y+16]}
    if peak >= 5 or changed.sum() >= 50:
        return {"status": "inconclusive", "reason": "Small or scattered differences."}
    return {"status": "no_change_detected"}


def jpeg(im):
    stream = io.BytesIO()
    im.save(stream, "JPEG", quality=80)
    stream.seek(0)
    return read(stream)


def benchmark():
    import csv
    import tempfile
    from collections import Counter
    import check_replacements as check
    import field_pilot as field
    import patch_pilot as p
    p.ROOT = Path(__file__).resolve().parent / "dataset_v3"
    with (p.ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"]=="val" and
                r["label"]==p.POS and r["alteration_type"]=="cover_replace"]
    val = set(p.paired_names("val"))
    if len(rows)!=21 or len({r["filename"] for r in rows})!=21:
        raise ValueError("Expected 21 V3 validation replacements")
    counts = {}
    def record(title, original, page):
        counts.setdefault(title, Counter())[compare(original, page)["status"]] += 1
    with tempfile.TemporaryDirectory() as folder:
        g = check.generator(Path(folder))
        for r in rows:
            name = r["filename"]
            if name not in val:
                raise ValueError("Manifest mismatch")
            original = read(p.ROOT / "val" / p.NEG / name)
            standard = read(p.ROOT / "val" / p.POS / name)
            clean, edited, _, _, matched = check.render(g,r)
            if not np.array_equal(original,clean) or not np.array_equal(standard,edited):
                raise ValueError("Control mismatch. Check fonts, generator and Pillow version.")
            record("Clean copy", original, clean)
            record("Clean JPEG", original, jpeg(clean))
            record("Matched edit", original, matched)
            record("Matched edit JPEG", original, jpeg(matched))
            shifted = Image.new("RGB", original.size, "white")
            shifted.paste(original,(2,0))
            record("Shifted clean copy", original, shifted)
    print("V3 validation | 21 paired sources | trusted original supplied")
    for title, result in counts.items():
        print(title, dict(result))
    print("A difference requires review. This cannot establish authenticity.")


def field_test():
    import field_pilot as field
    import patch_pilot as p
    p.ROOT = Path(__file__).resolve().parent / "dataset_v3"
    train, val, test = [p.paired_names(s) for s in ("train","val","test")]
    if (len(train),len(val),len(test))!=(420,90,90) or len(set(train+val+test))!=600:
        raise ValueError("Check V3 splits")
    predict = p.fit(field.extract("train",train))
    scores = predict(field.extract("test",test))
    if not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    fp,tp = (scores>0).sum(axis=0)
    print("Single-image RGB field model | standard V3 test")
    print(f"TP {tp} FN {90-tp} FP {fp} TN {90-fp}")
    print(f"Accuracy {(tp+90-fp)/180:.2%}  Recall {tp/90:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, metavar=("TRUSTED_ORIGINAL","CANDIDATE"))
    parser.add_argument("--field-test", action="store_true", help="Also evaluate the single-image model")
    args = parser.parse_args()
    if args.pair:
        print(compare(*map(read,args.pair)))
    else:
        benchmark()
    if args.field_test:
        field_test()

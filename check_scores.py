"""Diagnostic only. Compare matched replacements to clean V3 validation pages.
Put beside check_replacements.py, patch_pilot.py and field_pilot.py.
No changes to the decision cutoff, data, API or stored models.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import numpy as np
import check_replacements as check

p = check.pilot


def summarize(clean, edited, original):
    # AUC compares every edited page against every clean page.
    delta = edited[:, None] - clean[None, :]
    auc = (delta > 0).mean() + 0.5 * (delta == 0).mean()
    print(f"ROC AUC against {len(clean)} clean pages: {auc:.3f}")
    print(f"Edits ranked above their own original: {(edited > original).sum()}/{len(edited)} "
          f"(ties {(edited == original).sum()})")
    print(f"At current cutoff: {(edited > 0).sum()}/{len(edited)} edits flagged, "
          f"{(clean > 0).sum()}/{len(clean)} false alarms")
    # Descriptive bounds only. No cutoff is selected or used for future pages.
    ordered = np.sort(clean)[::-1]
    for budget in [0, 4, 9]:
        caught = (edited > ordered[budget]).sum()
        print(f"At most {budget} false alarms: at best {caught}/{len(edited)} edits detected")
    needed = int(np.ceil(0.90 * len(edited)))
    alarms = (clean >= np.sort(edited)[-needed]).sum()
    print(f"To catch at least {needed}/{len(edited)}: at least {alarms}/{len(clean)} false alarms")


def evaluate(train, val, rows, variants):
    model = p.fit(train)
    scores = model(variants)
    # Use the same forward pass for all 90 originals, including the 21 controls.
    original = scores[:, 0]
    group = {row["filename"] for row in rows}
    rest = [p.ROOT / "val" / p.NEG / name for name in val if name not in group]
    clean = np.r_[original, model(np.asarray([np.r_[p.features(path), check.field.field_features(path)]
                                             for path in rest]))]
    if not (np.isfinite(clean).all() and np.isfinite(scores).all()):
        raise ValueError("Invalid model scores")
    for idx in [1, 4]:
        print("\n" + check.CONDITIONS[idx])
        summarize(clean, scores[:, idx], original)
    print("\nValidation diagnostics only. No settings changed.")


def main():
    p.ROOT = check.PROJECT / "dataset_v3"
    train, val = p.paired_names("train"), p.paired_names("val")
    if len(train) != 420 or len(val) != 90 or set(train) & set(val):
        raise ValueError("Expected separate V3 training and validation pairs.")
    with (p.ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and
                r["label"] == p.POS and r["alteration_type"] == "cover_replace"]
    group = {row["filename"] for row in rows}
    if len(rows) != 21 or len(group) != 21 or not group.issubset(val):
        raise ValueError("Expected 21 distinct V3 validation cover replacements.")
    print("Checking controls for all 21 pairs ...", flush=True)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        data = check.validation_features(check.generator(tmp), rows, tmp)
    print("Controls verified. Running the RGB field model.", flush=True)
    evaluate(check.field.extract("train", train), val, rows, data)


if __name__ == "__main__":
    main()

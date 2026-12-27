"""Run the unchanged patch pilot on the synthetic V3 test split.

From the project directory, run python evaluate_patch_test.py.
Uses the existing patch_pilot.py, NumPy and Pillow. Does not change files.
"""
import csv
from pathlib import Path
import numpy as np
import patch_pilot as p


def main():
    p.ROOT = Path(p.__file__).resolve().parent / "dataset_v3"
    if not p.ROOT.is_dir():
        p.ROOT = Path("dataset_v3")
    train, val, test = [p.paired_names(s) for s in ("train", "val", "test")]
    if (len(train), len(val), len(test)) != (420, 90, 90):
        raise ValueError("Expected 420 train, 90 validation and 90 test pairs.")
    if len(set(train + val + test)) != 600:
        raise ValueError("V3 source filenames overlap between splits.")
    # Freeze the pilot design and cutoff. No validation or test data in fitting.
    predict = p.fit(p.extract("train", train))
    scores = predict(p.extract("test", test))
    if not np.isfinite(scores).all():
        raise ValueError("Model returned a non-finite score.")
    clean, edited = scores.T
    detected = edited > 0
    tp, fp = int(detected.sum()), int((clean > 0).sum())
    fn, tn = len(edited) - tp, len(clean) - fp
    diff = edited[:, None] - clean[None, :]
    auc = (diff > 0).mean() + 0.5 * (diff == 0).mean()
    print("\nPATCH MODEL | V3 TEST | 180 single-page predictions (90 pairs)")
    print(f"TP {tp}   FN {fn}   FP {fp}   TN {tn}")
    print(f"Accuracy {(tp+tn)/scores.size:.2%}   Recall {tp/len(edited):.2%}")
    precision = f"{tp/(tp+fp):.2%}" if tp + fp else "undefined"
    print(f"Precision {precision}   F1 {2*tp/(2*tp+fp+fn):.2%}")
    print(f"False positive rate {fp/len(clean):.2%}   ROC AUC {auc:.3f}")
    print(f"Edits scored higher in {(edited>clean).sum()}/{len(test)} pairs.")
    # Metadata used for reporting only, after the model has scored all pages.
    manifest = p.ROOT / "manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            types = {r["filename"]: r["alteration_type"] for r in csv.DictReader(f)
                     if r["split"] == "test" and r["label"] == p.POS}
        if set(test) == set(types):
            print("Test edits detected by type")
            for method in sorted(set(types.values())):
                mask = np.array([types[name] == method for name in test])
                print(f"  {method}: {detected[mask].sum()}/{mask.sum()}")
        else:
            print("Test manifest mismatch. Skipping the breakdown.")
    print("Synthetic evaluation only. This cannot establish authenticity.")


if __name__ == "__main__":
    main()

"""Visual consistency experiment for the six fixed synthetic V3 layouts.
Place next to patch_pilot.py. Run from the project directory.
Reads training and validation images. Writes no files, makes no API calls.
"""
import numpy as np
from PIL import Image
import patch_pilot as p

# The six possible geometries in make_dataset_v3.py, in 640 x 800 coordinates.
# Select a geometry from visible pixels. Never use a filename or manifest as input.
GEOMETRIES = np.array([
    [(55, 203 + 82*i) for i in range(6)],
    [(55 + 280*(i%2), 200 + 165*(i//2)) for i in range(6)],
    [(310, 195 + 70*i) for i in range(6)],
    [(58 + 280*(i%2), 227 + 180*(i//2)) for i in range(6)],
    [(50 + 195*(i%3), 260 + 220*(i//3)) for i in range(6)],
    [(55,228), (335,228), (55,318), (55,483), (335,483), (55,573)]
], dtype=float)


def locate_fields(image):
    # A horizontal border near the top gives the rotation of the page.
    edge = np.asarray(image.crop((60, 0, 580, 36)).convert("L")) < 170
    found = edge.any(axis=0)
    if found.sum() < 400:
        raise ValueError("Cannot find the V3 frame")
    x = np.arange(60, 580)[found]
    y = np.argmax(edge, axis=0)[found]
    slope = np.dot(x-x.mean(), y-y.mean()) / np.sum((x-x.mean())**2)
    angle = np.degrees(np.arctan(slope))
    if abs(angle) > 3:
        raise ValueError("Unexpected V3 page angle")
    page = np.asarray(image.rotate(angle, resample=Image.Resampling.BILINEAR))
    gx, gy = GEOMETRIES.astype(int).transpose(2, 0, 1)
    # Look for consistent text at all six expected value positions.
    sample = page[gy[..., None, None] + np.arange(2,18)[:,None],
                  gx[..., None, None] + np.arange(56), 1]
    counts = (sample < 180).sum(axis=(-2,-1))
    layout = np.log1p(counts).sum(axis=1).argmax()
    return page[gy[layout,:,None,None] + np.arange(34)[:,None],
                gx[layout,:,None,None] + np.arange(72)].astype(float), layout


def field_features(path):
    with Image.open(path) as im:
        if im.size != (640, 800):
            raise ValueError("Expected a 640 x 800 synthetic V3 page")
        fields, layout = locate_fields(im.convert("RGB"))
    gray = fields @ np.array([0.299, 0.587, 0.114])
    # Profile of the first line, plus a space where extra writing may occur.
    density = np.clip((220-gray) / 160, 0, 1)
    rows = density.sum(axis=2)
    line = rows[:, :18]
    mass = np.maximum(line.sum(axis=1), 1e-6)
    cum = np.cumsum(line, axis=1) / mass[:,None]
    start, mid, end = [(cum >= q).argmax(axis=1) for q in (.05, .50, .95)]
    stats = [start, mid, end, end-start, line.max(axis=1), mass,
             rows[:,18:].sum(axis=1), line @ np.arange(18)/mass,
             (line**2).sum(axis=1)/mass, (gray[:,:18] < 120).sum(axis=(1,2)),
             (gray[:,:18] < 175).sum(axis=(1,2))]
    # Compare the six values within one page, without any original document.
    color = fields[:, :16]
    w = density[:, :16]**3
    rgb = (color*w[...,None]).sum(axis=(1,2)) / np.maximum(w.sum(axis=(1,2))[:,None],1e-6)
    stats.extend([rgb[:,1], rgb[:,2]-rgb[:,0], rgb[:,1]-rgb[:,0]])
    matrix = np.array(stats)
    median = np.median(matrix, axis=1)
    return np.concatenate([median-matrix.min(axis=1), matrix.max(axis=1)-median,
                           np.std(matrix, axis=1)])


def extract(split, names):
    """Input order matches patch_pilot. A page never sees its paired image."""
    pairs = []
    for idx, name in enumerate(names, start=1):
        pair = []
        for label in (p.NEG, p.POS):
            path = p.ROOT / split / label / name
            pair.append(np.concatenate((p.features(path), field_features(path))))
        pairs.append(pair)
        if idx % 100 == 0 or idx == len(names):
            print(f"{split}: {idx}/{len(names)} pairs", flush=True)
    return np.asarray(pairs)


def compare(train, val, names):
    # First 28 measurements are from patch_pilot. Each block of 14
    # consistency measures ends in three ink brightness/color measurements.
    if train.shape[2] != 28 + 3*14:
        raise ValueError("Expected original patch_pilot.py with 28 patch features.")
    shape_only = np.r_[np.ones(28, dtype=bool), np.tile(np.arange(14)<11, 3)]
    for title, mask in [
        ("Baseline patches", slice(0,28)),
        ("Patches + field consistency (no extra RGB measures)", shape_only),
        ("Patches + field consistency (including ink color)", slice(None))
    ]:
        predict = p.fit(train[:,:,mask])
        scores = predict(val[:,:,mask])
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite prediction")
        p.report(scores, names, title)


def main():
    train, val = p.paired_names("train"), p.paired_names("val")
    if (len(train), len(val)) != (420, 90) or set(train) & set(val):
        raise ValueError("Expected 420 train pairs and 90 separate validation pairs.")
    print("V3 experiment | six synthetic layouts | validation only", flush=True)
    compare(extract("train", train), extract("val", val), val)
    print("Synthetic template experiment only. Cannot verify authenticity.")


if __name__ == "__main__":
    main()

from PIL import Image
from pathlib import Path
import numpy as np

a_dir = Path("dataset_v3/train/synthetically_altered")
u_dir = Path("dataset_v3/train/unaltered")

for name in sorted(p.name for p in a_dir.glob("*.png"))[:16]:
    a = np.asarray(Image.open(a_dir / name).convert("RGB"), dtype=np.int16)
    u = np.asarray(Image.open(u_dir / name).convert("RGB"), dtype=np.int16)

    diff = np.abs(a - u)

    changed = np.any(diff > 0, axis=2)
    changed_percent = changed.mean() * 100

    print(
        f"{name} | "
        f"Changed pixels: {changed_percent:.4f}% | "
        f"Maximum difference: {diff.max()}"
    )
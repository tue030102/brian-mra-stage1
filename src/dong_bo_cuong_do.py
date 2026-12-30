import re, shutil
from pathlib import Path
import numpy as np
from PIL import Image

SRC = Path(r"E:\brian_mra\02_anatomy_dataset\Exports\femh_cow9")
DST = Path(r"E:\brian_mra\02_anatomy_dataset\Exports\femh_cow9_win")

(DST / "images").mkdir(parents=True, exist_ok=True)
shutil.copytree(SRC / "labels", DST / "labels", dirs_exist_ok=True)
shutil.copy(SRC / "classes.txt", DST / "classes.txt")

cases = {}
for p in sorted((SRC / "images").glob("*.png")):
    m = re.search(r"P\d+", p.name)
    cases.setdefault(m.group(0) if m else "?", []).append(p)

for cid, ps in sorted(cases.items()):
    # percentile trên TOÀN BỘ ca, giống window() chạy trên cả volume
    v = np.concatenate([np.asarray(Image.open(p).convert("L")).ravel() for p in ps])
    nz = v[v > 0]
    lo, hi = np.percentile(nz, [1.0, 99.5])
    print(f"{cid}  {len(ps):3d} lat   cat [{lo:.0f}, {hi:.0f}]")
    for p in ps:
        a = np.asarray(Image.open(p).convert("L")).astype(np.float32)
        out = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        Image.fromarray(out.astype(np.uint8)).save(DST / "images" / p.name)

print(f"\n-> {DST}")
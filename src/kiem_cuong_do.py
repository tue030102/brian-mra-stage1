import glob
import numpy as np
from PIL import Image

for ten, pat in [
    ("topbrain", r"E:\brian_mra\02_anatomy_dataset\Exports\topbrain_cow9_v2\images\*.png"),
    ("femh cu",  r"E:\brian_mra\02_anatomy_dataset\Exports\femh_cow9\images\*.png"),
    ("femh moi", r"E:\brian_mra\02_anatomy_dataset\Exports\femh_cow9_win\images\*.png"),
]:
    fs = sorted(glob.glob(pat))
    fs = fs[:: max(1, len(fs) // 40)][:40]
    v = np.concatenate([np.asarray(Image.open(f).convert("L"))[
                        np.asarray(Image.open(f).convert("L")) > 0] for f in fs])
    print(f"{ten:<9} {len(fs):3d} ảnh   "
          f"trung bình {v.mean():5.1f}   lệch chuẩn {v.std():5.1f}   "
          f"p50 {np.percentile(v,50):3.0f}  p90 {np.percentile(v,90):3.0f}  "
          f"p99 {np.percentile(v,99):3.0f}   tỉ lệ >200 {(v>200).mean():.3f}")
import glob, os, json
import numpy as np, nibabel as nib
from collections import defaultdict

ROOT = r"E:\brian_mra\00_references\TopBrain_TB56_Stenosis"

labels = json.load(open(glob.glob(os.path.join(ROOT, "labelmap", "*.json"))[0],
                        encoding="utf-8"))["labels"]
id2name = {v: k for k, v in labels.items()}

files = sorted(f for f in glob.glob(os.path.join(ROOT, "labelsTr_TB56", "*.nii.gz"))
               if "mr" in os.path.basename(f).lower())
print(f"{len(files)} ca MR\n")

n_case, n_vox = defaultdict(int), defaultdict(int)
for f in files:
    a = np.asarray(nib.load(f).dataobj)
    for lid, n in zip(*[x.tolist() for x in np.unique(a, return_counts=True)]):
        if lid:
            n_case[lid] += 1
            n_vox[lid] += n

print(f"{'id':>3}  {'ten':<16}{'so ca':>7}{'voxel':>12}")
for lid in sorted(k for k in id2name if k):
    nm = id2name[lid]
    if lid in n_case:
        print(f"{lid:>3}  {nm:<16}{n_case[lid]:>7}{n_vox[lid]:>12,}")
    else:
        print(f"{lid:>3}  {nm:<16}{'-':>7}{'-':>12}   KHONG CO")
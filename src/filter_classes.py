"""
filter_classes.py — Tạo một bản export mới chỉ giữ một số lớp

Dự án môn Data Science dùng 9 lớp vòng Willis, bỏ VA. Luận văn vẫn cần
đủ 11 lớp (ca P751 hẹp đúng ở VA-R). Nên không sửa tại chỗ — tạo bản
riêng, bản gốc giữ nguyên.

    all_v1/        11 lớp   <- luận văn, KHÔNG đụng vào
    femh_cow9/      9 lớp   <- môn học, script này tạo ra

Chỉ số lớp được đánh lại cho liền mạch 0..N-1 theo đúng thứ tự trong
classes.txt mới. Với bộ FEMH thì VA đứng cuối bảng chữ cái nên 0-8 giữ
nguyên, chỉ bỏ 9 và 10 — nhưng script vẫn tự tính để không phụ thuộc
vào may mắn đó.

Lát nào sau khi lọc không còn hộp nào thì bỏ, cho khớp với cách
nii_to_yolo.py xử lý dữ liệu công khai — hai bộ phải cùng một chính
sách thì so sánh mới công bằng. Dùng --keep-empty nếu muốn giữ.

Chạy:
    python datascience/filter_classes.py `
        --src  ...\\Exports\\all_v1 `
        --dst  ...\\Exports\\femh_cow9
"""

import argparse
import shutil
import sys
from pathlib import Path

# 9 lớp vòng Willis — trùng với classes.txt mà nii_to_yolo.py sinh ra
KEEP = ["ACA-L", "ACA-R", "BA", "ICA-L", "ICA-R",
        "MCA-L", "MCA-R", "PCA-L", "PCA-R"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="export nguồn")
    ap.add_argument("--dst", required=True, help="export đích (tạo mới)")
    ap.add_argument("--keep", nargs="*", default=KEEP,
                    help="danh sách lớp giữ lại")
    ap.add_argument("--keep-empty", action="store_true",
                    help="giữ cả lát không còn hộp nào sau khi lọc")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    src_img, src_lbl = src / "images", src / "labels"
    if not src_img.is_dir():
        sys.exit(f"Không thấy {src_img}")

    old = [l.strip() for l in (src / "classes.txt").read_text(
        encoding="utf-8").splitlines() if l.strip()]

    keep = [c for c in args.keep if c in old]
    missing = [c for c in args.keep if c not in old]
    if missing:
        print(f"Cảnh báo: không có trong nguồn, bỏ qua: {', '.join(missing)}")
    if not keep:
        sys.exit("Không lớp nào khớp.")

    # chỉ số cũ -> chỉ số mới; lớp bị loại ánh xạ sang None
    remap = {old.index(c): keep.index(c) for c in keep}
    dropped = [c for c in old if c not in keep]

    print(f"\ngiữ ({len(keep)}):  {', '.join(keep)}")
    print(f"bỏ  ({len(dropped)}):  {', '.join(dropped) or '-'}\n")

    dst_img, dst_lbl = dst / "images", dst / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    (dst / "classes.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")

    n_img = n_box = n_drop_box = n_skip = 0
    per_class = [0] * len(keep)

    for p in sorted(src_img.iterdir()):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue

        lines = []
        lbl = src_lbl / f"{p.stem}.txt"
        if lbl.exists():
            for ln in lbl.read_text().splitlines():
                parts = ln.split()
                if len(parts) != 5:
                    continue
                c = int(parts[0])
                if c not in remap:
                    n_drop_box += 1
                    continue
                new_c = remap[c]
                per_class[new_c] += 1
                lines.append(" ".join([str(new_c)] + parts[1:]))

        if not lines and not args.keep_empty:
            n_skip += 1
            continue

        shutil.copy2(p, dst_img / p.name)
        (dst_lbl / f"{p.stem}.txt").write_text("\n".join(lines))
        n_img += 1
        n_box += len(lines)

    print(f"{n_img} ảnh · {n_box} hộp -> {dst.resolve()}")
    print(f"bỏ {n_drop_box} hộp thuộc lớp bị loại"
          f"{f', và {n_skip} lát không còn hộp nào' if n_skip else ''}\n")
    for name, n in zip(keep, per_class):
        print(f"  {name:<8}{n:>6}")


if __name__ == "__main__":
    main()
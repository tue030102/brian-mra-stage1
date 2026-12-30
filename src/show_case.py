"""Vẽ hộp nhãn lên từng lát của MỘT ca, xuất ra một folder PNG để xem quy ước gán nhãn.

Ví dụ:
    python show_case.py --data E:\\brian_mra\\02_anatomy_dataset\\Exports\\topbrain_cow9 ^
                        --case TB001 --out E:\\brian_mra\\datascience\\xem\\TB001

    python show_case.py --data ...\\femh_cow9 --case P021 --out ...\\xem\\P021 --only MCA-L MCA-R
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# màu cố định theo TÊN lớp -> cùng mạch luôn cùng màu ở mọi bộ dữ liệu
COLORS = {
    "ACA-L": (230, 25, 75),  "ACA-R": (245, 130, 49),
    "BA":    (255, 225, 25),
    "ICA-L": (60, 180, 75),  "ICA-R": (66, 212, 244),
    "MCA-L": (67, 99, 216),  "MCA-R": (145, 30, 180),
    "PCA-L": (240, 50, 230), "PCA-R": (169, 169, 169),
    "VA-L":  (154, 99, 36),  "VA-R":  (128, 0, 0),
}
FALLBACK = (0, 255, 0)


def load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục export (images/ labels/ classes.txt)")
    ap.add_argument("--case", required=True, help="tiền tố tên ca, vd TB001 hoặc P021")
    ap.add_argument("--out", required=True, help="folder xuất ra")
    ap.add_argument("--every", type=int, default=1, help="lấy 1 lát mỗi N lát")
    ap.add_argument("--scale", type=int, default=3, help="phóng to bao nhiêu lần (NEAREST)")
    ap.add_argument("--only", nargs="*", default=None,
                    help="chỉ vẽ các lớp này, vd --only MCA-L MCA-R")
    ap.add_argument("--no-text", action="store_true", help="không ghi tên lớp, chỉ vẽ hộp")
    args = ap.parse_args()

    data = Path(args.data)
    cls_file = data / "classes.txt"
    if not cls_file.exists():
        raise SystemExit(f"Không tìm thấy {cls_file}")
    names = [c.strip() for c in cls_file.read_text(encoding="utf-8").splitlines() if c.strip()]

    keep = set(args.only) if args.only else None
    if keep:
        unknown = keep - set(names)
        if unknown:
            raise SystemExit(f"Lớp không có trong classes.txt: {sorted(unknown)}")

    imgs = sorted(p for p in (data / "images").glob("*.png") if args.case in p.name)
    if not imgs:
        raise SystemExit(f"Không có ảnh nào chứa '{args.case}' trong {data / 'images'}")
    imgs = imgs[:: max(1, args.every)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = max(1, args.scale)
    font = load_font(max(9, 4 * s))

    total, rows = {}, []

    for ip in imgs:
        im = Image.open(ip).convert("L")
        w, h = im.size
        canvas = im.resize((w * s, h * s), Image.NEAREST).convert("RGB")
        d = ImageDraw.Draw(canvas)

        per_cls = {}
        for line in (data / "labels" / f"{ip.stem}.txt").read_text(encoding="utf-8").splitlines() \
                if (data / "labels" / f"{ip.stem}.txt").exists() else []:
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            nm = names[c] if 0 <= c < len(names) else f"cls{c}"
            if keep and nm not in keep:
                continue
            per_cls[nm] = per_cls.get(nm, 0) + 1
            total[nm] = total.get(nm, 0) + 1

            col = COLORS.get(nm, FALLBACK)
            x0 = (cx - bw / 2) * w * s
            y0 = (cy - bh / 2) * h * s
            x1 = (cx + bw / 2) * w * s
            y1 = (cy + bh / 2) * h * s
            d.rectangle([x0, y0, x1, y1], outline=col, width=1)
            if not args.no_text:
                ty = max(0, y0 - (font.size + 2))
                d.text((x0 + 1, ty), nm, fill=col, font=font)

        tally = "  ".join(f"{k}:{v}" for k, v in sorted(per_cls.items()))
        d.text((4, 4), f"{ip.stem}   {tally or 'khong co hop'}", fill=(255, 255, 255), font=font)

        canvas.save(out / f"{ip.stem}.png")
        rows.append((ip.stem, sum(per_cls.values()), tally))

    n = len(imgs)
    lines = [f"ca {args.case}  —  {n} lat, {sum(total.values())} hop",
             f"nguon: {data}", "",
             f"{'lop':<8}{'hop':>6}{'hop/lat':>10}{'lat co lop nay':>18}"]
    for nm in names:
        if nm in total:
            n_sl = sum(1 for _, _, t in rows if f"{nm}:" in t)
            lines.append(f"{nm:<8}{total[nm]:>6}{total[nm] / max(n_sl, 1):>10.2f}{n_sl:>18}")
    lines += ["", "tung lat:"] + [f"  {st:<34}{c:>3}  {t}" for st, c, t in rows]
    (out / "_tong_ket.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[:4 + len(total)]))
    print(f"\n-> {out}  ({n} file PNG + _tong_ket.txt)")


if __name__ == "__main__":
    main()
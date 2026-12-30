"""xem_du_doan.py — vẽ hộp MODEL DỰ ĐOÁN (và hộp thật) lên từng lát của một ca.

Để trả lời câu "model vẽ thừa ở ĐÂU", thay vì chỉ biết nó vẽ thừa bao nhiêu.

    python src/xem_du_doan.py --ckpt checkpoints/A2_topbrain_full/last.pt \
        --data ...\\Exports\\femh_cow9 --case P559 --only PCA-L PCA-R \
        --score 0.3 --out ...\\xem\\P559_pred

Hộp THẬT  : nét trắng mảnh
Hộp DỰ ĐOÁN: màu theo lớp, kèm điểm tin cậy

--score là ngưỡng điểm. eval.py dùng 0.05 (gần như mọi thứ). Xem ở 0.3 và
0.5 để phân biệt "model tin có mạch ở đó" với "nhiễu ngưỡng thấp".
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

try:
    from .dataset import MRAVesselDataset, collate_fn
    from .model import Stage1Detector
except ImportError:
    from dataset import MRAVesselDataset, collate_fn
    from model import Stage1Detector

COLORS = {
    "ACA-L": (230, 25, 75),  "ACA-R": (245, 130, 49),
    "BA":    (255, 225, 25),
    "ICA-L": (60, 180, 75),  "ICA-R": (66, 212, 244),
    "MCA-L": (67, 99, 216),  "MCA-R": (145, 30, 180),
    "PCA-L": (240, 50, 230), "PCA-R": (169, 169, 169),
    "VA-L":  (154, 99, 36),  "VA-R":  (128, 0, 0),
}
GT_COLOR = (255, 255, 255)


def load_font(size):
    for p in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", type=float, default=0.3,
                    help="ngưỡng điểm tin cậy (eval.py dùng 0.05)")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-gt", action="store_true", help="chỉ vẽ dự đoán")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {})
    names = ck["class_names"]
    size = int(ck_args.get("size", 768))

    keep = set(args.only) if args.only else None
    if keep:
        bad = keep - set(names)
        if bad:
            raise SystemExit(f"Lớp không có: {sorted(bad)}  (có: {names})")

    data = Path(args.data)
    probe = MRAVesselDataset(args.data, image_size=size)
    stems = [s for s in probe.stems if args.case in s]
    if not stems:
        raise SystemExit(f"Không lát nào chứa '{args.case}'. Ví dụ: {probe.stems[:3]}")

    ds = MRAVesselDataset(args.data, image_size=size, augment=False,
                          file_stems=stems)
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0,
                    collate_fn=collate_fn)

    kw = dict(num_classes=len(names),
              freeze_first_n=int(ck_args.get("freeze", 16)),
              neck_channels=int(ck_args.get("neck_channels", 128)))
    if ck_args.get("model_path"):
        kw["model_path"] = ck_args["model_path"]
    model = Stage1Detector(**kw).to(args.device)
    model.load_state_dict(ck["model"])
    model.eval()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    font = load_font(13)

    order = list(ds.stems)
    i = 0
    n_pred = n_gt = 0
    rows = []

    with torch.no_grad():
        for images, targets, _ in dl:
            preds = model.predict(images.to(args.device), score_thresh=args.score)

            for pred, tgt in zip(preds, targets):
                stem = order[i]; i += 1

                src = data / "images" / f"{stem}.png"
                canvas = Image.open(src).convert("L").resize(
                    (size, size), Image.NEAREST).convert("RGB")
                d = ImageDraw.Draw(canvas)

                # --- hộp thật: nét trắng mảnh ---
                k_gt = 0
                if not args.no_gt:
                    tb = tgt["boxes"].cpu().numpy()
                    tl = tgt["labels"].cpu().numpy()
                    for (x1, y1, x2, y2), c in zip(tb, tl):
                        nm = names[int(c)]
                        if keep and nm not in keep:
                            continue
                        d.rectangle([x1, y1, x2, y2], outline=GT_COLOR, width=1)
                        k_gt += 1

                # --- hộp dự đoán: màu theo lớp + điểm ---
                pb = pred["boxes"].cpu().numpy()
                ps = pred["scores"].cpu().numpy()
                pl = pred["labels"].cpu().numpy()
                k_pr = 0
                for (x1, y1, x2, y2), s, c in zip(pb, ps, pl):
                    nm = names[int(c)]
                    if keep and nm not in keep:
                        continue
                    col = COLORS.get(nm, (0, 255, 0))
                    d.rectangle([x1, y1, x2, y2], outline=col, width=2)
                    d.text((x1 + 1, max(0, y1 - 14)), f"{nm} {s:.2f}",
                           fill=col, font=font)
                    k_pr += 1

                d.text((4, 4),
                       f"{stem}   that {k_gt}   du doan {k_pr}  (nguong {args.score})",
                       fill=(255, 255, 255), font=font)
                canvas.save(out / f"{stem}.png")

                n_gt += k_gt
                n_pred += k_pr
                rows.append((stem, k_gt, k_pr))

    print(f"{len(rows)} lat   that {n_gt}   du doan {n_pred}   "
          f"(ty le {n_pred / max(n_gt, 1):.1f}x)  o nguong {args.score}")
    print(f"-> {out}")
    (out / "_tong_ket.txt").write_text(
        f"ckpt {args.ckpt}\ndata {args.data}\nnguong {args.score}\n"
        f"lop {args.only or 'tat ca'}\n\n"
        f"{'lat':<40}{'that':>6}{'du doan':>9}\n" +
        "\n".join(f"{s:<40}{g:>6}{p:>9}" for s, g, p in rows) +
        f"\n\nTONG{'':<36}{n_gt:>6}{n_pred:>9}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
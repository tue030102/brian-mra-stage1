"""
overfit.py — Cố tình overfit vài lát để kiểm tra pipeline

Đây KHÔNG phải huấn luyện thật. Mục đích là trả lời bốn câu hỏi, trước khi
bỏ hàng chục giờ gán thêm dữ liệu:

    1. Loss có giảm về gần 0 không?
       Không giảm -> lỗi ở gán target, ở loss, hoặc lr sai.
    2. Model có vẽ lại đúng những hộp nó vừa học không?
       Loss thấp mà predict ra rỗng -> lỗi ở decode hộp hoặc NMS.
    3. Tên lớp giữa dataset và model có khớp không?
    4. Bộ nhớ GPU có đủ ở cấu hình định dùng không?

Một model lành mạnh phải overfit được vài ảnh. Nếu không làm nổi việc dễ
nhất này thì train trên dữ liệu thật chắc chắn hỏng.

Chạy:
    python src/overfit.py --data E:\\...\\Exports\\P021_v1
    python src/overfit.py --data ... --n-slices 6 --steps 300
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from .dataset import MRAVesselDataset, collate_fn, IMAGE_MEAN, IMAGE_STD
    from .model import Stage1Detector
    from .eval import box_iou, DetectionEvaluator
except ImportError:
    from dataset import MRAVesselDataset, collate_fn, IMAGE_MEAN, IMAGE_STD
    from model import Stage1Detector
    from eval import box_iou, DetectionEvaluator


# ----------------------------------------------------------------------
# Chọn lát
# ----------------------------------------------------------------------

def pick_stems(root: Path, n: int):
    """Chọn n lát phủ được nhiều lớp nhất.

    Lấy ngẫu nhiên dễ trúng toàn lát tầng thấp chỉ có VA và ICA, khi đó
    test không nói lên gì về các lớp còn lại. Nên chọn tham lam: mỗi bước
    lấy lát mang về nhiều lớp mới nhất, hoà thì lấy lát nhiều hộp hơn.
    """
    lbl_dir = Path(root) / "labels"
    info = {}

    for f in sorted(lbl_dir.glob("*.txt")):
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        if not lines:                      # lát trống, không dùng để overfit
            continue
        info[f.stem] = (len(lines), {int(l.split()[0]) for l in lines})

    if not info:
        raise RuntimeError(f"Không có file nhãn nào trong {lbl_dir}")

    picked, covered = [], set()
    while len(picked) < n and info:
        stem = max(info, key=lambda s: (len(info[s][1] - covered), info[s][0]))
        covered |= info[stem][1]
        picked.append(stem)
        del info[stem]

    return sorted(picked), covered


# ----------------------------------------------------------------------
# Vẽ kết quả
# ----------------------------------------------------------------------

def draw(image, gt, pred, names, path):
    """Lưu ảnh có hộp thật (xanh) và hộp dự đoán (đỏ) để nhìn bằng mắt."""
    from PIL import Image, ImageDraw

    arr = image.detach().cpu().float()
    arr = (arr * IMAGE_STD + IMAGE_MEAN).clamp(0, 1) * 255
    img = Image.fromarray(
        arr.permute(1, 2, 0).numpy().astype("uint8")
    ).convert("RGB")
    d = ImageDraw.Draw(img)

    for b, c in zip(gt["boxes"].tolist(), gt["labels"].tolist()):
        d.rectangle(b, outline=(0, 255, 0), width=2)
        d.text((b[0], max(0, b[1] - 11)), names[c], fill=(0, 255, 0))

    for b, c, s in zip(pred["boxes"].tolist(),
                       pred["labels"].tolist(),
                       pred["scores"].tolist()):
        d.rectangle(b, outline=(255, 60, 60), width=1)
        d.text((b[0], b[3] + 1), f"{names[c]} {s:.2f}", fill=(255, 60, 60))

    img.save(path)


# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục export của Label Studio")
    ap.add_argument("--out", default="_overfit", help="nơi lưu ảnh kiểm tra")
    ap.add_argument("--model-path", default=None)

    ap.add_argument("--n-slices", type=int, default=6)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="lr cao hơn train thật: mục tiêu là overfit nhanh")
    ap.add_argument("--neck-channels", type=int, default=128)
    ap.add_argument("--freeze", type=int, default=16)
    ap.add_argument("--unfreeze-encoder", action="store_true",
                    help="mở 8 block cuối; mặc định đóng băng cho nhanh")
    ap.add_argument("--score-thresh", type=float, default=0.3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- chọn lát và nạp ---
    stems, covered = pick_stems(args.data, args.n_slices)
    ds = MRAVesselDataset(args.data, image_size=args.size,
                          augment=False, file_stems=stems)

    dl = DataLoader(ds, batch_size=len(ds), shuffle=False,
                    collate_fn=collate_fn, num_workers=0)
    images, targets, names_in_batch = next(iter(dl))

    images = images.to(args.device)
    targets = [{k: v.to(args.device) for k, v in t.items()} for t in targets]

    cls_names = ds.class_names
    n_box = sum(t["boxes"].shape[0] for t in targets)

    print(f"\n{len(ds)} lát, {n_box} hộp, "
          f"{len(covered)}/{ds.num_classes} lớp có mặt")
    print("lớp vắng mặt:",
          ", ".join(cls_names[i] for i in range(ds.num_classes)
                    if i not in covered) or "không")
    for t, s in zip(targets, names_in_batch):
        print(f"  {s}: {t['boxes'].shape[0]} hộp")

    # --- model ---
    kwargs = dict(
        num_classes=ds.num_classes,
        freeze_first_n=args.freeze,
        neck_channels=args.neck_channels,
        class_names=cls_names,
    )
    if args.model_path:
        kwargs["model_path"] = args.model_path

    model = Stage1Detector(**kwargs).to(args.device)
    model.set_encoder_frozen(not args.unfreeze_encoder)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\ntrainable {n_train/1e6:.1f}M   "
          f"encoder {'mở' if args.unfreeze_encoder else 'đóng băng'}\n")

    opt = torch.optim.AdamW(
        model.param_groups(lr=args.lr, encoder_lr_mult=0.1),
        lr=args.lr, weight_decay=0.0,          # overfit thì không cần decay
    )

    # --- vòng lặp: cùng một batch, lặp đi lặp lại ---
    torch.cuda.reset_peak_memory_stats()
    model.train()

    for step in range(1, args.steps + 1):
        losses = model(images, targets)
        total = losses["loss_cls"] + losses["loss_box"] + losses["loss_ctr"]

        if not torch.isfinite(total):
            print(f"bước {step}: loss = {total.item()}, dừng. "
                  f"Lr quá cao hoặc có lỗi trong loss.")
            return

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"]], 10.0
        )
        opt.step()

        if step % 25 == 0 or step == 1:
            print(f"bước {step:4d}/{args.steps}  "
                  f"loss {total.item():7.4f}  "
                  f"(cls {losses['loss_cls'].item():.4f} "
                  f"box {losses['loss_box'].item():.4f} "
                  f"ctr {losses['loss_ctr'].item():.4f})")

    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"\nVRAM đỉnh: {peak:.2f} GB  (batch {len(ds)} @ {args.size})")

    # --- kiểm tra lại bằng predict ---
    model.eval()
    with torch.no_grad():
        preds = model.predict(images, score_thresh=args.score_thresh)

    print(f"\ndự đoán ở ngưỡng {args.score_thresh}:")
    print(f"{'lát':<28} {'#thật':>6} {'#đoán':>6} {'khớp':>6}")
    print("-" * 50)

    tot_gt = tot_match = 0
    for i, (t, p, s) in enumerate(zip(targets, preds, names_in_batch)):
        gt_b, gt_l = t["boxes"].cpu(), t["labels"].cpu()
        p_b, p_l = p["boxes"].cpu(), p["labels"].cpu()

        match = 0
        if gt_b.numel() and p_b.numel():
            ious = box_iou(p_b, gt_b)
            # chỉ tính khớp khi cùng lớp và IoU >= 0.5
            ok = (p_l[:, None] == gt_l[None, :]) & (ious >= 0.5)
            match = int(ok.any(dim=0).sum())

        tot_gt += gt_b.shape[0]
        tot_match += match
        print(f"{s[-20:]:<28} {gt_b.shape[0]:>6} {p_b.shape[0]:>6} {match:>6}")

        draw(images[i], {"boxes": gt_b, "labels": gt_l},
             {"boxes": p_b, "labels": p_l, "scores": p["scores"].cpu()},
             cls_names, out_dir / f"{s}.png")

    recall = tot_match / max(tot_gt, 1)
    print(f"\nrecall (cùng lớp, IoU>=0.5): {tot_match}/{tot_gt} = {recall:.2%}")

    # --- mAP trên chính dữ liệu đã học ---
    with torch.no_grad():
        loose = model.predict(images, score_thresh=0.05)
    ev = DetectionEvaluator(ds.num_classes, cls_names, iou_thresh=0.5)
    ev.update(loose, [{k: v.cpu() for k, v in t.items()} for t in targets])
    print()
    print(ev.report())

    print(f"\nảnh kiểm tra: {out_dir.resolve()}")
    print("  xanh = hộp thật, đỏ = hộp model đoán")

    # --- kết luận ---
    print("\n" + "=" * 52)
    if recall >= 0.9:
        print("ĐẠT. Pipeline chạy đúng, có thể gán thêm dữ liệu rồi train thật.")
    elif recall >= 0.5:
        print("CHƯA ĐẠT HẲN. Thử --steps 600 hoặc --lr 2e-3 trước khi nghi code.")
    else:
        print("HỎNG. Model không học nổi vài ảnh.")
        print("Xem loss ở trên: còn cao thì lỗi ở loss/target,")
        print("gần 0 mà vẫn không đoán ra thì lỗi ở predict hoặc NMS.")
    print("=" * 52)


if __name__ == "__main__":
    main()
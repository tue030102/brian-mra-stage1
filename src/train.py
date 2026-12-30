"""
train.py — Huấn luyện GĐ1

Lịch train hai pha, cần thiết vì neck và head khởi tạo ngẫu nhiên còn
encoder đã pretrain:

    pha 1 (warmup) : đóng băng toàn bộ encoder, chỉ train neck + head
                     — gradient ban đầu rất nhiễu, nếu để chảy vào
                       encoder sẽ phá hỏng biểu diễn đã học
    pha 2          : mở 8 block cuối của encoder, lr nhỏ hơn 10 lần

Chạy:
    python src/train.py --data E:\\...\\export --epochs 60
    python src/train.py --data ... --val-cases P022 P023

    # ngân sách cố định theo BƯỚC, để so công bằng giữa các bộ dữ liệu
    python src/train.py --data ...\\topbrain_cow9 --max-steps 2000 \\
           --val-cases TB023 TB024 TB025 TB026 TB027 --seed 0

    # thí nghiệm C: khởi tạo từ checkpoint đã train trên dữ liệu công
    # khai, rồi tinh chỉnh trên nhãn của mình. Mọi tham số khác giữ y
    # hệt thí nghiệm B để điểm khởi tạo là khác biệt duy nhất.
    python src/train.py --data ...\\femh_cow9_train_v2 --max-steps 6000 \\
           --init-from checkpoints\\A2_topbrain_full\\last.pt \\
           --val-cases P004 --out checkpoints\\C_femh_noP004 --seed 0
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from .dataset import MRAVesselDataset, collate_fn, split_by_case
    from .model import Stage1Detector
    from .eval import evaluate
except ImportError:
    from dataset import MRAVesselDataset, collate_fn, split_by_case
    from model import Stage1Detector
    from eval import evaluate


# ----------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Cố định mọi nguồn ngẫu nhiên.

    Nhiễu giữa hai lần chạy cùng cấu hình đo được là ±0.04 mAP — lớn hơn
    nhiều hiệu ứng mà ta muốn phát hiện. Không cố định seed thì không
    phân biệt được "thay đổi có tác dụng" với "lần này may".
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(worker_id: int) -> None:
    """DataLoader worker có RNG riêng; augment dùng `random` nên phải
    gieo lại trong từng worker, nếu không mỗi lần chạy vẫn khác."""
    s = torch.initial_seed() % 2**31
    random.seed(s)
    np.random.seed(s)


class AverageMeter:
    def __init__(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


def cosine_lr(step: int, total: int, warmup: int, base: float) -> float:
    """Learning rate: tăng tuyến tính rồi giảm theo cosine.

    Warmup cần vì lr cao ngay từ bước đầu dễ làm loss nổ khi head chưa
    học được gì.
    """
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * progress))


def build_loaders(args):
    """Tạo dataloader train/val, chia theo ca."""
    probe = MRAVesselDataset(args.data, image_size=args.size)
    all_stems = probe.stems

    if args.val_cases:
        train_stems, val_stems = split_by_case(all_stems, args.val_cases)
        if not val_stems:
            raise ValueError(
                f"Không ảnh nào khớp val-cases {args.val_cases}. "
                f"Ví dụ tên file: {all_stems[:3]}"
            )
    else:
        # không chỉ định ca val: lấy 15% cuối, chỉ dùng để chạy thử
        n_val = max(1, int(len(all_stems) * 0.15))
        train_stems, val_stems = all_stems[:-n_val], all_stems[-n_val:]
        print("CẢNH BÁO: chia ngẫu nhiên theo ảnh, không theo bệnh nhân.\n"
              "          Lát liền kề gần như trùng nhau nên kết quả val\n"
              "          sẽ đẹp giả. Dùng --val-cases cho kết quả thật.")

    train_ds = MRAVesselDataset(args.data, image_size=args.size,
                                augment=True, file_stems=train_stems)
    val_ds = MRAVesselDataset(args.data, image_size=args.size,
                              augment=False, file_stems=val_stems)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_dl = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=True, drop_last=False,
        generator=g, worker_init_fn=worker_init,
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_ds, val_ds, train_dl, val_dl


def nap_khoi_tao(model, duong_dan: str, ten_lop_dulieu, args) -> None:
    """Nạp trọng số từ một checkpoint đã train sẵn (thí nghiệm C).

    Khác với --model-path (trỏ tới encoder gốc Qwen3-VL), cái này nạp
    TOÀN BỘ encoder + neck + head từ một lần train trước. Dừng ngay nếu
    thứ tự lớp hoặc kiến trúc không khớp: nạp nhầm thứ tự lớp thì model
    vẫn train bình thường mà mọi nhãn đều lệch, không có cách nào phát
    hiện từ đường loss.
    """
    ck = torch.load(duong_dan, map_location=args.device, weights_only=False)

    ten_lop_ck = ck.get("class_names")
    if ten_lop_ck is not None and list(ten_lop_ck) != list(ten_lop_dulieu):
        raise SystemExit(
            "DỪNG: thứ tự lớp của checkpoint khác dữ liệu.\n"
            f"  checkpoint: {list(ten_lop_ck)}\n"
            f"  dữ liệu   : {list(ten_lop_dulieu)}"
        )

    ck_args = ck.get("args") or {}
    for ten, cua_ta in (("size", args.size),
                        ("neck_channels", args.neck_channels)):
        cua_ck = ck_args.get(ten)
        if cua_ck is not None and cua_ck != cua_ta:
            raise SystemExit(
                f"DỪNG: --{ten.replace('_', '-')} không khớp. "
                f"checkpoint dùng {cua_ck}, lần chạy này {cua_ta}."
            )

    state = ck.get("model")
    if state is None:
        raise SystemExit(
            f"DỪNG: {duong_dan} không có khóa 'model'. "
            f"Các khóa có: {sorted(ck.keys())}"
        )

    thieu, thua = model.load_state_dict(state, strict=False)

    print(f"\nkhởi tạo từ : {duong_dan}")
    print(f"  checkpoint đó đã chạy {ck.get('step', '?')} bước, "
          f"train trên {ck_args.get('data', '?')}")
    if thieu:
        print(f"  THIẾU {len(thieu)} tensor, ví dụ {thieu[:3]}")
    if thua:
        print(f"  THỪA  {len(thua)} tensor, ví dụ {thua[:3]}")
    if not thieu and not thua:
        print("  nạp khớp hoàn toàn")
    print()


# ----------------------------------------------------------------------
# Một epoch
# ----------------------------------------------------------------------

def train_one_epoch(
    model, loader, optimizer, device, epoch, total_epochs,
    base_lr, warmup_steps, global_step, total_steps, log_every=10,
    unfreeze_at: Optional[int] = None,
) -> Dict[str, float]:
    model.train()
    meters = {k: AverageMeter() for k in ("cls", "box", "ctr", "total")}
    t0 = time.time()

    for i, (images, targets, _) in enumerate(loader):
        if global_step >= total_steps:
            break                     # hết ngân sách bước, dừng giữa epoch

        # chuyển pha theo BƯỚC, không theo epoch: bộ dữ liệu lớn có rất
        # nhiều bước mỗi epoch, nếu chuyển theo epoch thì pha 2 có thể
        # không bao giờ tới
        if unfreeze_at is not None and global_step == unfreeze_at:
            model.set_encoder_frozen(False)
            n = sum(p.numel() for p in model.parameters()
                    if p.requires_grad) / 1e6
            print(f"\n  pha 2 tại bước {global_step} — mở encoder "
                  f"(trainable {n:.1f}M)\n")

        images = images.to(device, non_blocking=True)
        targets = [
            {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
            for t in targets
        ]

        lr = cosine_lr(global_step, total_steps, warmup_steps, base_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)

        losses = model(images, targets)
        total = losses["loss_cls"] + losses["loss_box"] + losses["loss_ctr"]

        if not torch.isfinite(total):
            print(f"  [bước {i}] loss không hữu hạn, bỏ qua batch này")
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            continue

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]], 10.0
        )
        optimizer.step()

        n = images.shape[0]
        meters["cls"].update(losses["loss_cls"].item(), n)
        meters["box"].update(losses["loss_box"].item(), n)
        meters["ctr"].update(losses["loss_ctr"].item(), n)
        meters["total"].update(total.item(), n)
        global_step += 1

        if (i + 1) % log_every == 0:
            print(f"  epoch {epoch}/{total_epochs}  "
                  f"bước {i+1}/{len(loader)}  "
                  f"loss {meters['total'].avg:.4f}  lr {lr:.2e}")

    return {
        "loss": meters["total"].avg,
        "cls": meters["cls"].avg,
        "box": meters["box"].avg,
        "ctr": meters["ctr"].avg,
        "time": time.time() - t0,
        "step": global_step,
    }


# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục export của Label Studio")
    ap.add_argument("--out", default="checkpoints", help="nơi lưu checkpoint")
    ap.add_argument("--model-path", default=None, help="checkpoint Qwen3-VL")
    ap.add_argument("--init-from", default=None,
                    help="last.pt của một lần train trước, dùng làm điểm "
                         "khởi tạo cho encoder + neck + head (thí nghiệm C). "
                         "Khác --model-path, vốn trỏ tới encoder gốc.")

    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--warmup-epochs", type=int, default=10,
                    help="số epoch đóng băng toàn bộ encoder")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--encoder-lr-mult", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.05)

    ap.add_argument("--freeze", type=int, default=16,
                    help="số block encoder đóng băng ở pha 2")
    ap.add_argument("--neck-channels", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val-cases", nargs="*", default=None,
                    help="mã ca thuộc tập val, ví dụ: P022 P023")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0,
                    help="cố định ngẫu nhiên; nhiễu run-to-run là ±0.04 mAP")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="ngân sách bước cố định (0 = dùng --epochs). "
                         "Dùng cái này khi so giữa các bộ dữ liệu khác cỡ, "
                         "vì cùng số epoch trên bộ to gấp 12 lần là ngân "
                         "sách lệch 12 lần")
    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- dữ liệu ---
    train_ds, val_ds, train_dl, val_dl = build_loaders(args)
    print(f"\ntrain: {len(train_ds)} ảnh   val: {len(val_ds)} ảnh")
    print(f"lớp  : {', '.join(train_ds.class_names)}\n")
    print(train_ds.stats())
    print()

    # --- mô hình ---
    kwargs = dict(
        num_classes=train_ds.num_classes,
        freeze_first_n=args.freeze,
        neck_channels=args.neck_channels,
    )
    if args.model_path:
        kwargs["model_path"] = args.model_path

    model = Stage1Detector(**kwargs).to(args.device)
    print(model.summary())

    # Nạp SAU khi dựng model và TRƯỚC khi tạo optimizer. Lịch learning
    # rate và lịch hai pha giữ nguyên, nên giữa B và C chỉ khác đúng một
    # thứ: điểm khởi tạo.
    if args.init_from:
        nap_khoi_tao(model, args.init_from, train_ds.class_names, args)

    # --- optimizer ---
    groups = model.param_groups(lr=args.lr, encoder_lr_mult=args.encoder_lr_mult)
    for g in groups:
        g["lr_mult"] = args.encoder_lr_mult if g["name"] == "encoder" else 1.0
    optimizer = torch.optim.AdamW(groups, lr=args.lr,
                                  weight_decay=args.weight_decay)

    steps_per_epoch = len(train_dl)
    if args.max_steps:
        total_steps = args.max_steps
        n_epochs = math.ceil(total_steps / steps_per_epoch)
    else:
        total_steps = args.epochs * steps_per_epoch
        n_epochs = args.epochs

    # tỷ lệ pha 1 giữ nguyên như lịch cũ (mặc định 10/60), nhưng tính
    # theo bước để không phụ thuộc cỡ bộ dữ liệu
    unfreeze_at = int(total_steps * args.warmup_epochs / max(args.epochs, 1))

    warmup_steps = min(500, total_steps // 20)
    global_step = 0
    best_map = -1.0
    history: List[Dict] = []

    print(f"\nngân sách: {total_steps} bước "
          f"({steps_per_epoch} bước/epoch, ~{n_epochs} epoch)")
    print(f"pha 2 bắt đầu tại bước {unfreeze_at}")
    print(f"seed: {args.seed}\n")

    # pha 1: đóng băng toàn bộ encoder
    model.set_encoder_frozen(True)
    print("pha 1 — đóng băng toàn bộ encoder\n")

    for epoch in range(1, n_epochs + 1):
        if global_step >= total_steps:
            break

        stats = train_one_epoch(
            model, train_dl, optimizer, args.device,
            epoch, n_epochs, args.lr, warmup_steps,
            global_step, total_steps, unfreeze_at=unfreeze_at,
        )
        global_step = stats["step"]

        line = (f"epoch {epoch:3d}/{n_epochs}  "
                f"loss {stats['loss']:.4f}  "
                f"(cls {stats['cls']:.3f} box {stats['box']:.3f} "
                f"ctr {stats['ctr']:.3f})  {stats['time']:.0f}s")

        record = {"epoch": epoch, **{k: v for k, v in stats.items()
                                     if k != "step"}}

        # --- đánh giá ---
        if epoch % args.eval_every == 0 or epoch == n_epochs \
                or global_step >= total_steps:
            ev = evaluate(model, val_dl, device=args.device)
            res = ev.compute()
            record["mAP"] = res["mAP"]
            line += f"  |  mAP {res['mAP']:.4f}"

            print(line)
            print()
            print(ev.report())
            print()

            if res["mAP"] > best_map:
                best_map = res["mAP"]
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "mAP": best_map,
                    "args": vars(args),
                    "class_names": train_ds.class_names,
                }, out_dir / "best.pt")
                print(f"  -> lưu best.pt (mAP {best_map:.4f})\n")
        else:
            print(line)

        history.append(record)
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # --- lưu cuối ---
    # last.pt là checkpoint dùng để SO SÁNH giữa các thí nghiệm: nó không
    # được chọn bằng tập val, nên không rò rỉ khi val trùng tập test
    # (với 3 ca FEMH thì không tách riêng val được). best.pt vẫn lưu để
    # tham khảo, nhưng đừng dùng nó cho bảng kết quả.
    torch.save({
        "epoch": epoch,
        "step": global_step,
        "model": model.state_dict(),
        "args": vars(args),
        "class_names": train_ds.class_names,
    }, out_dir / "last.pt")

    print(f"\nxong sau {global_step} bước. mAP tốt nhất: {best_map:.4f}")
    print(f"checkpoint: {out_dir.resolve()}")
    print("  so sánh giữa các thí nghiệm thì dùng last.pt, không dùng best.pt")


if __name__ == "__main__":
    main()
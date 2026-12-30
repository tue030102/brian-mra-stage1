"""
bench.py — Đo VRAM thật của các cấu hình, chọn bằng số thay vì đoán.

Chạy:  python src/bench.py
"""

import gc
import sys
import torch

try:
    from .model import Stage1Detector
except ImportError:
    from model import Stage1Detector


SIZE = 768


def fake_targets(batch: int, device):
    """Hộp giả cỡ mạch thật: VA 6px, ICA 20px, BA 12px."""
    one = {
        "boxes": torch.tensor([
            [380.0, 400.0, 386.0, 406.0],
            [300.0, 380.0, 320.0, 400.0],
            [384.0, 420.0, 396.0, 432.0],
        ], device=device),
        "labels": torch.tensor([8, 0, 10], device=device),
    }
    return [one for _ in range(batch)]


def measure(batch: int, neck_ch: int, n_conv: int, drop_p5: bool = False):
    """Trả về (VRAM GB, params trainable M) hoặc None nếu OOM."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    strides = (4, 8, 16) if drop_p5 else (4, 8, 16, 32)
    ranges = ((-1, 16), (16, 32), (32, 1e8)) if drop_p5 else \
             ((-1, 16), (16, 32), (32, 64), (64, 1e8))

    try:
        model = Stage1Detector(
            freeze_first_n=16,
            neck_channels=neck_ch,
            strides=strides,
            size_ranges=ranges,
        ).cuda()
        # chỉnh số conv trong tower của head
        if n_conv != 4:
            from head import FCOSHead
            model.head = FCOSHead(
                in_channels=neck_ch, num_classes=11,
                strides=strides, size_ranges=ranges, n_conv=n_conv,
            ).cuda()

        model.train()
        x = torch.rand(batch, 3, SIZE, SIZE, device="cuda")
        losses = model(x, fake_targets(batch, "cuda"))
        total = losses["loss_cls"] + losses["loss_box"] + losses["loss_ctr"]
        total.backward()

        vram = torch.cuda.max_memory_allocated() / 1e9
        n_train = sum(p.numel() for p in model.parameters()
                      if p.requires_grad) / 1e6

        del model, x, losses, total
        gc.collect()
        torch.cuda.empty_cache()
        return vram, n_train

    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return None


if __name__ == "__main__":
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)}  ({total_vram:.1f} GB)\n")

    configs = [
        # (batch, neck_ch, n_conv, drop_p5)
        (8, 256, 4, False),
        (8, 128, 4, False),
        (8, 128, 2, False),
        (8, 128, 2, True),
        (4, 256, 4, False),
    ]

    print(f"{'batch':>5} {'neck':>5} {'conv':>5} {'tầng':>5} "
          f"{'VRAM':>8} {'train':>8}  {'biên':>6}")
    print("-" * 52)

    for batch, neck_ch, n_conv, drop in configs:
        res = measure(batch, neck_ch, n_conv, drop)
        n_level = 3 if drop else 4
        if res is None:
            print(f"{batch:>5} {neck_ch:>5} {n_conv:>5} {n_level:>5} "
                  f"{'OOM':>8} {'—':>8}  {'—':>6}")
        else:
            vram, n_train = res
            margin = total_vram - vram
            flag = "  <-- chọn" if 0 < margin > 5 else ""
            print(f"{batch:>5} {neck_ch:>5} {n_conv:>5} {n_level:>5} "
                  f"{vram:>7.2f}G {n_train:>7.1f}M  {margin:>5.1f}G{flag}")

    print("\nBiên an toàn nên > 4 GB để chừa chỗ cho augmentation "
          "và ảnh nhiều hộp.")
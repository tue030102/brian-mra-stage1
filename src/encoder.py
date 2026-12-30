"""
encoder.py — Vision encoder cho GĐ1

Bọc visual tower của Qwen3-VL-4B (SigLIP-2 Large, 300M) thành một backbone
nhận ảnh [B,3,H,W] và trả về feature map 2D [B,1024,H/16,W/16].

Qwen3-VL nhận đầu vào dạng patch đã duỗi phẳng kèm grid_thw, không nhận
tensor ảnh thông thường. File này làm cầu nối giữa hai định dạng đó.

Thông số encoder (đã kiểm):
    patch_size   : 16
    hidden_size  : 1024
    depth        : 24 blocks
    merger       : 2x2  (không dùng ở GĐ1)
    deepstack    : blocks [5, 11, 17]  (không dùng ở GĐ1)
"""

from pathlib import Path

import torch
import torch.nn as nn


DEFAULT_MODEL_PATH = r"E:\brian_mra\models\qwen3vl4b"


class QwenVisualBackbone(nn.Module):
    """Visual tower của Qwen3-VL dùng làm backbone detection.

    Args:
        model_path: thư mục chứa checkpoint Qwen3-VL.
        freeze_first_n: số block đầu bị đóng băng (mặc định 16/24).
        dtype: kiểu dữ liệu, mặc định bfloat16.
    """

    PATCH_SIZE = 16
    TEMPORAL_PATCH = 2      # Qwen gộp 2 khung hình; ảnh tĩnh thì lặp lại
    HIDDEN_SIZE = 1024
    OUT_STRIDE = 16         # stride của feature map trả về

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        freeze_first_n: int = 16,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()

        self.dtype = dtype
        self.visual = self._load_visual(model_path, dtype)
        self.blocks = self._find_blocks(self.visual)
        self.depth = len(self.blocks)

        self.freeze_first_n = 0
        self.set_freeze(freeze_first_n)

    # ------------------------------------------------------------------
    # Khởi tạo
    # ------------------------------------------------------------------

    @staticmethod
    def _load_visual(model_path: str, dtype: torch.dtype) -> nn.Module:
        """Nạp checkpoint, trích phần visual, giải phóng phần LLM."""
        from transformers import AutoModelForImageTextToText

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")

        full = AutoModelForImageTextToText.from_pretrained(
            str(path), dtype=dtype, device_map="cpu"
        )
        visual = full.model.visual
        del full                      # bỏ phần LLM, chỉ giữ visual
        return visual

    @staticmethod
    def _find_blocks(visual: nn.Module) -> nn.ModuleList:
        """Tìm danh sách transformer block trong visual tower."""
        for name in ("blocks", "layers", "encoder_layers"):
            mod = getattr(visual, name, None)
            if isinstance(mod, nn.ModuleList):
                return mod
        raise AttributeError(
            "Không tìm thấy danh sách block. Kiểm tra lại bằng:\n"
            "    print([n for n, _ in visual.named_children()])"
        )

    # ------------------------------------------------------------------
    # Đóng băng
    # ------------------------------------------------------------------

    def set_freeze(self, n: int) -> None:
        """Đóng băng n block đầu, mở n còn lại.

        Mọi phần khác của visual tower (patch embedding, merger,
        deepstack merger) đều bị đóng băng — GĐ1 không dùng tới chúng,
        để trainable chỉ tốn bộ nhớ optimizer.

        n = 0  -> train toàn bộ 24 block
        n = 24 -> đóng băng toàn bộ
        """
        n = max(0, min(n, self.depth))
        self.freeze_first_n = n

        # đóng băng tất cả trước
        for p in self.visual.parameters():
            p.requires_grad = False

        # mở lại các block từ n trở đi
        for i, blk in enumerate(self.blocks):
            if i >= n:
                for p in blk.parameters():
                    p.requires_grad = True

        # patch embedding chỉ mở khi train toàn bộ
        if n == 0:
            for name, mod in self.visual.named_children():
                if "embed" in name.lower() and isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad = True

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    # ------------------------------------------------------------------
    # Chuyển định dạng
    # ------------------------------------------------------------------

    def _to_patches(self, x: torch.Tensor):
        """[B,3,H,W] -> (pixel_values, grid_thw) theo định dạng Qwen.

        Trả về:
            pixel_values: [B*gh*gw, 3*2*16*16]
            grid_thw    : [B, 3]
        """
        B, C, H, W = x.shape
        P, T = self.PATCH_SIZE, self.TEMPORAL_PATCH

        if H % P or W % P:
            raise ValueError(f"H và W phải chia hết cho {P}, nhận ({H}, {W})")

        gh, gw = H // P, W // P

        # ảnh tĩnh: lặp theo chiều thời gian -> [B,T,C,H,W]
        x = x.unsqueeze(1).expand(B, T, C, H, W)

        # tách thành lưới patch rồi duỗi phẳng
        x = x.reshape(B, T, C, gh, P, gw, P)
        x = x.permute(0, 3, 5, 2, 1, 4, 6).contiguous()
        pixel_values = x.reshape(B * gh * gw, C * T * P * P)

        grid_thw = torch.tensor(
            [[1, gh, gw]] * B, dtype=torch.long, device=x.device
        )
        return pixel_values, grid_thw, (B, gh, gw)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Ảnh -> feature map 2D.

        Args:
            x: [B,3,H,W], giá trị đã chuẩn hoá về [0,1]

        Returns:
            [B, 1024, H/16, W/16]
        """
        pixel_values, grid_thw, (B, gh, gw) = self._to_patches(x)
        pixel_values = pixel_values.to(self.dtype)

        out = self.visual(pixel_values, grid_thw=grid_thw)
        tokens = out.last_hidden_state                    # [B*gh*gw, 1024]

        feat = tokens.view(B, gh, gw, self.HIDDEN_SIZE)
        feat = feat.permute(0, 3, 1, 2).contiguous()      # [B,1024,gh,gw]
        return feat

    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        return (
            f"depth={self.depth}, frozen={self.freeze_first_n}, "
            f"hidden={self.HIDDEN_SIZE}, stride={self.OUT_STRIDE}, "
            f"trainable={self.num_trainable()/1e6:.1f}M"
        )


# ----------------------------------------------------------------------
# Test nhanh: python src/encoder.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    SIZE = 768
    BATCH = 2

    print("Đang nạp encoder…")
    enc = QwenVisualBackbone(freeze_first_n=16).cuda().eval()
    print(enc.extra_repr())

    x = torch.rand(BATCH, 3, SIZE, SIZE, device="cuda")
    with torch.no_grad():
        feat = enc(x)

    expect = (BATCH, 1024, SIZE // 16, SIZE // 16)
    print(f"\nvào : {tuple(x.shape)}")
    print(f"ra  : {tuple(feat.shape)}   (mong đợi {expect})")
    assert tuple(feat.shape) == expect, "Shape không khớp"

    # đo VRAM khi có backward
    enc.train()
    torch.cuda.reset_peak_memory_stats()
    loss = enc(x).float().mean()
    loss.backward()
    print(f"VRAM batch {BATCH} @ {SIZE}: "
          f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("\nOK")
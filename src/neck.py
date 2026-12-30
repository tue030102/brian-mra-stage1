"""
neck.py — Simple Feature Pyramid (ViTDet)

ViT phẳng chỉ cho một tầng độ phân giải (stride 16). Detection cần nhiều
tầng: vật nhỏ cần stride nhỏ, vật lớn cần stride lớn. File này dựng pyramid
4 tầng từ một tầng duy nhất, theo ViTDet (arXiv:2203.16527).

    vào : [B, 1024, 48, 48]            stride 16
    ra  : [B,  256, 192, 192]  P2      stride  4   <- VA (~6 px)
          [B,  256,  96,  96]  P3      stride  8
          [B,  256,  48,  48]  P4      stride 16   <- ICA, MCA
          [B,  256,  24,  24]  P5      stride 32

Mỗi nhánh: resample (deconv / identity / maxpool) -> conv 1x1 -> conv 3x3,
mỗi conv kèm LayerNorm theo kênh.
"""

import math
from typing import Dict, List, Sequence

import torch
import torch.nn as nn


class LayerNorm2d(nn.Module):
    """LayerNorm trên chiều kênh của tensor [B, C, H, W].

    nn.LayerNorm chuẩn hoá theo chiều cuối, không dùng trực tiếp cho
    feature map được. ViTDet dùng dạng này thay cho BatchNorm vì batch
    nhỏ (ở đây batch 8).
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


def _resample(in_ch: int, scale: float) -> nn.Sequential:
    """Dựng nhánh đổi độ phân giải theo hệ số scale.

    scale 4.0 -> phóng to 4 lần (stride 16 -> 4)
    scale 2.0 -> phóng to 2 lần
    scale 1.0 -> giữ nguyên
    scale 0.5 -> thu nhỏ 2 lần
    """
    if scale == 4.0:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2),
            LayerNorm2d(in_ch // 2),
            nn.GELU(),
            nn.ConvTranspose2d(in_ch // 2, in_ch // 4, kernel_size=2, stride=2),
        )
    if scale == 2.0:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2),
        )
    if scale == 1.0:
        return nn.Sequential()
    if scale == 0.5:
        return nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))
    raise ValueError(f"scale không hỗ trợ: {scale}")


def _resample_out_channels(in_ch: int, scale: float) -> int:
    if scale == 4.0:
        return in_ch // 4
    if scale == 2.0:
        return in_ch // 2
    return in_ch


class SimpleFeaturePyramid(nn.Module):
    """Pyramid 4 tầng dựng từ một feature map stride 16.

    Args:
        in_channels : số kênh đầu vào (1024 với Qwen visual).
        out_channels: số kênh mỗi tầng đầu ra (256 là chuẩn).
        scale_factors: hệ số đổi độ phân giải của từng tầng.
        in_stride   : stride của feature map đầu vào.
    """

    def __init__(
        self,
        in_channels: int = 1024,
        out_channels: int = 256,
        scale_factors: Sequence[float] = (4.0, 2.0, 1.0, 0.5),
        in_stride: int = 16,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale_factors = tuple(scale_factors)
        self.strides = [int(in_stride / s) for s in self.scale_factors]
        self.level_names = [f"p{int(math.log2(s))}" for s in self.strides]

        self.stages = nn.ModuleList()
        for scale in self.scale_factors:
            mid_ch = _resample_out_channels(in_channels, scale)
            self.stages.append(
                nn.Sequential(
                    _resample(in_channels, scale),
                    nn.Conv2d(mid_ch, out_channels, kernel_size=1, bias=False),
                    LayerNorm2d(out_channels),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              padding=1, bias=False),
                    LayerNorm2d(out_channels),
                )
            )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """[B, in_ch, H, W] -> list 4 tầng [B, out_ch, H*s, W*s]."""
        return [stage(x) for stage in self.stages]

    def forward_dict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Như forward nhưng trả về dict đặt tên theo stride."""
        return {name: feat for name, feat in zip(self.level_names, self.forward(x))}

    def extra_repr(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        return (
            f"in={self.in_channels}, out={self.out_channels}, "
            f"strides={self.strides}, params={n/1e6:.1f}M"
        )


# ----------------------------------------------------------------------
# Test nhanh: python src/neck.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    SIZE = 768
    BATCH = 2
    GRID = SIZE // 16

    neck = SimpleFeaturePyramid(in_channels=1024, out_channels=256)
    print(neck.extra_repr())

    x = torch.randn(BATCH, 1024, GRID, GRID)
    feats = neck(x)

    print(f"\nvào : {tuple(x.shape)}   (stride 16)")
    expect = [(BATCH, 256, GRID * 4, GRID * 4),
              (BATCH, 256, GRID * 2, GRID * 2),
              (BATCH, 256, GRID, GRID),
              (BATCH, 256, GRID // 2, GRID // 2)]

    for name, f, s, e in zip(neck.level_names, feats, neck.strides, expect):
        px_va = 6 * (16 / s)          # VA ~6 px ở ảnh 768 chiếm bao nhiêu ô
        print(f"{name}: {tuple(f.shape)}  stride {s:2d}  "
              f"VA chiếm ~{px_va:.1f} ô")
        assert tuple(f.shape) == e, f"{name} sai shape, mong đợi {e}"

    print("\nOK")
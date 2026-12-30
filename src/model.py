"""
model.py — Ghép encoder + neck + head thành mô hình GĐ1

    ảnh [B,3,768,768]
        -> QwenVisualBackbone   -> [B,1024,48,48]      stride 16
        -> SimpleFeaturePyramid -> 4 tầng [B,128,·,·]  stride 4/8/16/32
        -> FCOSHead             -> loss (train) hoặc hộp (eval)

Tách ba phần để thay từng cái độc lập: đổi head từ FCOS sang khác chỉ
cần sửa một chỗ, encoder và neck giữ nguyên.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

try:
    from .encoder import QwenVisualBackbone, DEFAULT_MODEL_PATH
    from .neck import SimpleFeaturePyramid
    from .head import FCOSHead, DEFAULT_SIZE_RANGES
except ImportError:                       # chạy trực tiếp: python src/model.py
    from encoder import QwenVisualBackbone, DEFAULT_MODEL_PATH
    from neck import SimpleFeaturePyramid
    from head import FCOSHead, DEFAULT_SIZE_RANGES


# Thứ tự PHẢI khớp classes.txt do Label Studio xuất ra: bảng chữ cái.
# Nếu lệch, mọi bảng AP in ra sẽ gắn sai tên lớp.
CLASS_NAMES = [
    "ACA-L", "ACA-R",
    "BA",
    "ICA-L", "ICA-R",
    "MCA-L", "MCA-R",
    "PCA-L", "PCA-R",
    "VA-L", "VA-R",
]


class Stage1Detector(nn.Module):
    """Mô hình phát hiện 11 động mạch nội sọ trên lát cắt 2D TOF-MRA.

    Args:
        model_path     : thư mục checkpoint Qwen3-VL.
        num_classes    : số lớp (11).
        freeze_first_n : số block encoder bị đóng băng.
        neck_channels  : số kênh mỗi tầng pyramid.
        strides        : stride các tầng.
        size_ranges    : dải cạnh hộp mỗi tầng chịu trách nhiệm.
        dtype          : kiểu dữ liệu của encoder.
        class_names    : tên lớp, nên truyền từ dataset (classes.txt).
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        num_classes: int = 11,
        freeze_first_n: int = 16,
        neck_channels: int = 128,
        strides=(4, 8, 16, 32),
        size_ranges=DEFAULT_SIZE_RANGES,
        dtype: torch.dtype = torch.bfloat16,
        class_names=None,
    ):
        super().__init__()

        self.num_classes = num_classes
        # Ưu tiên tên lớp do dataset đọc từ classes.txt; CLASS_NAMES chỉ là
        # dự phòng khi gọi model mà không có dataset.
        self.class_names = list(class_names) if class_names \
            else CLASS_NAMES[:num_classes]
        self._freeze_n = freeze_first_n

        self.encoder = QwenVisualBackbone(
            model_path=model_path,
            freeze_first_n=freeze_first_n,
            dtype=dtype,
        )

        scale_factors = tuple(self.encoder.OUT_STRIDE / s for s in strides)
        self.neck = SimpleFeaturePyramid(
            in_channels=self.encoder.HIDDEN_SIZE,
            out_channels=neck_channels,
            scale_factors=scale_factors,
            in_stride=self.encoder.OUT_STRIDE,
        )

        self.head = FCOSHead(
            in_channels=neck_channels,
            num_classes=num_classes,
            strides=tuple(strides),
            size_ranges=size_ranges,
        )

    # ------------------------------------------------------------------

    def extract_features(self, images: torch.Tensor) -> List[torch.Tensor]:
        """Ảnh -> 4 tầng pyramid.

        Neck và head chạy ở float32 cho ổn định; chỉ encoder dùng bf16.
        """
        feat = self.encoder(images)
        return self.neck(feat.float())

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        """Train (có targets) trả về dict loss; eval trả về list hộp."""
        features = self.extract_features(images)

        if targets is not None:
            return self.head.loss(features, targets)
        return self.head.predict(features)

    @torch.no_grad()
    def predict(self, images: torch.Tensor, **kwargs):
        features = self.extract_features(images)
        return self.head.predict(features, **kwargs)

    # ------------------------------------------------------------------
    # Nhóm tham số cho optimizer
    # ------------------------------------------------------------------

    def param_groups(self, lr: float = 1e-4, encoder_lr_mult: float = 0.1):
        """Chia tham số thành hai nhóm learning rate.

        Encoder đã pretrain nên cần lr nhỏ, nếu không sẽ phá hỏng biểu
        diễn đã học. Neck và head khởi tạo ngẫu nhiên nên cần lr lớn.
        """
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        rest = list(self.neck.parameters()) + list(self.head.parameters())
        return [
            {"params": enc, "lr": lr * encoder_lr_mult, "name": "encoder"},
            {"params": rest, "lr": lr, "name": "neck_head"},
        ]

    def set_encoder_frozen(self, frozen: bool) -> None:
        """Đóng băng/mở encoder — dùng cho lịch warmup.

        10 epoch đầu đóng băng hoàn toàn để neck và head ổn định trước,
        rồi mới mở 8 block cuối.
        """
        self.encoder.set_freeze(
            self.encoder.depth if frozen else self._freeze_n
        )

    def summary(self) -> str:
        def count(m, only_trainable=False):
            ps = m.parameters()
            if only_trainable:
                ps = (p for p in ps if p.requires_grad)
            return sum(p.numel() for p in ps)

        lines = [
            "Stage1Detector",
            f"  encoder : {count(self.encoder)/1e6:7.1f}M  "
            f"(trainable {count(self.encoder, True)/1e6:.1f}M)",
            f"  neck    : {count(self.neck)/1e6:7.1f}M",
            f"  head    : {count(self.head)/1e6:7.1f}M",
            f"  tổng    : {count(self)/1e6:7.1f}M  "
            f"(trainable {count(self, True)/1e6:.1f}M)",
            f"  lớp     : {', '.join(self.class_names)}",
        ]
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Test end-to-end: python src/model.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    SIZE, BATCH = 768, 2

    print("Đang dựng mô hình…")
    model = Stage1Detector(freeze_first_n=16).cuda()
    print()
    print(model.summary())

    images = torch.rand(BATCH, 3, SIZE, SIZE, device="cuda")

    # --- forward, xem shape pyramid ---
    model.eval()
    with torch.no_grad():
        feats = model.extract_features(images)
    print("\npyramid:")
    for f, s in zip(feats, model.head.strides):
        print(f"  stride {s:2d}: {tuple(f.shape)}")

    # --- loss, hộp giả cỡ mạch thật ---
    targets = [
        {
            "boxes": torch.tensor([
                [380.0, 400.0, 386.0, 406.0],    # VA  6px
                [300.0, 380.0, 320.0, 400.0],    # ICA 20px
                [384.0, 420.0, 396.0, 432.0],    # BA  12px
            ], device="cuda"),
            "labels": torch.tensor([8, 0, 10], device="cuda"),
        },
        {
            "boxes": torch.zeros((0, 4), device="cuda"),
            "labels": torch.zeros((0,), dtype=torch.long, device="cuda"),
        },
    ]

    model.train()
    torch.cuda.reset_peak_memory_stats()

    losses = model(images, targets)
    total = losses["loss_cls"] + losses["loss_box"] + losses["loss_ctr"]
    total.backward()

    print("\nloss:")
    for k, v in losses.items():
        print(f"  {k:9s} = {v.item():.4f}")
    print(f"  {'tổng':9s} = {total.item():.4f}")

    print(f"\nVRAM batch {BATCH} @ {SIZE}: "
          f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(f"ước tính batch 8      : "
          f"{torch.cuda.max_memory_allocated()/1e9*4:.1f} GB")

    # --- kiểm gradient có chảy về đúng chỗ ---
    enc_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.parameters() if p.requires_grad
    )
    neck_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.neck.parameters()
    )
    print(f"\ngradient: encoder={enc_grad}  neck={neck_grad}")
    assert enc_grad and neck_grad, "gradient không chảy tới encoder hoặc neck"

    # --- predict ---
    model.eval()
    out = model.predict(images, score_thresh=0.05)
    print(f"predict : ảnh 1 có {out[0]['boxes'].shape[0]} hộp")

    print("\nOK")
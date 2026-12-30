"""
dataset.py — Đọc dữ liệu gán nhãn từ Label Studio (định dạng YOLO)

Cấu trúc thư mục Label Studio xuất ra:
    export/
    ├── images/      *.png   ảnh gốc 384x384, xám
    ├── labels/      *.txt   mỗi dòng: class cx cy w h  (chuẩn hoá 0-1)
    ├── classes.txt          11 dòng, thứ tự quyết định class id
    └── notes.json

Dataset này:
    - ghép ảnh với nhãn theo tên file (bỏ phần mở rộng)
    - upscale 384 -> 768 (encoder cần stride 16 chia hết)
    - đổi YOLO (cx,cy,w,h) sang (x1,y1,x2,y2) tính bằng pixel
    - đọc classes.txt thay vì hardcode, nên đổi thứ tự lớp cũng không sai
    - KHÔNG lật ngang: nhãn R/L sẽ sai nếu lật mà không đổi nhãn
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# Chuẩn hoá phải khớp với lúc pretrain encoder, nếu không đầu vào lệch
# phân phối và biểu diễn kém đi. Lấy từ preprocessor_config.json của
# Qwen3-VL: mean = std = 0.5, tức đưa ảnh về [-1, 1].
IMAGE_MEAN = 0.5
IMAGE_STD = 0.5


class MRAVesselDataset(Dataset):
    """Lát cắt TOF-MRA với nhãn hộp 11 lớp mạch.

    Args:
        root        : thư mục export (chứa images/, labels/, classes.txt).
        image_size  : kích thước sau upscale, phải chia hết cho 16.
        augment     : bật augmentation (chỉ dùng cho tập train).
        file_stems  : danh sách tên file (không đuôi) để lọc; None = lấy hết.
                      Dùng để chia train/val mà không phải tách thư mục.
        keep_empty  : giữ lại ảnh không có hộp nào.
                      True thì mô hình học cả "chỗ này không có mạch".
    """

    def __init__(
        self,
        root: str,
        image_size: int = 768,
        augment: bool = False,
        file_stems: Optional[Sequence[str]] = None,
        keep_empty: bool = True,
    ):
        super().__init__()

        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.keep_empty = keep_empty

        if image_size % 16:
            raise ValueError(f"image_size phải chia hết cho 16, nhận {image_size}")

        self.img_dir = self.root / "images"
        self.lbl_dir = self.root / "labels"
        for d in (self.img_dir, self.lbl_dir):
            if not d.exists():
                raise FileNotFoundError(f"Không tìm thấy {d}")

        self.class_names = self._read_classes()
        self.num_classes = len(self.class_names)

        self.samples = self._collect(file_stems)
        if not self.samples:
            raise RuntimeError(f"Không tìm thấy cặp ảnh/nhãn nào trong {root}")

    # ------------------------------------------------------------------
    # Nạp danh sách
    # ------------------------------------------------------------------

    def _read_classes(self) -> List[str]:
        path = self.root / "classes.txt"
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy {path}")
        names = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
        return [n for n in names if n]

    def _collect(self, file_stems) -> List[Tuple[Path, Optional[Path]]]:
        """Ghép ảnh với nhãn theo tên file."""
        wanted = set(file_stems) if file_stems is not None else None
        out = []

        for img_path in sorted(self.img_dir.glob("*.png")):
            stem = img_path.stem
            if wanted is not None and stem not in wanted:
                continue

            lbl_path = self.lbl_dir / f"{stem}.txt"
            has_boxes = lbl_path.exists() and lbl_path.stat().st_size > 0

            if not has_boxes and not self.keep_empty:
                continue

            out.append((img_path, lbl_path if lbl_path.exists() else None))

        return out

    @property
    def stems(self) -> List[str]:
        return [p.stem for p, _ in self.samples]

    # ------------------------------------------------------------------
    # Đọc nhãn
    # ------------------------------------------------------------------

    def _read_label(self, path: Optional[Path], size: int):
        """YOLO txt -> (boxes [M,4] pixel x1y1x2y2, labels [M]).

        Hộp có cạnh dưới 1 pixel bị loại — chúng là lỗi gán, không phải mạch.
        """
        if path is None:
            return (torch.zeros((0, 4), dtype=torch.float32),
                    torch.zeros((0,), dtype=torch.long))

        boxes, labels = [], []
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(
                    f"{path.name} dòng {line_no}: cần 5 giá trị, có {len(parts)}"
                )

            cls = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])

            if not 0 <= cls < self.num_classes:
                raise ValueError(
                    f"{path.name} dòng {line_no}: class {cls} ngoài "
                    f"[0, {self.num_classes - 1}]"
                )

            x1 = (cx - w / 2) * size
            y1 = (cy - h / 2) * size
            x2 = (cx + w / 2) * size
            y2 = (cy + h / 2) * size

            if x2 - x1 < 1 or y2 - y1 < 1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(cls)

        if not boxes:
            return (torch.zeros((0, 4), dtype=torch.float32),
                    torch.zeros((0,), dtype=torch.long))

        return (torch.tensor(boxes, dtype=torch.float32),
                torch.tensor(labels, dtype=torch.long))

    # ------------------------------------------------------------------
    # Augmentation
    # ------------------------------------------------------------------

    def _augment(self, img: np.ndarray) -> np.ndarray:
        """Chỉ biến đổi cường độ, không động vào hình học.

        Hộp mạch chỉ 6-20 px: xoay hay dịch sẽ làm hộp phình ra khi tính
        lại từ 4 góc, sai số tương đối rất lớn. Lật ngang thì làm sai
        nhãn R/L. Nên chỉ augment cường độ.
        """
        # độ sáng
        if random.random() < 0.5:
            img = img * random.uniform(0.85, 1.15)

        # tương phản quanh giá trị trung bình
        if random.random() < 0.5:
            mean = img.mean()
            img = (img - mean) * random.uniform(0.85, 1.15) + mean

        # nhiễu Gauss nhẹ, mô phỏng khác biệt giữa các lần chụp
        if random.random() < 0.3:
            img = img + np.random.normal(0, random.uniform(0.005, 0.02),
                                         img.shape).astype(np.float32)

        return np.clip(img, 0.0, 1.0)

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, lbl_path = self.samples[idx]

        img = Image.open(img_path).convert("L")
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size,) * 2, Image.BICUBIC)

        arr = np.asarray(img, dtype=np.float32) / 255.0

        # augment trên thang [0,1] rồi mới chuẩn hoá — đổi thứ tự sẽ làm
        # các hệ số sáng/tương phản mất ý nghĩa
        if self.augment:
            arr = self._augment(arr)

        arr = (arr - IMAGE_MEAN) / IMAGE_STD          # -> [-1, 1]

        # xám -> 3 kênh: encoder pretrain trên ảnh RGB
        tensor = torch.from_numpy(arr).unsqueeze(0).repeat(3, 1, 1)

        boxes, labels = self._read_label(lbl_path, self.image_size)

        return {
            "image": tensor,
            "boxes": boxes,
            "labels": labels,
            "stem": img_path.stem,
        }

    # ------------------------------------------------------------------
    # Thống kê
    # ------------------------------------------------------------------

    def stats(self) -> str:
        """Đếm hộp theo lớp và phân bố kích thước.

        Chạy sau mỗi ca gán để phát hiện sớm lớp nào thiếu mẫu —
        VA-R và ACA-L là hai lớp yếu nhất theo thống kê nhãn bác sĩ.
        """
        per_class = [0] * self.num_classes
        sides, n_empty = [], 0

        for i in range(len(self)):
            s = self[i]
            if s["labels"].numel() == 0:
                n_empty += 1
                continue
            for c in s["labels"].tolist():
                per_class[c] += 1
            wh = s["boxes"][:, 2:] - s["boxes"][:, :2]
            sides += wh.max(dim=1)[0].tolist()

        lines = [
            f"{len(self)} ảnh, {sum(per_class)} hộp, {n_empty} ảnh không hộp",
            "",
            "hộp theo lớp:",
        ]
        for name, n in zip(self.class_names, per_class):
            bar = "#" * min(n, 40)
            flag = "  <-- thiếu" if 0 < n < 20 else ("  <-- TRỐNG" if n == 0 else "")
            lines.append(f"  {name:7s} {n:4d}  {bar}{flag}")

        if sides:
            arr = np.array(sides)
            lines += [
                "",
                f"cạnh lớn nhất của hộp (pixel, ở {self.image_size}px):",
                f"  nhỏ nhất {arr.min():6.1f}   trung vị {np.median(arr):6.1f}"
                f"   lớn nhất {arr.max():6.1f}",
                "",
                "phân bổ theo tầng pyramid:",
            ]
            for lo, hi, stride in [(0, 16, 4), (16, 32, 8),
                                   (32, 64, 16), (64, 1e9, 32)]:
                n = int(((arr >= lo) & (arr < hi)).sum())
                pct = 100 * n / len(arr)
                hi_s = "inf" if hi > 1e8 else f"{hi:.0f}"
                lines.append(
                    f"  stride {stride:2d}  cạnh [{lo:3.0f}, {hi_s:>3s})"
                    f"  {n:4d} hộp  {pct:5.1f}%"
                )

        return "\n".join(lines)


# ----------------------------------------------------------------------
# Batch
# ----------------------------------------------------------------------

def collate_fn(batch: List[Dict]) -> Tuple[torch.Tensor, List[Dict], List[str]]:
    """Gộp batch.

    Số hộp mỗi ảnh khác nhau nên không stack được — giữ dạng list,
    đúng định dạng mà FCOSHead.loss mong đợi.
    """
    images = torch.stack([b["image"] for b in batch])
    targets = [{"boxes": b["boxes"], "labels": b["labels"]} for b in batch]
    stems = [b["stem"] for b in batch]
    return images, targets, stems


def split_by_case(
    stems: Sequence[str],
    val_cases: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Chia train/val theo mã ca, không theo ảnh.

    Lát 80 và 81 của cùng một ca gần như trùng nhau (0.6 mm). Nếu chia
    ngẫu nhiên theo ảnh, val sẽ chứa ảnh gần giống ảnh trong train —
    kết quả đẹp giả. Phải chia theo bệnh nhân.

    Args:
        stems: tên file (không đuôi).
        val_cases: các chuỗi nhận dạng ca thuộc val, ví dụ ["P022"].
    """
    train, val = [], []
    for s in stems:
        if any(c in s for c in val_cases):
            val.append(s)
        else:
            train.append(s)
    return train, val


# ----------------------------------------------------------------------
# Test: python src/dataset.py <đường_dẫn_export>
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Dùng: python src/dataset.py <thư_mục_export>")
        print("Ví dụ: python src/dataset.py E:\\brian_mra\\02_anatomy_dataset\\export")
        sys.exit(1)

    root = sys.argv[1]

    ds = MRAVesselDataset(root, image_size=768, augment=False)
    print(f"lớp ({ds.num_classes}): {', '.join(ds.class_names)}\n")
    print(ds.stats())

    # kiểm một mẫu
    s = ds[0]
    print(f"\nmẫu đầu: {s['stem']}")
    print(f"  ảnh   : {tuple(s['image'].shape)}  "
          f"min={s['image'].min():.3f} max={s['image'].max():.3f}  "
          f"(mong đợi trong [-1, 1])")
    print(f"  hộp   : {tuple(s['boxes'].shape)}")
    for b, l in zip(s["boxes"].tolist(), s["labels"].tolist()):
        w, h = b[2] - b[0], b[3] - b[1]
        print(f"    {ds.class_names[l]:7s} "
              f"({b[0]:6.1f},{b[1]:6.1f})-({b[2]:6.1f},{b[3]:6.1f})  "
              f"{w:5.1f}x{h:5.1f} px")

    # kiểm batch
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=min(4, len(ds)), collate_fn=collate_fn)
    images, targets, stems = next(iter(dl))
    print(f"\nbatch: ảnh {tuple(images.shape)}, "
          f"{len(targets)} target, hộp mỗi ảnh "
          f"{[t['boxes'].shape[0] for t in targets]}")

    print("\nOK")
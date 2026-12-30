"""
eval.py — Tính mAP, chú trọng AP riêng từng lớp

mAP tổng có thể trông đẹp trong khi lớp yếu nhất vẫn hỏng: theo thống kê
nhãn bác sĩ, VA-R chỉ 8 tổn thương và ACA-L 12 — nếu hai lớp đó có AP 0.2
mà ICA và MCA có 0.9 thì mAP vẫn ~0.7. Nên luôn đọc bảng AP từng lớp.

Dùng mAP@0.5 làm chỉ số chính thay vì mAP@0.5:0.95: hộp mạch chỉ 6-20 px,
lệch một pixel đã làm IoU tụt mạnh, nên ngưỡng khắt khe không phản ánh
đúng khả năng định vị.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU giữa [N,4] và [M,4], định dạng (x1,y1,x2,y2) -> [N,M]."""
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]))

    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)

    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    return inter / (area_a[:, None] + area_b[None] - inter).clamp(min=1e-7)


def _ap_from_pr(recall: np.ndarray, precision: np.ndarray) -> float:
    """Diện tích dưới đường precision-recall, kiểu interpolation của COCO."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    # làm precision đơn điệu giảm
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


class DetectionEvaluator:
    """Gom dự đoán và nhãn, tính AP từng lớp.

    Args:
        num_classes: số lớp.
        class_names: tên lớp, để in bảng.
        iou_thresh : ngưỡng IoU coi là đúng.
    """

    def __init__(
        self,
        num_classes: int,
        class_names: Optional[Sequence[str]] = None,
        iou_thresh: float = 0.5,
    ):
        self.num_classes = num_classes
        self.class_names = list(class_names) if class_names else \
            [str(i) for i in range(num_classes)]
        self.iou_thresh = iou_thresh
        self.reset()

    def reset(self) -> None:
        # mỗi lớp: list (score, is_true_positive) qua toàn bộ ảnh
        self._records = defaultdict(list)
        # mỗi lớp: tổng số hộp thật
        self._n_gt = defaultdict(int)

    # ------------------------------------------------------------------

    @torch.no_grad()
    def update(
        self,
        preds: List[Dict[str, torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
    ) -> None:
        """Thêm kết quả một batch.

        Args:
            preds  : list {"boxes","scores","labels"} — đầu ra của model.predict.
            targets: list {"boxes","labels"} — nhãn thật.
        """
        for pred, tgt in zip(preds, targets):
            p_boxes = pred["boxes"].detach().cpu()
            p_scores = pred["scores"].detach().cpu()
            p_labels = pred["labels"].detach().cpu()

            t_boxes = tgt["boxes"].detach().cpu()
            t_labels = tgt["labels"].detach().cpu()

            for c in range(self.num_classes):
                gt_c = t_boxes[t_labels == c]
                self._n_gt[c] += gt_c.shape[0]

                mask = p_labels == c
                if not mask.any():
                    continue

                pb = p_boxes[mask]
                ps = p_scores[mask]

                # xét theo thứ tự điểm giảm dần: hộp điểm cao được ưu tiên
                order = ps.argsort(descending=True)
                pb, ps = pb[order], ps[order]

                matched = torch.zeros(gt_c.shape[0], dtype=torch.bool)

                if gt_c.shape[0] == 0:
                    # mọi dự đoán đều là dương giả
                    self._records[c] += [(float(s), 0) for s in ps]
                    continue

                ious = box_iou(pb, gt_c)
                for i in range(pb.shape[0]):
                    iou_i = ious[i].clone()
                    iou_i[matched] = -1          # hộp thật đã bị gán rồi
                    best, j = iou_i.max(dim=0)

                    if best >= self.iou_thresh:
                        matched[j] = True
                        self._records[c].append((float(ps[i]), 1))
                    else:
                        self._records[c].append((float(ps[i]), 0))

    # ------------------------------------------------------------------

    def compute(self) -> Dict[str, float]:
        """Trả về {"mAP": ..., "AP/<tên lớp>": ...}.

        Lớp không có hộp thật nào bị bỏ khỏi mAP — tính AP cho lớp vắng
        mặt sẽ kéo mAP xuống một cách vô nghĩa.
        """
        out, aps = {}, []

        for c in range(self.num_classes):
            name = self.class_names[c]
            n_gt = self._n_gt[c]

            if n_gt == 0:
                out[f"AP/{name}"] = float("nan")
                continue

            recs = self._records[c]
            if not recs:
                out[f"AP/{name}"] = 0.0
                aps.append(0.0)
                continue

            recs.sort(key=lambda x: -x[0])
            tp = np.array([r[1] for r in recs], dtype=np.float64)
            fp = 1.0 - tp

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)

            recall = tp_cum / n_gt
            precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

            ap = _ap_from_pr(recall, precision)
            out[f"AP/{name}"] = ap
            aps.append(ap)

        out["mAP"] = float(np.mean(aps)) if aps else 0.0
        return out

    # ------------------------------------------------------------------

    def report(self) -> str:
        """Bảng AP từng lớp, kèm số hộp thật để thấy lớp nào thiếu mẫu."""
        res = self.compute()

        lines = [
            f"mAP@{self.iou_thresh:.2f} = {res['mAP']:.4f}",
            "",
            f"{'lớp':<8} {'AP':>7} {'#gt':>5} {'#dự đoán':>9}",
            "-" * 34,
        ]

        rows = []
        for c in range(self.num_classes):
            name = self.class_names[c]
            ap = res[f"AP/{name}"]
            rows.append((ap, name, self._n_gt[c], len(self._records[c])))

        # xếp AP tăng dần: lớp tệ nhất lên đầu, đó là chỗ cần nhìn
        for ap, name, n_gt, n_pred in sorted(
            rows, key=lambda r: (np.isnan(r[0]), r[0])
        ):
            ap_s = "   —  " if np.isnan(ap) else f"{ap:6.4f}"
            flag = ""
            if not np.isnan(ap):
                if ap < 0.3:
                    flag = "  <-- kém"
                elif n_gt < 20:
                    flag = "  <-- ít mẫu"
            lines.append(f"{name:<8} {ap_s:>7} {n_gt:>5} {n_pred:>9}{flag}")

        lines += ["", "— = lớp không xuất hiện trong tập đánh giá"]
        return "\n".join(lines)


# ----------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model,
    dataloader,
    device: str = "cuda",
    score_thresh: float = 0.05,
    iou_thresh: float = 0.5,
) -> DetectionEvaluator:
    """Chạy model trên dataloader, trả về evaluator đã gom kết quả."""
    model.eval()
    ev = DetectionEvaluator(
        num_classes=model.num_classes,
        class_names=model.class_names,
        iou_thresh=iou_thresh,
    )

    for images, targets, _ in dataloader:
        images = images.to(device)
        preds = model.predict(images, score_thresh=score_thresh)
        ev.update(preds, targets)

    return ev


# ----------------------------------------------------------------------
# Test: python src/eval.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    names = ["ACA-L", "ACA-R", "BA"]
    ev = DetectionEvaluator(num_classes=3, class_names=names)

    # ảnh 1: dự đoán hoàn hảo cho lớp 0, lệch nhẹ cho lớp 1
    preds = [{
        "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0],     # khớp hẳn
                               [50.0, 50.0, 71.0, 71.0]]),   # IoU ~0.81
        "scores": torch.tensor([0.9, 0.8]),
        "labels": torch.tensor([0, 1]),
    }]
    targets = [{
        "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0],
                               [50.0, 50.0, 70.0, 70.0]]),
        "labels": torch.tensor([0, 1]),
    }]
    ev.update(preds, targets)

    # ảnh 2: lớp 2 có hộp thật nhưng model không tìm ra
    ev.update(
        [{"boxes": torch.zeros((0, 4)),
          "scores": torch.zeros((0,)),
          "labels": torch.zeros((0,), dtype=torch.long)}],
        [{"boxes": torch.tensor([[5.0, 5.0, 15.0, 15.0]]),
          "labels": torch.tensor([2])}],
    )

    print(ev.report())

    res = ev.compute()
    assert res["AP/ACA-L"] == 1.0, "lớp khớp hẳn phải có AP = 1"
    assert res["AP/BA"] == 0.0, "lớp không phát hiện được phải có AP = 0"
    print("\nOK")
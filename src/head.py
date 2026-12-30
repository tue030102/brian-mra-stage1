"""
head.py — FCOS head cho 11 lớp mạch máu

FCOS là detector anchor-free: mỗi điểm trên feature map dự đoán trực tiếp
khoảng cách tới 4 cạnh hộp, thay vì tinh chỉnh anchor có sẵn. Chọn FCOS vì
hội tụ nhanh với dữ liệu ít và không phải chỉnh kích thước anchor cho
mạch máu — vốn nhỏ hơn vật thể trong COCO rất nhiều.

Ba nhánh đầu ra mỗi điểm:
    classification : 11 điểm số, một cho mỗi lớp
    regression     : 4 số (l, t, r, b) — khoảng cách tới 4 cạnh
    centerness     : 1 số — điểm này gần tâm vật tới đâu

Dải kích thước gán cho từng tầng được chỉnh riêng cho bài toán này:
mạch nhỏ nhất (VA hẹp, ~3-6 px) rơi vào tầng stride 4.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms


INF = 1e8

# Dải cạnh hộp (pixel) mà mỗi tầng chịu trách nhiệm.
# COCO dùng [64,128,256,512] cho stride [8,16,32,64,128]; mạch máu nhỏ
# hơn nhiều nên dải phải kéo xuống.
DEFAULT_SIZE_RANGES = (
    (-1, 16),      # stride 4   <- VA (3-6 px), mạch nhỏ
    (16, 32),      # stride 8
    (32, 64),      # stride 16  <- ICA, MCA
    (64, INF),     # stride 32
)


class Scale(nn.Module):
    """Hệ số nhân học được, một cho mỗi tầng pyramid.

    Các tầng có stride khác nhau nên thang khoảng cách khác nhau. Dùng
    chung tower cho mọi tầng (ít tham số, học tốt hơn với dữ liệu ít)
    nhưng cho mỗi tầng một hệ số riêng để bù chênh lệch đó.
    """

    def __init__(self, init_value: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def _make_tower(in_ch: int, n_conv: int, n_groups: int = 32) -> nn.Sequential:
    """Chồng n_conv khối Conv3x3 + GroupNorm + ReLU."""
    layers = []
    for _ in range(n_conv):
        layers += [
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(n_groups, in_ch),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------
# Hàm loss
# ----------------------------------------------------------------------

def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal loss — hạ trọng số các mẫu dễ.

    Cần vì mạch chiếm chưa tới 1% diện tích ảnh: nếu dùng BCE thường,
    hàng trăm nghìn điểm nền sẽ át hết vài trăm điểm có mạch.
    """
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.sum()


def giou_loss(pred_ltrb: torch.Tensor, target_ltrb: torch.Tensor,
              weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """GIoU loss trên dạng (l, t, r, b).

    Dùng GIoU thay L1 vì hộp mạch rất nhỏ: sai một pixel trên hộp 4 px
    nghiêm trọng hơn nhiều so với trên hộp 100 px, và L1 không phản ánh
    được điều đó.
    """
    pl, pt, pr, pb = pred_ltrb.unbind(-1)
    tl, tt, tr, tb = target_ltrb.unbind(-1)

    area_p = (pl + pr) * (pt + pb)
    area_t = (tl + tr) * (tt + tb)

    w_i = torch.min(pl, tl) + torch.min(pr, tr)
    h_i = torch.min(pt, tt) + torch.min(pb, tb)
    inter = w_i.clamp(min=0) * h_i.clamp(min=0)

    w_c = torch.max(pl, tl) + torch.max(pr, tr)
    h_c = torch.max(pt, tt) + torch.max(pb, tb)
    area_c = w_c * h_c

    union = area_p + area_t - inter
    iou = inter / union.clamp(min=1e-7)
    giou = iou - (area_c - union) / area_c.clamp(min=1e-7)

    loss = 1 - giou
    if weight is not None:
        loss = loss * weight
        return loss.sum() / weight.sum().clamp(min=1e-6)
    return loss.mean()


def compute_centerness(ltrb: torch.Tensor) -> torch.Tensor:
    """Điểm centerness: 1 ở tâm hộp, giảm dần ra biên.

    Dùng để hạ điểm những dự đoán xuất phát từ điểm lệch tâm — chúng
    thường cho hộp kém chính xác.
    """
    left_right = ltrb[:, [0, 2]]
    top_bottom = ltrb[:, [1, 3]]
    ctr = (
        (left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0].clamp(min=1e-7))
        * (top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0].clamp(min=1e-7))
    )
    return torch.sqrt(ctr.clamp(min=0))


# ----------------------------------------------------------------------
# Head
# ----------------------------------------------------------------------

class FCOSHead(nn.Module):
    """FCOS head dùng chung cho mọi tầng pyramid.

    Args:
        in_channels  : số kênh mỗi tầng từ neck (256).
        num_classes  : số lớp (11).
        strides      : stride của từng tầng.
        size_ranges  : dải cạnh hộp mỗi tầng chịu trách nhiệm.
        n_conv       : số conv trong mỗi tower.
        center_sample_radius: bán kính lấy mẫu quanh tâm, theo đơn vị stride.
            Chỉ các điểm nằm trong bán kính này mới được coi là dương —
            giúp loại các điểm ở góc hộp vốn thường nằm trên nền.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 11,
        strides: Tuple[int, ...] = (4, 8, 16, 32),
        size_ranges: Tuple[Tuple[float, float], ...] = DEFAULT_SIZE_RANGES,
        n_conv: int = 4,
        center_sample_radius: float = 1.5,
        prior_prob: float = 0.01,
    ):
        super().__init__()

        assert len(strides) == len(size_ranges), \
            "strides và size_ranges phải cùng độ dài"

        self.num_classes = num_classes
        self.strides = strides
        self.size_ranges = size_ranges
        self.center_sample_radius = center_sample_radius

        self.cls_tower = _make_tower(in_channels, n_conv)
        self.reg_tower = _make_tower(in_channels, n_conv)

        self.cls_logits = nn.Conv2d(in_channels, num_classes, 3, padding=1)
        self.bbox_pred = nn.Conv2d(in_channels, 4, 3, padding=1)
        self.centerness = nn.Conv2d(in_channels, 1, 3, padding=1)

        self.scales = nn.ModuleList([Scale(1.0) for _ in strides])

        self._init_weights(prior_prob)

    def _init_weights(self, prior_prob: float) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # Khởi tạo bias lớp sao cho xác suất dương ban đầu rất thấp.
        # Không làm vậy thì vài epoch đầu loss nền sẽ áp đảo.
        bias = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias)

    # ------------------------------------------------------------------

    def forward(self, features: List[torch.Tensor]):
        """Chạy head trên từng tầng.

        Returns:
            cls_scores : list [B, num_classes, Hi, Wi]
            bbox_preds : list [B, 4, Hi, Wi]   đơn vị pixel, đã nhân stride
            centerness : list [B, 1, Hi, Wi]
        """
        cls_scores, bbox_preds, centernesses = [], [], []

        for feat, scale, stride in zip(features, self.scales, self.strides):
            cls_feat = self.cls_tower(feat)
            reg_feat = self.reg_tower(feat)

            cls_scores.append(self.cls_logits(cls_feat))
            centernesses.append(self.centerness(reg_feat))

            # ReLU để l,t,r,b luôn dương; nhân stride để ra đơn vị pixel
            reg = scale(self.bbox_pred(reg_feat).float())
            bbox_preds.append(F.relu(reg) * stride)

        return cls_scores, bbox_preds, centernesses

    # ------------------------------------------------------------------
    # Toạ độ điểm
    # ------------------------------------------------------------------

    @staticmethod
    def _points_single(h: int, w: int, stride: int,
                       device, dtype=torch.float32) -> torch.Tensor:
        """Toạ độ tâm mỗi ô của một tầng, theo pixel ảnh gốc."""
        ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride
        xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    def get_points(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        return [
            self._points_single(f.shape[-2], f.shape[-1], s, f.device)
            for f, s in zip(features, self.strides)
        ]

    # ------------------------------------------------------------------
    # Gán nhãn
    # ------------------------------------------------------------------

    def assign_targets(
        self,
        points_per_level: List[torch.Tensor],
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gán nhãn cho mọi điểm của một ảnh.

        Args:
            points_per_level: list [Ni, 2] toạ độ tâm ô từng tầng.
            gt_boxes : [M, 4] dạng (x1, y1, x2, y2), pixel.
            gt_labels: [M] chỉ số lớp 0..num_classes-1.

        Returns:
            labels : [N_total]  chỉ số lớp, hoặc num_classes nếu là nền.
            ltrb   : [N_total, 4] khoảng cách tới 4 cạnh của hộp được gán.
        """
        points = torch.cat(points_per_level, dim=0)
        n_points = points.shape[0]
        device = points.device

        if gt_boxes.numel() == 0:
            return (
                torch.full((n_points,), self.num_classes,
                           dtype=torch.long, device=device),
                torch.zeros((n_points, 4), dtype=torch.float32, device=device),
            )

        # ltrb của mọi điểm với mọi hộp: [N, M, 4]
        xs = points[:, 0:1]
        ys = points[:, 1:2]
        l = xs - gt_boxes[:, 0][None]
        t = ys - gt_boxes[:, 1][None]
        r = gt_boxes[:, 2][None] - xs
        b = gt_boxes[:, 3][None] - ys
        ltrb = torch.stack([l, t, r, b], dim=-1)

        # điều kiện 1: điểm nằm trong hộp
        inside = ltrb.min(dim=-1)[0] > 0

        # điều kiện 2: điểm nằm gần tâm hộp (center sampling)
        if self.center_sample_radius > 0:
            cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
            cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2

            radius = torch.cat([
                torch.full((p.shape[0],), s * self.center_sample_radius,
                           device=device)
                for p, s in zip(points_per_level, self.strides)
            ])[:, None]

            near = (
                (xs - cx[None]).abs() < radius
            ) & (
                (ys - cy[None]).abs() < radius
            )
            inside = inside & near

        # điều kiện 3: cạnh lớn nhất của hộp rơi vào dải của tầng
        max_side = ltrb.max(dim=-1)[0]
        lo = torch.cat([
            torch.full((p.shape[0],), float(rng[0]), device=device)
            for p, rng in zip(points_per_level, self.size_ranges)
        ])[:, None]
        hi = torch.cat([
            torch.full((p.shape[0],), float(rng[1]), device=device)
            for p, rng in zip(points_per_level, self.size_ranges)
        ])[:, None]
        in_range = (max_side >= lo) & (max_side <= hi)

        valid = inside & in_range

        # một điểm rơi vào nhiều hộp thì chọn hộp nhỏ nhất
        areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        areas = areas[None].expand(n_points, -1).clone()
        areas[~valid] = INF

        min_area, matched = areas.min(dim=1)

        labels = gt_labels[matched]
        labels[min_area >= INF] = self.num_classes      # nền

        matched_ltrb = ltrb[torch.arange(n_points, device=device), matched]
        matched_ltrb[min_area >= INF] = 0

        return labels, matched_ltrb

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def loss(
        self,
        features: List[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Tính loss cho một batch.

        Args:
            features: list tầng từ neck.
            targets : list độ dài B, mỗi phần tử {"boxes": [M,4], "labels": [M]}.
        """
        cls_scores, bbox_preds, centernesses = self.forward(features)
        points = self.get_points(features)
        B = cls_scores[0].shape[0]

        # gộp mọi tầng: [B, N_total, C]
        flat_cls = torch.cat(
            [s.permute(0, 2, 3, 1).reshape(B, -1, self.num_classes)
             for s in cls_scores], dim=1).float()
        flat_reg = torch.cat(
            [p.permute(0, 2, 3, 1).reshape(B, -1, 4) for p in bbox_preds],
            dim=1).float()
        flat_ctr = torch.cat(
            [c.permute(0, 2, 3, 1).reshape(B, -1) for c in centernesses],
            dim=1).float()

        all_labels, all_ltrb = [], []
        for tgt in targets:
            lb, lt = self.assign_targets(points, tgt["boxes"], tgt["labels"])
            all_labels.append(lb)
            all_ltrb.append(lt)
        labels = torch.stack(all_labels)            # [B, N]
        ltrb_t = torch.stack(all_ltrb)              # [B, N, 4]

        pos = labels < self.num_classes
        n_pos = pos.sum().clamp(min=1).float()

        # --- classification ---
        onehot = torch.zeros_like(flat_cls)
        if pos.any():
            onehot[pos, labels[pos]] = 1.0
        loss_cls = sigmoid_focal_loss(flat_cls, onehot) / n_pos

        # --- regression + centerness ---
        if pos.any():
            ctr_t = compute_centerness(ltrb_t[pos])
            loss_box = giou_loss(flat_reg[pos], ltrb_t[pos], weight=ctr_t)
            loss_ctr = F.binary_cross_entropy_with_logits(
                flat_ctr[pos], ctr_t, reduction="mean")
        else:
            loss_box = flat_reg.sum() * 0
            loss_ctr = flat_ctr.sum() * 0

        return {
            "loss_cls": loss_cls,
            "loss_box": loss_box,
            "loss_ctr": loss_ctr,
            "num_pos": n_pos.detach(),
        }

    # ------------------------------------------------------------------
    # Suy luận
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        features: List[torch.Tensor],
        score_thresh: float = 0.05,
        nms_thresh: float = 0.5,
        topk_per_level: int = 1000,
        max_detections: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        """Sinh hộp cuối cùng.

        Returns:
            list độ dài B, mỗi phần tử {"boxes": [K,4], "scores": [K],
            "labels": [K]}.
        """
        cls_scores, bbox_preds, centernesses = self.forward(features)
        points = self.get_points(features)
        B = cls_scores[0].shape[0]

        results = []
        for b in range(B):
            boxes_all, scores_all, labels_all = [], [], []

            for cls_s, reg_p, ctr_s, pts in zip(
                cls_scores, bbox_preds, centernesses, points
            ):
                C = self.num_classes
                score = cls_s[b].permute(1, 2, 0).reshape(-1, C).float().sigmoid()
                ctr = ctr_s[b].reshape(-1).float().sigmoid()
                reg = reg_p[b].permute(1, 2, 0).reshape(-1, 4).float()

                # điểm cuối = điểm lớp * centerness
                score = score * ctr[:, None]

                keep = score > score_thresh
                if not keep.any():
                    continue

                idx_pt, idx_cls = keep.nonzero(as_tuple=True)
                sc = score[idx_pt, idx_cls]

                if sc.numel() > topk_per_level:
                    sc, order = sc.topk(topk_per_level)
                    idx_pt, idx_cls = idx_pt[order], idx_cls[order]

                p = pts[idx_pt]
                d = reg[idx_pt]
                boxes = torch.stack([
                    p[:, 0] - d[:, 0],
                    p[:, 1] - d[:, 1],
                    p[:, 0] + d[:, 2],
                    p[:, 1] + d[:, 3],
                ], dim=-1)

                boxes_all.append(boxes)
                scores_all.append(sc)
                labels_all.append(idx_cls)

            if not boxes_all:
                results.append({
                    "boxes": torch.zeros((0, 4), device=cls_scores[0].device),
                    "scores": torch.zeros((0,), device=cls_scores[0].device),
                    "labels": torch.zeros((0,), dtype=torch.long,
                                          device=cls_scores[0].device),
                })
                continue

            boxes = torch.cat(boxes_all)
            scores = torch.cat(scores_all)
            labels = torch.cat(labels_all)

            # NMS riêng từng lớp: ICA-R và MCA-R chồng nhau là bình thường,
            # không được triệt tiêu lẫn nhau
            keep = batched_nms(boxes, scores, labels, nms_thresh)
            keep = keep[:max_detections]

            results.append({
                "boxes": boxes[keep],
                "scores": scores[keep],
                "labels": labels[keep],
            })

        return results

    def extra_repr(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        return (f"classes={self.num_classes}, strides={self.strides}, "
                f"params={n/1e6:.1f}M")


# ----------------------------------------------------------------------
# Test nhanh: python src/head.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)

    SIZE, BATCH, GRID = 768, 2, 48
    head = FCOSHead(in_channels=256, num_classes=11)
    print(head.extra_repr())

    feats = [
        torch.randn(BATCH, 256, GRID * 4, GRID * 4),
        torch.randn(BATCH, 256, GRID * 2, GRID * 2),
        torch.randn(BATCH, 256, GRID, GRID),
        torch.randn(BATCH, 256, GRID // 2, GRID // 2),
    ]

    # --- forward ---
    cls_s, reg_p, ctr_s = head(feats)
    print("\nforward:")
    for i, (c, r, k) in enumerate(zip(cls_s, reg_p, ctr_s)):
        print(f"  tầng {i}: cls {tuple(c.shape)}  reg {tuple(r.shape)}  "
              f"ctr {tuple(k.shape)}")

    n_points = sum(f.shape[-1] * f.shape[-2] for f in feats)
    print(f"  tổng điểm: {n_points:,}")

    # --- loss với hộp giả, cỡ giống mạch thật ---
    targets = [
        {   # ảnh 1: VA nhỏ (6px) + ICA (20px) + BA (12px)
            "boxes": torch.tensor([
                [380.0, 400.0, 386.0, 406.0],
                [300.0, 380.0, 320.0, 400.0],
                [384.0, 420.0, 396.0, 432.0],
            ]),
            "labels": torch.tensor([8, 0, 10]),
        },
        {   # ảnh 2: không có mạch nào
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.long),
        },
    ]

    losses = head.loss(feats, targets)
    print("\nloss:")
    for k, v in losses.items():
        print(f"  {k:9s} = {v.item():.4f}")

    assert torch.isfinite(losses["loss_cls"]), "loss_cls không hữu hạn"
    assert losses["num_pos"] > 0, "không điểm dương nào được gán"

    # --- kiểm gán nhãn theo tầng ---
    pts = head.get_points(feats)
    lb, _ = head.assign_targets(pts, targets[0]["boxes"], targets[0]["labels"])
    sizes = [p.shape[0] for p in pts]
    print("\nđiểm dương theo tầng:")
    off = 0
    for i, (n, s) in enumerate(zip(sizes, head.strides)):
        n_pos = (lb[off:off + n] < 11).sum().item()
        print(f"  stride {s:2d}: {n_pos:3d} điểm")
        off += n

    # --- predict ---
    head.eval()
    out = head.predict(feats, score_thresh=0.0)
    print(f"\npredict: ảnh 1 có {out[0]['boxes'].shape[0]} hộp")

    print("\nOK")
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
danh_gia.py — Đánh giá một checkpoint đã có, không huấn luyện lại.

eval.py là thư viện, không chạy độc lập được. File này dựng lại model và
dataloader đúng như train.py làm, nạp checkpoint, rồi gọi hàm đánh giá.

Chạy:
    # toàn bộ dữ liệu làm tập đánh giá (dùng cho thí nghiệm A2)
    python src\\danh_gia.py ^
        --data E:\\brian_mra\\02_anatomy_dataset\\Exports\\femh_cow9_train_v2 ^
        --ckpt checkpoints\\A2_topbrain_full\\last.pt --theo-ca

    # chỉ một ca giữ ra (dùng cho thí nghiệm B, C)
    python src\\danh_gia.py --data ... --ckpt checkpoints\\B_femh_noP021\\last.pt ^
        --cases P021

Mọi tham số kiến trúc đều đọc từ chính checkpoint, nên không thể dựng
nhầm model so với lúc huấn luyện.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from .dataset import MRAVesselDataset, collate_fn, split_by_case
    from .model import Stage1Detector
    from .eval import DetectionEvaluator
except ImportError:
    from dataset import MRAVesselDataset, collate_fn, split_by_case
    from model import Stage1Detector
    from eval import DetectionEvaluator


def gach(k="-", r=70):
    return k * r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục dữ liệu cần đánh giá")
    ap.add_argument("--ckpt", required=True, help="đường dẫn tới last.pt")
    ap.add_argument("--cases", nargs="*", default=None,
                    help="chỉ đánh giá các ca này; bỏ trống là đánh giá tất cả")
    ap.add_argument("--theo-ca", action="store_true",
                    help="in thêm bảng mAP riêng từng ca")
    ap.add_argument("--size", type=int, default=None,
                    help="ghi đè kích thước ảnh; mặc định lấy từ checkpoint")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score-thresh", type=float, default=0.05)
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    ap.add_argument("--model-path", default=None, help="checkpoint Qwen3-VL")
    args = ap.parse_args()

    # ------------------------------------------------------------- nạp ckpt
    p_ckpt = Path(args.ckpt)
    if not p_ckpt.is_file():
        print("Không thấy checkpoint: %s" % p_ckpt)
        return 1

    print(gach("="))
    print("ĐÁNH GIÁ CHECKPOINT")
    print(gach("="))
    print("checkpoint : %s" % p_ckpt.resolve())
    print("dữ liệu    : %s" % Path(args.data).resolve())

    ckpt = torch.load(p_ckpt, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        ck_args = ckpt.get("args", {}) or {}
        ck_names = ckpt.get("class_names")
    else:
        state = ckpt
        ck_args, ck_names = {}, None

    size = args.size or ck_args.get("size", 768)
    neck = ck_args.get("neck_channels", 128)
    freeze = ck_args.get("freeze", 16)
    model_path = args.model_path or ck_args.get("model_path")

    if ckpt.get("epoch") is not None:
        print("huấn luyện : epoch %s, bước %s"
              % (ckpt.get("epoch"), ckpt.get("step", "?")))
    if ck_args.get("data"):
        print("train trên : %s" % ck_args["data"])
    print("kiến trúc  : size %s, neck %s, freeze %s" % (size, neck, freeze))

    # ------------------------------------------------------------- dữ liệu
    probe = MRAVesselDataset(args.data, image_size=size)
    moi_stem = list(probe.stems)

    if args.cases:
        _, stems = split_by_case(moi_stem, args.cases)
        if not stems:
            print()
            print("Không ảnh nào khớp --cases %s" % args.cases)
            print("Ví dụ tên file: %s" % moi_stem[:3])
            return 1
    else:
        stems = moi_stem

    ds = MRAVesselDataset(args.data, image_size=size,
                          augment=False, file_stems=stems)

    print("số ảnh     : %d" % len(ds))
    if len(ds) < 10:
        print()
        print("CẢNH BÁO: tập đánh giá chỉ có %d ảnh. Với ít hộp như vậy AP"
              % len(ds))
        print("           chỉ nhận giá trị 0 hoặc 1, con số mAP không có nghĩa.")

    # ------------------------------------------- đối chiếu thứ tự tên lớp
    ds_names = list(ds.class_names)
    if ck_names and list(ck_names) != ds_names:
        print()
        print("DỪNG: thứ tự lớp của checkpoint khác thứ tự lớp của dữ liệu.")
        print("   checkpoint: %s" % ", ".join(ck_names))
        print("   dữ liệu   : %s" % ", ".join(ds_names))
        print("Đánh giá tiếp sẽ cho số hoàn toàn sai vì lớp bị lệch nhau.")
        return 1
    print("lớp        : %s" % ", ".join(ds_names))

    # ------------------------------------------------------------- model
    kwargs = dict(num_classes=ds.num_classes,
                  freeze_first_n=freeze,
                  neck_channels=neck)
    if model_path:
        kwargs["model_path"] = model_path

    model = Stage1Detector(**kwargs)
    thieu, thua = model.load_state_dict(state, strict=False)
    if thieu:
        print()
        print("CẢNH BÁO: checkpoint thiếu %d tham số, ví dụ: %s"
              % (len(thieu), ", ".join(list(thieu)[:3])))
    if thua:
        print("CẢNH BÁO: checkpoint thừa %d tham số, ví dụ: %s"
              % (len(thua), ", ".join(list(thua)[:3])))

    model.class_names = ds_names
    model.to(args.device)
    model.eval()

    # ------------------------------------------------------------- chạy
    def ma_ca(stem):
        return stem.split("_")[0]

    nhom = defaultdict(list)
    for s in stems:
        nhom[ma_ca(s)].append(s)

    ev_tong = DetectionEvaluator(num_classes=ds.num_classes,
                                 class_names=ds_names,
                                 iou_thresh=args.iou_thresh)
    ev_ca = {}

    print()
    print(gach())
    print("Đang chạy trên %d ca: %s" % (len(nhom), ", ".join(sorted(nhom))))
    print(gach())

    with torch.no_grad():
        for ca in sorted(nhom):
            ds_ca = MRAVesselDataset(args.data, image_size=size,
                                     augment=False, file_stems=nhom[ca])
            dl = DataLoader(ds_ca, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, collate_fn=collate_fn,
                            pin_memory=True)
            ev = DetectionEvaluator(num_classes=ds.num_classes,
                                    class_names=ds_names,
                                    iou_thresh=args.iou_thresh)
            for images, targets, _ in dl:
                images = images.to(args.device, non_blocking=True)
                preds = model.predict(images, score_thresh=args.score_thresh)
                ev.update(preds, targets)
                ev_tong.update(preds, targets)
            ev_ca[ca] = ev
            print("   %-10s %4d ảnh   mAP %.4f"
                  % (ca, len(ds_ca), ev.compute()["mAP"]))

    # ------------------------------------------------------------- in
    print()
    print(gach("="))
    print("KẾT QUẢ CHUNG TRÊN TOÀN BỘ %d ẢNH" % len(ds))
    print(gach("="))
    print(ev_tong.report())

    if args.theo_ca and len(nhom) > 1:
        print()
        print(gach("="))
        print("mAP RIÊNG TỪNG CA")
        print(gach("="))
        cac_ca = sorted(ev_ca)
        gia_tri = {c: ev_ca[c].compute()["mAP"] for c in cac_ca}
        for c in cac_ca:
            print("   %-10s %.4f" % (c, gia_tri[c]))
        v = list(gia_tri.values())
        print()
        print("   trung bình %.4f   thấp nhất %.4f (%s)   cao nhất %.4f (%s)"
              % (sum(v) / len(v),
                 min(v), min(gia_tri, key=lambda c: gia_tri[c]),
                 max(v), max(gia_tri, key=lambda c: gia_tri[c])))
        print()
        print("   Khoảng dao động giữa các ca là %.4f mAP." % (max(v) - min(v)))
        print("   Chênh lệch giữa hai thí nghiệm nhỏ hơn khoảng này thì chưa")
        print("   kết luận được bên nào hơn.")

        print()
        print(gach("="))
        print("AP TỪNG LỚP, TỪNG CA")
        print(gach("="))
        dong = "%-10s" % "lớp"
        for c in cac_ca:
            dong += "%9s" % c
        print(dong)
        print(gach("-", 10 + 9 * len(cac_ca)))
        for ten in ds_names:
            dong = "%-10s" % ten
            for c in cac_ca:
                ap = ev_ca[c].compute().get("AP/%s" % ten)
                dong += "%9s" % ("  —  " if ap is None or ap != ap
                                 else "%.3f" % ap)
            print(dong)
        print()
        print("— = lớp không có hộp thật nào ở ca đó")

    print()
    print(gach("="))
    return 0


if __name__ == "__main__":
    sys.exit(main())
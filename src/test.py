"""
test.py — Đánh giá một checkpoint trên MỘT bộ dữ liệu BẤT KỲ

train.py chỉ đánh giá trên tập val tách ra từ chính bộ đang train. Thí
nghiệm A thì train trên TopBrain và phải test trên FEMH — hai thư mục
khác nhau, nên cần script riêng.

Dùng last.pt chứ không dùng best.pt. best.pt được chọn bằng tập val;
với 3 ca FEMH thì val trùng test, nên chọn theo nó là rò rỉ và làm B, C
đẹp giả trong khi A thì không. last.pt không bị vậy.

Chạy:
    # A: model train trên TopBrain, test trên FEMH, tách theo ca
    python src/test.py --ckpt runs/A/last.pt \\
        --data ...\\Exports\\femh_cow9 --per-case

    # A: cùng model đó, test trên 5 ca TopBrain giữ riêng (trong miền)
    python src/test.py --ckpt runs/A/last.pt \\
        --data ...\\Exports\\topbrain_cow9 --cases TB023 TB024 TB025 TB026 TB027
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from .dataset import MRAVesselDataset, collate_fn
    from .model import Stage1Detector
    from .eval import evaluate
except ImportError:
    from dataset import MRAVesselDataset, collate_fn
    from model import Stage1Detector
    from eval import evaluate


def case_of(stem: str) -> str:
    """'019342a4-P021_021' -> 'P021';  'TB001_124' -> 'TB001'."""
    m = re.search(r"([A-Za-z]+\d+)_\d+$", stem)
    return m.group(1) if m else "?"


def load_model(ckpt_path: Path, device: str, num_classes: int):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved = ck.get("args", {})

    names = ck.get("class_names")
    if names and len(names) != num_classes:
        sys.exit(
            f"Checkpoint có {len(names)} lớp ({', '.join(names)}) nhưng bộ "
            f"dữ liệu có {num_classes}. Hai bên phải cùng classes.txt."
        )

    kwargs = dict(
        num_classes=num_classes,
        freeze_first_n=saved.get("freeze", 16),
        neck_channels=saved.get("neck_channels", 128),
    )
    if saved.get("model_path"):
        kwargs["model_path"] = saved["model_path"]

    model = Stage1Detector(**kwargs).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def run(model, ds, batch, workers, device):
    dl = DataLoader(ds, batch_size=batch, shuffle=False,
                    num_workers=workers, collate_fn=collate_fn,
                    pin_memory=True)
    ev = evaluate(model, dl, device=device)
    return ev, ev.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="đường dẫn last.pt")
    ap.add_argument("--data", required=True, help="thư mục export để test")
    ap.add_argument("--cases", nargs="*", default=None,
                    help="chỉ test trên các ca này (chuỗi khớp tên file)")
    ap.add_argument("--per-case", action="store_true",
                    help="báo cáo thêm từng ca riêng, không chỉ số gộp")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save", default=None, help="ghi kết quả ra file JSON")
    args = ap.parse_args()

    probe = MRAVesselDataset(args.data, image_size=args.size)
    stems = probe.stems
    if args.cases:
        stems = [s for s in stems if any(c in s for c in args.cases)]
        if not stems:
            sys.exit(f"Không ảnh nào khớp --cases {args.cases}. "
                     f"Ví dụ tên file: {probe.stems[:3]}")

    model, ck = load_model(Path(args.ckpt), args.device, probe.num_classes)

    print(f"\ncheckpoint   {args.ckpt}")
    print(f"             epoch {ck.get('epoch','?')}, bước {ck.get('step','?')}")
    print(f"dữ liệu test {args.data}")
    print(f"             {len(stems)} ảnh"
          + (f", ca: {', '.join(sorted({case_of(s) for s in stems}))}" ))
    print(f"lớp          {', '.join(probe.class_names)}\n")

    out = {"ckpt": str(args.ckpt), "data": str(args.data)}

    # --- gộp tất cả ---
    ds = MRAVesselDataset(args.data, image_size=args.size,
                          augment=False, file_stems=stems)
    ev, res = run(model, ds, args.batch, args.workers, args.device)
    print("=" * 60)
    print(f"GỘP  —  mAP@0.5 = {res['mAP']:.4f}   ({len(stems)} ảnh)")
    print("=" * 60)
    print(ev.report())
    out["overall"] = res

    # --- từng ca ---
    # Số hộp mỗi lớp chênh tới 3.6 lần giữa các ca, nên AP của cùng một
    # lớp đáng tin ở ca này mà vô nghĩa ở ca kia. Phải nhìn riêng.
    if args.per_case:
        by_case = defaultdict(list)
        for s in stems:
            by_case[case_of(s)].append(s)

        out["per_case"] = {}
        for cid in sorted(by_case):
            sub = MRAVesselDataset(args.data, image_size=args.size,
                                   augment=False, file_stems=by_case[cid])
            ev_c, res_c = run(model, sub, args.batch, args.workers, args.device)
            print(f"\n--- {cid}  ({len(by_case[cid])} ảnh)  "
                  f"mAP {res_c['mAP']:.4f} ---")
            print(ev_c.report())
            out["per_case"][cid] = res_c

    if args.save:
        Path(args.save).write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n-> {Path(args.save).resolve()}")


if __name__ == "__main__":
    main()
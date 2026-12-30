#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gop ban xuat Label Studio (moi ca mot thu muc, 11 lop) thanh mot bo phang
9 lop, dung dinh dang ma train.py va eval.py doc duoc.

Chay:
    python src\\gom_export.py ^
        --goc E:\\brian_mra\\02_anatomy_dataset\\Exports\\femh_cow9_v2 ^
        --ra  E:\\brian_mra\\02_anatomy_dataset\\Exports\\femh_cow9_train_v2

Script lam bon viec:
  1. Cat tien to hash cua Label Studio khoi ten file.
  2. Gan tien to ma ca vao ten file, lay tu ten thu muc.
  3. Anh xa so lop theo TEN, nen thu tu trong classes.txt the nao cung dung.
  4. Bo cac lop khong nam trong danh sach giu (mac dinh la bo VA-L, VA-R).

Khong sua gi trong --goc. Chi doc, roi ghi sang --ra.
"""

import argparse
import os
import re
import shutil
import struct
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CHUAN_9 = ["ACA-L", "ACA-R", "BA", "ICA-L", "ICA-R",
           "MCA-L", "MCA-R", "PCA-L", "PCA-R"]

HASH_LS = re.compile(r"^[0-9a-fA-F]{8}-")
DUOI_ANH = (".png", ".jpg", ".jpeg")


def gach(k="-", r=74):
    return k * r


def tieu_de(so, chu):
    print()
    print(gach("="))
    print("%s. %s" % (so, chu))
    print(gach("="))


def kich_thuoc_anh(p):
    try:
        with open(p, "rb") as f:
            head = f.read(24)
        if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        return struct.unpack(">II", head[16:24])
    except Exception:
        return None


def doc_bang_lop(thu_muc):
    p = os.path.join(thu_muc, "classes.txt")
    if not os.path.isfile(p):
        return None
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        return [d.strip() for d in f if d.strip()]


def ten_moi(ca, stem):
    """Cat hash, roi dam bao ten bat dau bang ma ca va dau gach duoi."""
    s = HASH_LS.sub("", stem)
    if s.startswith(ca + "_"):
        return s
    if s.startswith(ca):
        s = s[len(ca):].lstrip("_-")
    return "%s_%s" % (ca, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True)
    ap.add_argument("--ra", required=True)
    ap.add_argument("--giu", default=",".join(CHUAN_9),
                    help="cac lop giu lai, dung thu tu nay lam so lop dau ra")
    ap.add_argument("--ghi-de", action="store_true",
                    help="cho phep ghi vao thu muc --ra da co san du lieu")
    ts = ap.parse_args()

    goc = os.path.abspath(ts.goc)
    ra = os.path.abspath(ts.ra)
    giu = [t.strip() for t in ts.giu.split(",") if t.strip()]
    chi_so_ra = {t: i for i, t in enumerate(giu)}

    if not os.path.isdir(goc):
        print("Khong thay thu muc goc: %s" % goc)
        return 1
    if os.path.normcase(goc) == os.path.normcase(ra):
        print("--ra phai khac --goc. Script khong ghi de len ban xuat goc.")
        return 1

    ra_anh = os.path.join(ra, "images")
    ra_nhan = os.path.join(ra, "labels")
    if os.path.isdir(ra_anh) and os.listdir(ra_anh) and not ts.ghi_de:
        print("Thu muc %s da co du lieu." % ra_anh)
        print("Xoa no di, hoac chay lai voi --ghi-de.")
        return 1

    print(gach("="))
    print("GOP BAN XUAT THANH BO HUAN LUYEN")
    print("goc: %s" % goc)
    print("ra : %s" % ra)
    print("giu %d lop: %s" % (len(giu), ", ".join(giu)))
    print(gach("="))

    # ---------------------------------------------------------------- 1
    tieu_de(1, "Cac ca tim duoc")

    cac_ca = sorted(d for d in os.listdir(goc)
                    if os.path.isdir(os.path.join(goc, d)))
    if not cac_ca:
        print("Khong thay thu muc ca nao trong %s" % goc)
        return 1

    bang = {}
    for ca in cac_ca:
        d = os.path.join(goc, ca)
        ten_lop = doc_bang_lop(d)
        if ten_lop is None:
            print("   %-8s KHONG CO classes.txt - bo qua ca nay" % ca)
            continue
        bang[ca] = ten_lop
        print("   %-8s %d lop" % (ca, len(ten_lop)))

    if not bang:
        print("Khong ca nao co classes.txt. Dung.")
        return 1

    thieu_trong_bang = {}
    for ca, ten_lop in bang.items():
        thieu = [t for t in giu if t not in ten_lop]
        if thieu:
            thieu_trong_bang[ca] = thieu
    if thieu_trong_bang:
        print()
        print("CANH BAO: co lop can giu nhung khong co trong classes.txt:")
        for ca, thieu in thieu_trong_bang.items():
            print("   %-8s thieu: %s" % (ca, ", ".join(thieu)))

    # ---------------------------------------------------------------- 2
    tieu_de(2, "Doc va chuyen")

    os.makedirs(ra_anh, exist_ok=True)
    os.makedirs(ra_nhan, exist_ok=True)

    da_dung = {}                       # ten moi -> duong dan goc
    lat_theo_ca = defaultdict(int)
    hop_theo_ca = defaultdict(lambda: defaultdict(int))
    lat_co_lop = defaultdict(lambda: defaultdict(int))
    kt_theo_ca = defaultdict(lambda: defaultdict(int))
    bo_theo_ten = defaultdict(int)
    lat_thanh_rong = defaultdict(int)
    lat_von_rong = defaultdict(int)
    va_cham = []
    tong_chep = 0

    for ca in sorted(bang):
        d = os.path.join(goc, ca)
        ten_lop = bang[ca]
        d_anh = os.path.join(d, "images")
        d_nhan = os.path.join(d, "labels")
        if not os.path.isdir(d_anh):
            print("   %-8s khong co thu muc images - bo qua" % ca)
            continue

        ds_anh = sorted(f for f in os.listdir(d_anh)
                        if os.path.splitext(f)[1].lower() in DUOI_ANH)
        for f in ds_anh:
            stem, ext = os.path.splitext(f)
            p_anh = os.path.join(d_anh, f)
            moi = ten_moi(ca, stem)

            if moi in da_dung:
                va_cham.append((moi, da_dung[moi], p_anh))
                continue
            da_dung[moi] = p_anh

            kt = kich_thuoc_anh(p_anh)
            kt_theo_ca[ca][kt] += 1
            lat_theo_ca[ca] += 1

            shutil.copy2(p_anh, os.path.join(ra_anh, moi + ext))
            tong_chep += 1

            p_nhan = os.path.join(d_nhan, stem + ".txt")
            dong_ra = []
            co_lop = set()
            co_dong_goc = False
            if os.path.isfile(p_nhan):
                with open(p_nhan, "r", encoding="utf-8", errors="replace") as fh:
                    for dong in fh:
                        dong = dong.strip()
                        if not dong:
                            continue
                        co_dong_goc = True
                        phan = dong.split()
                        if len(phan) != 5:
                            continue
                        try:
                            cu = int(phan[0])
                        except ValueError:
                            continue
                        if not (0 <= cu < len(ten_lop)):
                            bo_theo_ten["(so %d khong co ten)" % cu] += 1
                            continue
                        t = ten_lop[cu]
                        if t not in chi_so_ra:
                            bo_theo_ten[t] += 1
                            continue
                        dong_ra.append("%d %s" % (chi_so_ra[t], " ".join(phan[1:])))
                        hop_theo_ca[ca][t] += 1
                        co_lop.add(t)
            else:
                lat_von_rong[ca] += 1

            for t in co_lop:
                lat_co_lop[ca][t] += 1

            if co_dong_goc and not dong_ra:
                lat_thanh_rong[ca] += 1

            with open(os.path.join(ra_nhan, moi + ".txt"), "w",
                      encoding="utf-8", newline="\n") as fh:
                if dong_ra:
                    fh.write("\n".join(dong_ra) + "\n")

        print("   %-8s %4d lat, %5d hop giu lai"
              % (ca, lat_theo_ca[ca], sum(hop_theo_ca[ca].values())))

    with open(os.path.join(ra, "classes.txt"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(giu) + "\n")

    if va_cham:
        print()
        print("CANH BAO: %d ten dau ra bi trung, cac file sau KHONG duoc chep:"
              % len(va_cham))
        for moi, cu, bo in va_cham[:8]:
            print("   %s" % moi)
            print("      giu : %s" % cu)
            print("      bo  : %s" % bo)

    # ---------------------------------------------------------------- 3
    tieu_de(3, "Kich thuoc anh theo ca")

    for ca in sorted(kt_theo_ca):
        phan = []
        for kt, n in sorted(kt_theo_ca[ca].items(), key=lambda x: -x[1]):
            phan.append("%s: %d" % ("khong doc duoc" if kt is None
                                    else "%dx%d" % kt, n))
        print("   %-8s %s" % (ca, "   ".join(phan)))

    moi_kt = set()
    for ca in kt_theo_ca:
        moi_kt |= {k for k in kt_theo_ca[ca] if k is not None}
    if len(moi_kt) > 1:
        print()
        print("Co %d kich thuoc khac nhau: %s"
              % (len(moi_kt), ", ".join("%dx%d" % k for k in sorted(moi_kt))))
        print("Nhan YOLO la toa do chuan hoa nen hop van dung. Chi can xac nhan")
        print("train.py co resize moi anh ve cung mot kich thuoc dau vao.")

    # ---------------------------------------------------------------- 4
    tieu_de(4, "Hop bi bo")

    if bo_theo_ten:
        tong_bo = sum(bo_theo_ten.values())
        print("Tong: %d hop" % tong_bo)
        for t, n in sorted(bo_theo_ten.items(), key=lambda x: -x[1]):
            print("   %-24s %6d" % (t, n))
    else:
        print("Khong hop nao bi bo.")

    tong_rong = sum(lat_thanh_rong.values())
    if tong_rong:
        print()
        print("Co %d lat vi bo lop ma thanh ra khong con hop nao:" % tong_rong)
        for ca in sorted(lat_thanh_rong):
            print("   %-8s %d lat" % (ca, lat_thanh_rong[ca]))
        print("Day la nhung lat chi co mach vua bo. Chung van duoc giu lai lam")
        print("lat nen, model hoc tu chung rang cho do khong co mach can tim.")

    # ---------------------------------------------------------------- 5
    tieu_de(5, "So hop tren lat - tinh tren TOAN BO lat")

    ca_ds = sorted(lat_theo_ca)
    dong = "%-10s" % "lop"
    for ca in ca_ds:
        dong += "%9s" % ca
    print(dong)
    print(gach("-", 10 + 9 * len(ca_ds)))
    for t in giu:
        dong = "%-10s" % t
        for ca in ca_ds:
            n = lat_theo_ca[ca]
            dong += "%9.2f" % (hop_theo_ca[ca].get(t, 0) / n if n else 0)
        print(dong)

    # ---------------------------------------------------------------- 6
    tieu_de(6, "So hop tren lat - CHI tinh lat co lop do xuat hien")

    print("Bang nay tach quy uoc gan nhan ra khoi giai phau.")
    print("Gan mot nghia la moi lan mach xuat hien thi ve dung mot hop.")
    print("Cao hon nghia la ve nhieu hop cho mot mach tren cung mot lat.")
    print()
    dong = "%-10s" % "lop"
    for ca in ca_ds:
        dong += "%9s" % ca
    print(dong)
    print(gach("-", 10 + 9 * len(ca_ds)))
    lech = []
    for t in giu:
        dong = "%-10s" % t
        gt = {}
        for ca in ca_ds:
            nl = lat_co_lop[ca].get(t, 0)
            gt[ca] = hop_theo_ca[ca].get(t, 0) / nl if nl else 0
            dong += "%9.2f" % gt[ca]
        duong = [v for v in gt.values() if v > 0]
        if len(duong) >= 2 and max(duong) / min(duong) > 1.3:
            dong += "   <<"
            cmin = min((c for c in ca_ds if gt[c] > 0), key=lambda c: gt[c])
            cmax = max(ca_ds, key=lambda c: gt[c])
            lech.append((t, cmin, gt[cmin], cmax, gt[cmax]))
        print(dong)

    tieu_de(7, "Ty le lat co lop do xuat hien - day la giai phau")

    print("Thap hon han o mot ca nghia la mach do hien tren it lat hon.")
    print("Voi ca co hep hoac tac, thap la dung, khong phai gan sot.")
    print()
    dong = "%-10s" % "lop"
    for ca in ca_ds:
        dong += "%9s" % ca
    print(dong)
    print(gach("-", 10 + 9 * len(ca_ds)))
    for t in giu:
        dong = "%-10s" % t
        for ca in ca_ds:
            n = lat_theo_ca[ca]
            dong += "%8.0f%%" % (100.0 * lat_co_lop[ca].get(t, 0) / n if n else 0)
        print(dong)

    # ---------------------------------------------------------------- 8
    tieu_de(8, "Tom tat")

    tong_lat = sum(lat_theo_ca.values())
    tong_hop = sum(sum(v.values()) for v in hop_theo_ca.values())
    print("Da ghi: %d anh, %d file nhan, classes.txt %d lop"
          % (tong_chep, tong_chep, len(giu)))
    print("Dong cho slide: %d ca  ->  %d lat  ·  %d hop"
          % (len(ca_ds), tong_lat, tong_hop))
    print()
    print("Kiem nhanh bang mat:")
    print("   %s" % os.path.join(ra, "images"))
    print("   %s" % os.path.join(ra, "labels"))
    print()
    if lech:
        print("Cac lop con lech quy uoc giua cac ca (bang muc 6):")
        for t, cmin, vmin, cmax, vmax in lech:
            print("   %-8s %s = %.2f  va  %s = %.2f   (chenh %.1f lan)"
                  % (t, cmin, vmin, cmax, vmax, vmax / vmin if vmin else 0))
        print()
        print("Neu bang muc 6 chum quanh 1,0 thi quy uoc da thong nhat, va")
        print("chenh lech o bang muc 5 chi la giai phau tung benh nhan.")
    else:
        print("Bang muc 6 khong lop nao lech qua 1,3 lan giua cac ca.")
        print("Quy uoc gan nhan coi nhu thong nhat.")

    print()
    print("Buoc tiep theo:")
    print("   python src\\kiem_nhan.py --chuan <topbrain_cow9_v2> --kiem %s" % ra)
    print(gach("="))
    return 0


if __name__ == "__main__":
    sys.exit(main())
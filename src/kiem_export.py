#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiem tra bo du lieu xuat tu Label Studio (YOLO with Images)
truoc khi dua vao huan luyen.

Chay:
    python src\\kiem_export.py --goc E:\\brian_mra\\02_anatomy_dataset\\Exports\\femh_cow9_v2

Hieu ca hai cach to chuc:
    goc\\images, goc\\labels                 (phang)
    goc\\P004\\images, goc\\P004\\labels      (moi ca mot thu muc)

Moi thu muc ca co the co classes.txt rieng. Script doc tat ca, doi chieu
voi nhau, va dem hop theo TEN lop chu khong theo so, nen thu tu lop khac
nhau giua cac ca cung khong lam sai thong ke.

Chi dung thu vien chuan, khong can cai them gi. Khong sua gi trong goc.
"""

import argparse
import os
import re
import struct
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Chin lop dung de huan luyen, dung thu tu bo TopBrain da xuat.
CHUAN_9 = ["ACA-L", "ACA-R", "BA", "ICA-L", "ICA-R",
           "MCA-L", "MCA-R", "PCA-L", "PCA-R"]
# Muoi mot lop day du, co them hai dong mach dot song.
CHUAN_11 = CHUAN_9 + ["VA-L", "VA-R"]

HASH_LS = re.compile(r"^[0-9a-fA-F]{8}-")
MA_CA = re.compile(r"^([A-Za-z]{1,4}\d{2,6})")
DUOI_ANH = (".png", ".jpg", ".jpeg")


def gach(ky_tu="-", rong=74):
    return ky_tu * rong


def tieu_de(so, chu):
    print()
    print(gach("="))
    print("%s. %s" % (so, chu))
    print(gach("="))


def ten_sach(stem):
    """Bo tien to hash 8 ky tu ma Label Studio hay gan vao dau ten file."""
    return HASH_LS.sub("", stem)


def ma_ca_tu_ten(stem):
    m = MA_CA.match(ten_sach(stem))
    return m.group(1) if m else None


def kich_thuoc_anh(duong_dan):
    """Doc kich thuoc PNG tu header, khong can thu vien anh."""
    try:
        with open(duong_dan, "rb") as f:
            head = f.read(24)
        if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        return struct.unpack(">II", head[16:24])
    except Exception:
        return None


def quet(goc):
    """Tim moi anh, moi file nhan va moi classes.txt o bat ky do sau nao."""
    anh = defaultdict(list)
    nhan = defaultdict(list)
    bang_lop = {}          # thu muc -> danh sach ten lop
    for thu_muc, _, ten_files in os.walk(goc):
        for t in ten_files:
            p = os.path.join(thu_muc, t)
            low = t.lower()
            if low == "classes.txt":
                try:
                    with open(p, "r", encoding="utf-8", errors="replace") as f:
                        bang_lop[os.path.abspath(thu_muc)] = [
                            d.strip() for d in f if d.strip()]
                except Exception as e:
                    bang_lop[os.path.abspath(thu_muc)] = ["(loi doc: %s)" % e]
                continue
            if low == "notes.json":
                continue
            stem, ext = os.path.splitext(t)
            ext = ext.lower()
            if ext in DUOI_ANH:
                anh[stem].append(p)
            elif ext == ".txt":
                nhan[stem].append(p)
    return anh, nhan, bang_lop


def lop_gan_nhat(duong_dan, bang_lop, goc):
    """classes.txt gan nhat tinh tu file di nguoc len toi goc."""
    d = os.path.dirname(os.path.abspath(duong_dan))
    goc = os.path.abspath(goc)
    while True:
        if d in bang_lop:
            return bang_lop[d]
        if os.path.normcase(d) == os.path.normcase(goc):
            return None
        cha = os.path.dirname(d)
        if cha == d:
            return None
        d = cha


def thu_muc_ca(duong_dan, goc):
    """Ten thu muc cap mot duoi goc, neu no khong phai images/labels."""
    rel = os.path.relpath(duong_dan, goc)
    phan = rel.split(os.sep)
    if len(phan) >= 2 and phan[0].lower() not in ("images", "labels"):
        return phan[0]
    return None


def doc_nhan(duong_dan):
    """Tra ve (danh sach hop, danh sach loi). Hop la (so_lop, cx, cy, w, h)."""
    hop, loi = [], []
    try:
        with open(duong_dan, "r", encoding="utf-8", errors="replace") as f:
            noi_dung = f.read()
    except Exception as e:
        return [], ["khong doc duoc: %s" % e]

    for i, dong in enumerate(noi_dung.splitlines(), 1):
        dong = dong.strip()
        if not dong:
            continue
        phan = dong.split()
        if len(phan) != 5:
            loi.append("dong %d: co %d truong, can 5" % (i, len(phan)))
            continue
        try:
            lop = int(phan[0])
            cx, cy, w, h = (float(x) for x in phan[1:])
        except ValueError:
            loi.append("dong %d: khong phai so" % i)
            continue
        hop.append((lop, cx, cy, w, h))
        if w <= 0 or h <= 0:
            loi.append("dong %d: hop rong hoac cao bang 0" % i)
        for ten, gt in (("cx", cx), ("cy", cy), ("w", w), ("h", h)):
            if gt < 0 or gt > 1:
                loi.append("dong %d: %s = %.4f nam ngoai [0,1]" % (i, ten, gt))
        if (cx - w / 2 < -1e-6 or cx + w / 2 > 1 + 1e-6
                or cy - h / 2 < -1e-6 or cy + h / 2 > 1 + 1e-6):
            loi.append("dong %d: hop tran ra ngoai anh" % i)
    return hop, loi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True,
                    help="thu muc goc cua bo du lieu can kiem")
    ap.add_argument("--giu", default=",".join(CHUAN_9),
                    help="cac lop se dung de huan luyen, cach nhau bang dau phay")
    tham_so = ap.parse_args()

    goc = os.path.abspath(tham_so.goc)
    giu = [t.strip() for t in tham_so.giu.split(",") if t.strip()]

    if not os.path.isdir(goc):
        print("Khong thay thu muc: %s" % goc)
        return 1

    print(gach("="))
    print("KIEM TRA BO DU LIEU")
    print(goc)
    print(gach("="))

    viec = []

    # ---------------------------------------------------------------- 1
    tieu_de(1, "Cau truc tim duoc")

    anh, nhan, bang_lop = quet(goc)
    if not anh:
        print("Khong tim thay anh nao duoi thu muc nay.")
        return 1

    tm_anh = sorted({os.path.dirname(p) for ds in anh.values() for p in ds})
    tm_nhan = sorted({os.path.dirname(p) for ds in nhan.values() for p in ds})

    print("Anh:  %d file trong %d thu muc"
          % (sum(len(v) for v in anh.values()), len(tm_anh)))
    for d in tm_anh[:12]:
        print("      %s" % os.path.relpath(d, goc))
    if len(tm_anh) > 12:
        print("      ... %d thu muc nua" % (len(tm_anh) - 12))
    print("Nhan: %d file trong %d thu muc"
          % (sum(len(v) for v in nhan.values()), len(tm_nhan)))
    for d in tm_nhan[:12]:
        print("      %s" % os.path.relpath(d, goc))
    if len(tm_nhan) > 12:
        print("      ... %d thu muc nua" % (len(tm_nhan) - 12))

    trung = {k: v for k, v in anh.items() if len(v) > 1}
    if trung:
        print()
        print("CANH BAO: %d ten anh xuat hien o nhieu cho." % len(trung))
        for k in sorted(trung)[:5]:
            print("   %s" % k)
            for p in trung[k]:
                print("      %s" % os.path.relpath(p, goc))
        viec.append("%d ten anh bi trung o nhieu thu muc. Gop hoac xoa ban "
                    "thua, neu khong mot so lat se duoc dem hai lan."
                    % len(trung))

    # ---------------------------------------------------------------- 2
    tieu_de(2, "classes.txt - co bao nhieu ban, co giong nhau khong")

    if not bang_lop:
        print("Khong tim thay classes.txt nao.")
        viec.append("Khong co classes.txt. Khong kiem duoc thu tu lop, ma thu "
                    "tu sai thi train van chay nhung model hoc nham ten mach.")
    else:
        print("Tim thay %d ban classes.txt:" % len(bang_lop))
        for d in sorted(bang_lop):
            rel = os.path.relpath(d, goc)
            print("   %-24s %d lop" % (rel if rel != "." else "(goc)",
                                       len(bang_lop[d])))

        nhom = defaultdict(list)
        for d, ds in bang_lop.items():
            nhom[tuple(ds)].append(d)

        print()
        if len(nhom) == 1:
            print("Ca %d ban giong het nhau. Tot." % len(bang_lop))
        else:
            print("CAC BAN KHONG GIONG NHAU - co %d phien ban khac nhau:"
                  % len(nhom))
            for i, (ds, cac_d) in enumerate(sorted(nhom.items()), 1):
                print()
                print("   Phien ban %d, dung o: %s" % (
                    i, ", ".join(os.path.relpath(x, goc) for x in sorted(cac_d))))
                for j, t in enumerate(ds):
                    print("      %2d  %s" % (j, t))
            viec.append(
                "Co %d phien ban classes.txt khac nhau. So lop trong file nhan "
                "cua ca nay khong cung nghia voi ca khac. Phai anh xa lai theo "
                "TEN lop truoc khi gop, neu khong model se hoc lan ten mach."
                % len(nhom))

        # Doi chieu tung ban voi thu tu chuan.
        print()
        print("Doi chieu voi thu tu chuan:")
        for ds, cac_d in sorted(nhom.items()):
            ds = list(ds)
            nhan_xet = []
            for i, t in enumerate(ds):
                if i < len(CHUAN_11) and t == CHUAN_11[i]:
                    continue
                nhan_xet.append("vi tri %d la %s, mong doi %s"
                                % (i, t, CHUAN_11[i] if i < len(CHUAN_11)
                                   else "(ngoai 11 lop)"))
            ten_tm = ", ".join(os.path.relpath(x, goc) for x in sorted(cac_d))
            if not nhan_xet:
                print("   %s: khop thu tu chuan (%d lop)" % (ten_tm, len(ds)))
            else:
                print("   %s: LECH" % ten_tm)
                for n in nhan_xet[:6]:
                    print("      %s" % n)
                viec.append("classes.txt o %s lech thu tu chuan." % ten_tm)

    # ---------------------------------------------------------------- 3
    tieu_de(3, "Ten file")

    print("Vai ten dau tien:")
    for s in sorted(anh)[:8]:
        print("   %s" % s)

    co_hash = [s for s in anh if HASH_LS.match(s)]
    print()
    if co_hash:
        print("Co %d / %d ten mang tien to hash cua Label Studio."
              % (len(co_hash), len(anh)))
        vd = sorted(co_hash)[0]
        print("Vi du: %s  ->  %s" % (vd, ten_sach(vd)))
        viec.append("%d ten file mang tien to hash. Phai cat bo, vi "
                    "--val-cases va kiem_nhan.py nhan dien ca bang tien to "
                    "ten file." % len(co_hash))
    else:
        print("Khong ten nao mang tien to hash.")

    # Ma ca: uu tien ten thu muc, roi moi den ten file.
    ca_cua_stem = {}
    chi_co_tu_thu_muc = []
    khong_ro = []
    lech_tm_ten = []
    for stem, ds in anh.items():
        tu_ten = ma_ca_tu_ten(stem)
        tu_tm = thu_muc_ca(ds[0], goc)
        if tu_tm and tu_ten and tu_tm != tu_ten:
            lech_tm_ten.append((os.path.relpath(ds[0], goc), tu_tm, tu_ten))
        ca = tu_tm or tu_ten
        if ca is None:
            khong_ro.append(stem)
            ca = "(khong ro)"
        elif tu_ten is None:
            chi_co_tu_thu_muc.append(stem)
        ca_cua_stem[stem] = ca

    if chi_co_tu_thu_muc:
        print()
        print("Co %d ten file khong chua ma ca; dang lay ma ca tu ten thu muc."
              % len(chi_co_tu_thu_muc))
        for s in sorted(chi_co_tu_thu_muc)[:5]:
            print("   %s   ->  ca %s" % (s, ca_cua_stem[s]))
        viec.append("%d ten file khong chua ma ca. Khi gop ve mot thu muc "
                    "phang phai them tien to ca vao ten, neu khong "
                    "--val-cases se khong chia duoc theo benh nhan."
                    % len(chi_co_tu_thu_muc))
    if khong_ro:
        print()
        print("Co %d file khong doc ra ma ca tu dau ca:" % len(khong_ro))
        for s in sorted(khong_ro)[:5]:
            print("   %s" % s)
        viec.append("%d file khong xac dinh duoc thuoc ca nao." % len(khong_ro))
    if lech_tm_ten:
        print()
        print("Co %d file nam trong thu muc mot ca nhung ten lai la ca khac:"
              % len(lech_tm_ten))
        for p, tm, tn in lech_tm_ten[:5]:
            print("   %s   thu muc=%s  ten=%s" % (p, tm, tn))
        viec.append("%d file nam sai thu muc ca so voi ten cua no."
                    % len(lech_tm_ten))

    # ---------------------------------------------------------------- 4
    tieu_de(4, "Ghep anh voi nhan")

    s_anh, s_nhan = set(anh), set(nhan)
    thieu = sorted(s_anh - s_nhan)
    thua = sorted(s_nhan - s_anh)
    print("Anh co nhan di kem: %d" % len(s_anh & s_nhan))
    print("Anh khong co nhan:  %d" % len(thieu))
    print("Nhan khong co anh:  %d" % len(thua))
    if thieu:
        print()
        for s in thieu[:8]:
            print("   %s" % s)
        print("Anh khong co file nhan duoc coi la lat trong, khong co mach nao.")
        viec.append("%d anh khong co file nhan. Can xac nhan day la lat that "
                    "su trong, khong phai lat bi bo sot khi gan." % len(thieu))
    if thua:
        print()
        for s in thua[:8]:
            print("   %s" % s)
        viec.append("%d file nhan khong co anh di kem." % len(thua))

    # ---------------------------------------------------------------- 5
    tieu_de(5, "Doc toan bo nhan (dem theo TEN lop)")

    dem_ten = defaultdict(int)
    hop_theo_ca = defaultdict(lambda: defaultdict(int))
    lat_theo_ca = defaultdict(int)
    loi_file = []
    so_lop_la = defaultdict(int)
    lat_rong = 0

    for stem in sorted(s_anh):
        ca = ca_cua_stem[stem]
        lat_theo_ca[ca] += 1
        ds = nhan.get(stem)
        if not ds:
            lat_rong += 1
            continue
        for p in ds:
            hop, loi = doc_nhan(p)
            if loi:
                loi_file.append((os.path.relpath(p, goc), loi))
            ten_lop = lop_gan_nhat(p, bang_lop, goc) or []
            for lop, _, _, _, _ in hop:
                if 0 <= lop < len(ten_lop):
                    t = ten_lop[lop]
                else:
                    t = "(so %d khong co ten)" % lop
                    so_lop_la[lop] += 1
                dem_ten[t] += 1
                hop_theo_ca[ca][t] += 1

    tong_hop = sum(dem_ten.values())
    print("Tong so hop: %d" % tong_hop)
    print()
    print("So hop theo tung lop:")
    for t in sorted(dem_ten, key=lambda x: (x not in CHUAN_11, x)):
        ghi_chu = "" if t in giu else "   << khong nam trong %d lop se huan luyen" % len(giu)
        print("   %-24s %7d%s" % (t, dem_ten[t], ghi_chu))

    bi_bo = {t: n for t, n in dem_ten.items() if t not in giu}
    if bi_bo:
        print()
        print("Se bi bo neu huan luyen voi %d lop: %d hop (%s)"
              % (len(giu), sum(bi_bo.values()),
                 ", ".join("%s %d" % (t, n) for t, n in sorted(bi_bo.items()))))
        viec.append(
            "Co %d hop thuoc cac lop %s, nam ngoai %d lop se huan luyen. Phai "
            "quyet dinh: bo han chung khoi bo huan luyen, hay mo rong so lop. "
            "Bo TopBrain hien dang la %d lop, nen muon so sanh duoc giua cac "
            "thi nghiem thi hai ben phai giong nhau."
            % (sum(bi_bo.values()), ", ".join(sorted(bi_bo)), len(giu), len(CHUAN_9)))

    if so_lop_la:
        print()
        print("Co so lop khong tra duoc ra ten: %s"
              % ", ".join("%d (%d hop)" % (k, v) for k, v in sorted(so_lop_la.items())))
        viec.append("Co so lop vuot qua so dong trong classes.txt tuong ung.")

    thieu_lop = [t for t in giu if dem_ten.get(t, 0) == 0]
    if thieu_lop:
        print()
        print("Lop khong co hop nao trong ca bo: %s" % ", ".join(thieu_lop))
        viec.append("Cac lop %s khong co hop nao. Chung bi loai khoi mAP."
                    % ", ".join(thieu_lop))

    print()
    if loi_file:
        print("Co %d file nhan co dong hong:" % len(loi_file))
        for p, loi in loi_file[:6]:
            print("   %s" % p)
            for l in loi[:3]:
                print("      %s" % l)
        viec.append("%d file nhan co dong hong hoac hop tran ra ngoai anh."
                    % len(loi_file))
    else:
        print("Moi dong nhan dung dinh dang, moi hop nam tron trong anh.")

    # ---------------------------------------------------------------- 6
    tieu_de(6, "Kich thuoc anh")

    kt_dem = defaultdict(int)
    for stem, ds in anh.items():
        kt_dem[kich_thuoc_anh(ds[0])] += 1
    for kt in sorted(kt_dem, key=lambda x: -kt_dem[x]):
        if kt is None:
            print("   khong doc duoc header: %d file" % kt_dem[kt])
        else:
            print("   %d x %d: %d file" % (kt[0], kt[1], kt_dem[kt]))
    if len([k for k in kt_dem if k is not None]) > 1:
        viec.append("Anh co nhieu kich thuoc khac nhau. Can xac nhan buoc "
                    "resize trong pipeline xu ly het duoc.")

    # ---------------------------------------------------------------- 7
    tieu_de(7, "Thong ke theo tung ca")

    cac_ca = sorted(lat_theo_ca)
    print("So ca: %d" % len(cac_ca))
    print()
    print("%-12s %8s %8s %10s" % ("ca", "lat", "hop", "hop/lat"))
    print(gach("-", 42))
    for ca in cac_ca:
        n_lat = lat_theo_ca[ca]
        n_hop = sum(hop_theo_ca[ca].values())
        print("%-12s %8d %8d %10.2f"
              % (ca, n_lat, n_hop, n_hop / n_lat if n_lat else 0))
    print(gach("-", 42))
    tong_lat = sum(lat_theo_ca.values())
    print("%-12s %8d %8d %10.2f"
          % ("tong", tong_lat, tong_hop, tong_hop / tong_lat if tong_lat else 0))

    print()
    print("So hop tren moi lat, theo lop:")
    print()
    cac_lop = [t for t in CHUAN_11 if t in dem_ten] + \
              [t for t in sorted(dem_ten) if t not in CHUAN_11]
    dong = "%-10s" % "lop"
    for ca in cac_ca:
        dong += "%10s" % ca
    print(dong)
    print(gach("-", 10 + 10 * len(cac_ca)))

    lech_ca, vang_ca = [], []
    for t in cac_lop:
        dong = "%-10s" % t
        gt = {}
        for ca in cac_ca:
            n_lat = lat_theo_ca[ca]
            v = hop_theo_ca[ca].get(t, 0) / n_lat if n_lat else 0
            gt[ca] = v
            dong += "%10.2f" % v
        duong = [v for v in gt.values() if v > 0]
        vang = [c for c in cac_ca if gt[c] == 0]
        if duong and vang:
            vang_ca.append((t, vang))
        if len(duong) >= 2 and max(duong) / min(duong) > 1.5:
            dong += "   <<"
            c_min = min((c for c in cac_ca if gt[c] > 0), key=lambda c: gt[c])
            c_max = max(cac_ca, key=lambda c: gt[c])
            lech_ca.append((t, c_min, gt[c_min], c_max, gt[c_max]))
        print(dong)

    if vang_ca:
        print()
        print("Lop co hop o ca nay nhung vang han o ca khac:")
        for t, vang in vang_ca:
            print("   %-10s vang o: %s" % (t, ", ".join(vang)))
        viec.append(
            "Cac lop %s co hop o mot so ca nhung khong co hop nao o ca khac "
            "(%s). Mach tac thi dung la khong co hop, nhung neu mach van sang "
            "ma khong co hop thi la bo sot khi gan."
            % (", ".join(t for t, _ in vang_ca),
               "; ".join("%s vang o %s" % (t, ",".join(v))
                         for t, v in vang_ca[:4])))

    if lech_ca:
        print()
        print("Lop gan khong deu giua cac ca:")
        for t, cmin, vmin, cmax, vmax in lech_ca:
            print("   %-10s %s = %.2f  nhung  %s = %.2f   (chenh %.1f lan)"
                  % (t, cmin, vmin, cmax, vmax, vmax / vmin if vmin else 0))
        viec.append(
            "Cac lop %s co so hop tren lat chenh nhau qua 1,5 lan giua cac ca. "
            "Thuong la dau hieu quy uoc gan nhan chua thong nhat: ca nay ve "
            "mot hop om ca cum mach, ca kia ve tung dom sang rieng."
            % ", ".join(t for t, _, _, _, _ in lech_ca))

    # ---------------------------------------------------------------- 8
    tieu_de(8, "Tom tat")

    hop_giu = sum(n for t, n in dem_ten.items() if t in giu)
    print("Dong cho slide: %d ca  ->  %d lat  ·  %d hop"
          % (len(cac_ca), tong_lat, hop_giu))
    print("   (tinh tren %d lop se huan luyen; ke ca lop ngoai thi la %d hop)"
          % (len(giu), tong_hop))
    print("Lat khong co hop nao: %d" % lat_rong)

    print()
    if viec:
        print("Nhung viec can xu ly truoc khi train:")
        for i, v in enumerate(viec, 1):
            print()
            print("[%d] %s" % (i, v))
    else:
        print("Khong thay van de nao. Bo du lieu san sang de train.")

    print()
    print(gach("="))
    return 0


if __name__ == "__main__":
    sys.exit(main())
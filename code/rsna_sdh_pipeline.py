#!/usr/bin/env python3
"""
RSNA 2019 ICH -> 硬膜下出血 (SDH) series -> NIfTI，供醫師標註。

RSNA 的標註是「每張切片一個分類」，CSV 裡沒有任何「這張屬於哪次掃描」的
資訊 —— 那藏在 DICOM 檔頭的 SeriesInstanceUID。所以要先把 75 萬個檔頭
掃一遍建索引，之後才能把同一次掃描的切片湊成 3D volume。

索引只做一次，結果存成 CSV；第二階段可以反覆改條件重跑。

階段一（慢，約 20-60 分鐘，只讀檔頭不讀影像）:
    python rsna_sdh_pipeline.py index --root /media/eng/Transcend/RSNA2019_Data/rsna-intracranial-hemorrhage-detection

階段二（快）:
    python rsna_sdh_pipeline.py select --root <同上> --min-sdh-slices 3 --max-series 60

依賴: pydicom, nibabel, numpy, pandas
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SUBTYPES = ["epidural", "intraparenchymal", "intraventricular",
            "subarachnoid", "subdural", "any"]


# ---------------------------------------------------------------- stage 1

def read_header(path):
    """只讀檔頭，不解影像。回傳 (sop, study, series, z, instance) 或 None。"""
    import pydicom
    try:
        d = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        ipp = getattr(d, "ImagePositionPatient", None)
        z = float(ipp[2]) if ipp is not None and len(ipp) == 3 else float("nan")
        return (
            Path(path).stem,
            str(getattr(d, "StudyInstanceUID", "")),
            str(getattr(d, "SeriesInstanceUID", "")),
            z,
            int(getattr(d, "InstanceNumber", 0) or 0),
        )
    except Exception:
        return None


def cmd_index(args):
    root = Path(args.root)
    train = root / "stage_2_train"
    out = root / "slice_index.csv"

    files = sorted(str(p) for p in train.glob("*.dcm"))
    print(f"{len(files)} 個 DICOM 檔")
    if not files:
        sys.exit("找不到 .dcm，確認 --root 指到正確目錄")

    done = set()
    if out.exists() and not args.restart:
        with open(out, newline="") as f:
            for row in csv.DictReader(f):
                done.add(row["sop"])
        print(f"已索引 {len(done)} 個，續跑剩下的")

    todo = [p for p in files if Path(p).stem not in done]
    print(f"本次處理 {len(todo)} 個")
    if not todo:
        print("索引已完整"); return

    mode = "a" if done else "w"
    with open(out, mode, newline="") as f:
        w = csv.writer(f)
        if not done:
            w.writerow(["sop", "study", "series", "z", "instance"])
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(read_header, todo, chunksize=200), 1):
                if r:
                    w.writerow(r)
                if i % 20000 == 0:
                    f.flush()
                    print(f"  {i}/{len(todo)}")
    print(f"\n索引寫到 {out}")


# ---------------------------------------------------------------- stage 2

def load_labels(csv_path):
    """CSV 每張切片六列 -> {sop: {subtype: 0/1}}"""
    lab = defaultdict(dict)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rid = row["ID"]
            parts = rid.rsplit("_", 1)
            if len(parts) != 2 or parts[1] not in SUBTYPES:
                continue
            lab[parts[0]][parts[1]] = int(row["Label"])
    return lab


def load_index(csv_path):
    idx = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            idx[row["sop"]] = row
    return idx


def to_nifti(slices, root, out_path):
    """slices: 已依 z 排序的 sop 清單。回傳 (shape, spacing) 或 None。"""
    import pydicom
    import nibabel as nib

    arrs, zs, first = [], [], None
    for sop in slices:
        d = pydicom.dcmread(str(root / "stage_2_train" / f"{sop}.dcm"), force=True)
        if first is None:
            first = d
        a = d.pixel_array.astype(np.float32)
        slope = float(getattr(d, "RescaleSlope", 1) or 1)
        inter = float(getattr(d, "RescaleIntercept", 0) or 0)
        arrs.append(a * slope + inter)          # -> HU
        zs.append(float(d.ImagePositionPatient[2]))

    if len(arrs) < 5:
        return None
    if len({a.shape for a in arrs}) != 1:
        return None                              # 尺寸不一致的 series 跳過
    zz = sorted(zs)
    if len(zz) != len(set(round(z, 2) for z in zz)):
        return None                              # 有重複的 z 位置
    dd = np.abs(np.diff(zz))
    if len(dd) and float(np.std(dd)) > 0.3:
        return None                              # 間距不均勻

    vol = np.stack(arrs, axis=-1)                # (rows, cols, slices)
    px = [float(v) for v in getattr(first, "PixelSpacing", [1.0, 1.0])]
    dz = float(np.median(np.abs(np.diff(sorted(zs))))) if len(zs) > 1 else 5.0
    if not np.isfinite(dz) or dz <= 0:
        dz = 5.0

    aff = np.diag([-px[1], -px[0], dz, 1.0])     # LPS -> 近似 RAS
    aff[2, 3] = min(zs)
    nib.save(nib.Nifti1Image(vol.astype(np.int16), aff), str(out_path))
    return vol.shape, (round(px[1], 3), round(px[0], 3), round(dz, 3))


def cmd_select(args):
    root = Path(args.root)
    idx_path = root / "slice_index.csv"
    if not idx_path.exists():
        sys.exit("先跑 index 階段")

    print("讀標籤…")
    lab = load_labels(root / "stage_2_train.csv")
    print("讀索引…")
    idx = load_index(idx_path)

    # 依 series 收集切片，並統計各亞型陽性數
    series = defaultdict(list)
    for sop, row in idx.items():
        if row["series"]:
            series[row["series"]].append(sop)

    rows = []
    for sid, sops in series.items():
        cnt = {t: 0 for t in SUBTYPES}
        for s in sops:
            for t, v in lab.get(s, {}).items():
                cnt[t] += v
        rows.append((sid, len(sops), cnt))

    # 目標：SDH 為主、其他型別盡量少，這樣醫師標的是單純的硬膜下
    def geometry(sid):
        """回傳 (中位間距, 間距SD, 重複z張數, 張數)。

        RSNA 的 SeriesInstanceUID 不可靠 —— 同一個 UID 底下常混進兩套
        交錯的重建（例如間距 2.64 與 5.29 交替出現，後者剛好是前者的
        兩倍），或含有 z 值完全重複的切片。這種 series 組成的 volume
        在 z 方向是錯位的，血腫形狀會失真，必須排除。
        """
        zs = sorted(float(idx[s]["z"]) for s in series[sid]
                    if idx[s]["z"] not in ("", "nan"))
        n = len(zs)
        if n < 2:
            return float("nan"), float("nan"), 0, n
        dup = n - len(set(round(z, 2) for z in zs))
        d = np.abs(np.diff(zs))
        return float(np.median(d)), float(np.std(d)), dup, n

    cand = []
    rejected = defaultdict(int)
    for sid, n, cnt in rows:
        st = args.subtype
        if not (args.min_sdh_slices <= cnt[st] <= args.max_sdh_slices):
            continue
        other = sum(cnt[t] for t in SUBTYPES
                    if t not in (st, "any"))
        purity = cnt[st] / max(cnt[st] + other, 1)
        if purity < args.min_purity:
            continue
        if not (args.min_slices <= n <= args.max_slices):
            continue
        dz, dsd, dup, nz = geometry(sid)
        if not np.isfinite(dz):
            continue
        if not (args.min_spacing_z <= dz <= args.max_spacing_z):
            continue
        if dup > 0:
            rejected["z 值重複"] += 1
            continue
        if dsd > args.max_spacing_sd:
            rejected["z 間距不均勻"] += 1
            continue
        if nz != n:
            rejected["部分切片缺 z 座標"] += 1
            continue
        cand.append((purity, cnt[st], sid, n, cnt, dz))

    if args.sort == "fewest-sdh":
        cand.sort(key=lambda r: (-r[0], r[1]))
    elif args.sort == "thinnest":
        cand.sort(key=lambda r: (-r[0], r[5]))
    else:
        cand.sort(key=lambda r: (-r[0], -r[1]))
    if rejected:
        print("\n幾何檢查排除:", dict(rejected))
    print(f"\n符合條件的 series: {len(cand)}（輸出前 {args.max_series} 個）\n")

    outdir = Path(args.out).expanduser()
    (outdir / "nifti").mkdir(parents=True, exist_ok=True)

    manifest = []
    print(f"{'#':<4}{'series':<12}{'slices':>7}{'SDH':>5}{'純度':>7}  shape / spacing")
    for i, (pur, nsdh, sid, n, cnt, dz) in enumerate(cand[:args.max_series], 1):
        sops = sorted(series[sid], key=lambda s: float(idx[s]["z"] or 0))
        name = f"{args.prefix}_{i:03d}"
        try:
            r = to_nifti(sops, root, outdir / "nifti" / f"{name}.nii.gz")
        except Exception as e:
            print(f"{i:<4}{sid[-10:]:<12}  轉檔失敗: {e}")
            continue
        if r is None:
            print(f"{i:<4}{sid[-10:]:<12}  跳過（切片數不足或尺寸不一致）")
            continue
        shape, sp = r
        print(f"{i:<4}{sid[-10:]:<12}{n:>7}{nsdh:>5}{pur:>7.2f}  {shape} {sp}")
        manifest.append({"name": name, "series": sid, "n_slices": n,
                         "sdh_slices": nsdh, "purity": round(pur, 3),
                         "shape": str(shape), "spacing": str(sp),
                         **{f"n_{t}": cnt[t] for t in SUBTYPES}})

    if manifest:
        mf = outdir / "manifest.csv"
        with open(mf, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            w.writeheader(); w.writerows(manifest)
        print(f"\n{len(manifest)} 個 volume 寫到 {outdir/'nifti'}")
        print(f"對照表: {mf}")
        print("\n下一步：用 3D Slicer 開啟，醫師逐例描繪硬膜下血腫。")
        print("提醒：RSNA 為非商業授權，此批資料僅供研究與論文使用。")


def cmd_survey(args):
    """各亞型在不同純度門檻下有多少 series 可用 —— 決定標註計畫前先看這個。"""
    root = Path(args.root)
    idx_path = root / "slice_index.csv"
    if not idx_path.exists():
        sys.exit("先跑 index 階段")
    print("讀標籤…"); lab = load_labels(root / "stage_2_train.csv")
    print("讀索引…"); idx = load_index(idx_path)

    series = defaultdict(list)
    for sop, row in idx.items():
        if row["series"]:
            series[row["series"]].append(sop)

    counts = {}
    for sid, sops in series.items():
        c = {t: 0 for t in SUBTYPES}
        for s_ in sops:
            for t, v in lab.get(s_, {}).items():
                c[t] += v
        counts[sid] = (c, len(sops))

    thresholds = [1.0, 0.9, 0.7, 0.5]
    print(f"\n每個 series 至少 {args.min_sdh_slices} 張該亞型陽性，"
          f"切片數 {args.min_slices}-{args.max_slices}\n")
    print(f"{'亞型':<20}" + "".join(f"{'純度>=' + str(t):>13}" for t in thresholds)
          + f"{'任意純度':>13}")
    for st in [t for t in SUBTYPES if t != "any"]:
        cells = []
        for thr in thresholds + [0.0]:
            n = 0
            for sid, (c, ns) in counts.items():
                if c[st] < args.min_sdh_slices:
                    continue
                if not (args.min_slices <= ns <= args.max_slices):
                    continue
                other = sum(c[t] for t in SUBTYPES if t not in (st, "any"))
                if c[st] / max(c[st] + other, 1) >= thr:
                    n += 1
            cells.append(n)
        print(f"{st:<20}" + "".join(f"{v:>13}" for v in cells))
    print("\n純度 1.0 = 該次掃描只被標記這一種出血。")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("index", help="掃描 DICOM 檔頭建索引（只做一次）")
    a.add_argument("--root", required=True)
    a.add_argument("--workers", type=int, default=os.cpu_count())
    a.add_argument("--restart", action="store_true", help="忽略既有索引重跑")
    a.set_defaults(func=cmd_index)

    b = sub.add_parser("select", help="挑出 SDH series 並轉成 NIfTI")
    b.add_argument("--root", required=True)
    b.add_argument("--out", default="~/桌面/ich-seg/rsna_sdh")
    b.add_argument("--min-sdh-slices", type=int, default=3,
                   help="series 內至少幾張被標為 subdural")
    b.add_argument("--max-sdh-slices", type=int, default=10**6,
                   help="上限；設小一點可挑出範圍小、模型最容易漏的病灶")
    b.add_argument("--min-spacing-z", type=float, default=0.0)
    b.add_argument("--max-spacing-z", type=float, default=99.0,
                   help="z 軸間距上限 (mm)。設 3.0 可只取薄層")
    b.add_argument("--max-spacing-sd", type=float, default=0.3,
                   help="z 間距的標準差上限 (mm)。超過代表 series 裡混了不同重建")
    b.add_argument("--sort", choices=["most-sdh", "fewest-sdh", "thinnest"],
                   default="most-sdh", help="排序方式")
    b.add_argument("--prefix", default="SDH", help="輸出檔名前綴")
    b.add_argument("--subtype", default="subdural",
                   choices=[t for t in SUBTYPES if t != "any"],
                   help="要挑哪一種亞型")
    b.add_argument("--min-purity", type=float, default=0.7,
                   help="SDH 陽性切片佔所有陽性切片的比例下限")
    b.add_argument("--min-slices", type=int, default=20)
    b.add_argument("--max-slices", type=int, default=60)
    b.add_argument("--max-series", type=int, default=60)
    b.set_defaults(func=cmd_select)

    c = sub.add_parser("survey", help="先看各亞型各有多少 series 可挑")
    c.add_argument("--root", required=True)
    c.add_argument("--min-sdh-slices", type=int, default=2)
    c.add_argument("--min-slices", type=int, default=20)
    c.add_argument("--max-slices", type=int, default=60)
    c.set_defaults(func=cmd_survey)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
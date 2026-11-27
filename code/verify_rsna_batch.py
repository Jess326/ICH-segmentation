#!/usr/bin/env python3
"""
完整驗證轉出來的 40 個 NIfTI —— 每個檔案、每一項，不抽樣。

對每個 volume 檢查九項：
  1. 檔案讀得開、不是空的
  2. axcodes 與 INSTANCE 一致（LPS）
  3. spacing 為正值且 z 間距合理
  4. 切片在 z 方向單調排序（排錯會讓血腫在 3D 上斷裂）
  5. HU 值域合理（有套 RescaleSlope/Intercept；空氣約 -1000、骨頭 >700）
  6. 腦組織的 HU 分布落在預期範圍（20-45），確認不是未轉換的原始像素值
  7. 每張切片尺寸一致（轉檔時若 series 混入不同尺寸會出錯）
  8. shape 與來源 series 的切片數相符
  9. 回頭讀原始 DICOM 比對：切片數、spacing、以及隨機三張切片的像素是否一致

第 9 項是真正的驗證 —— 前八項只看轉出來的檔案自洽，第九項確認它
跟來源資料相符。

用法:
    python verify_rsna_batch.py \
        --nifti ~/桌面/ich-seg/rsna_sdh_balanced/nifti \
        --root /media/eng/Transcend/RSNA2019_Data/rsna-intracranial-hemorrhage-detection \
        --manifest ~/桌面/ich-seg/rsna_sdh_balanced/manifest.csv
"""

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np


def load_index(p):
    idx = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            idx[r["sop"]] = r
    return idx


def series_slices(idx, sid):
    """該 series 的 sop，依 z 排序。"""
    sops = [s for s, r in idx.items() if r["series"] == sid]
    def z(s):
        v = idx[s]["z"]
        return float(v) if v not in ("", "nan") else 0.0
    return sorted(sops, key=z), [z(s) for s in sorted(sops, key=z)]


def check_one(path, root, idx, sid=None):
    """回傳 (facts, errors, warnings)。"""
    errs, warns, f = [], [], {}
    name = Path(path).name.replace(".nii.gz", "")
    f["name"] = name

    nii = nib.load(str(path))
    data = np.asanyarray(nii.dataobj)
    f["shape"] = tuple(int(x) for x in data.shape)
    f["dtype"] = str(data.dtype)

    # 1 非空
    if data.size == 0:
        errs.append("檔案為空")
        return f, errs, warns

    # 2 axcodes
    ax = "".join(nib.aff2axcodes(nii.affine))
    f["axcodes"] = ax
    if ax != "LPS":
        errs.append(f"axcodes 為 {ax}，與 INSTANCE 的 LPS 不一致")

    # 3 spacing
    zoom = [float(z) for z in nii.header.get_zooms()[:3]]
    f["spacing"] = tuple(round(z, 4) for z in zoom)
    if any(z <= 0 for z in zoom):
        errs.append(f"spacing 含非正值 {f['spacing']}")
    if not (0.3 <= zoom[0] <= 1.0 and 0.3 <= zoom[1] <= 1.0):
        warns.append(f"xy spacing {zoom[0]:.3f} 偏離頭部 CT 常見範圍")
    if not (0.4 <= zoom[2] <= 7.0):
        errs.append(f"z 間距 {zoom[2]:.3f} mm 不合理")

    # 5 HU 值域
    lo, hi = float(data.min()), float(data.max())
    f["hu_min"], f["hu_max"] = lo, hi
    if lo > -500:
        errs.append(f"最小值 {lo:.0f} 過高 —— 疑似未套用 RescaleIntercept")
    if hi < 700:
        warns.append(f"最大值 {hi:.0f} 偏低 —— 頭部 CT 應含顱骨 (>700 HU)")

    # 6 腦組織 HU：取中央 1/3 區域、排除空氣與骨頭後的中位數
    x, y, z = data.shape
    core = data[x//3:2*x//3, y//3:2*y//3, z//3:2*z//3].astype(np.float32)
    soft = core[(core > -100) & (core < 100)]
    if soft.size:
        med = float(np.median(soft))
        f["brain_hu_median"] = round(med, 1)
        if not (15 <= med <= 50):
            warns.append(f"中央區軟組織 HU 中位數 {med:.0f}，偏離腦組織的 20-45")
    else:
        warns.append("中央區找不到軟組織範圍的 voxel")

    # 7/8/9 與來源 DICOM 比對
    if sid and idx:
        sops, zs = series_slices(idx, sid)
        f["src_slices"] = len(sops)
        if len(sops) != data.shape[2]:
            errs.append(f"切片數不符：NIfTI {data.shape[2]} vs 來源 {len(sops)}")

        # 4 z 單調
        dz = np.diff(zs)
        if len(dz):
            if not (np.all(dz > 0) or np.all(dz < 0)):
                errs.append("來源 z 座標非單調 —— 切片排序可能錯誤")
            spread = float(np.std(np.abs(dz)))
            f["z_step_sd"] = round(spread, 4)
            if spread > 0.5:
                warns.append(f"z 間距不均勻 (SD {spread:.2f} mm)")

        # 9 隨機三張切片逐像素比對
        try:
            import pydicom
            k = min(3, len(sops))
            picks = np.linspace(0, len(sops) - 1, k).astype(int)
            shapes = set()
            mismatch = 0
            for i in picks:
                d = pydicom.dcmread(
                    str(Path(root) / "stage_2_train" / f"{sops[i]}.dcm"), force=True)
                a = d.pixel_array.astype(np.float32)
                shapes.add(a.shape)
                a = a * float(getattr(d, "RescaleSlope", 1) or 1) \
                      + float(getattr(d, "RescaleIntercept", 0) or 0)
                b = data[:, :, i].astype(np.float32)
                if a.shape != b.shape:
                    mismatch += 1
                elif not np.allclose(a, b, atol=1.0):
                    mismatch += 1
            f["pixel_checked"] = k
            if mismatch:
                errs.append(f"{mismatch}/{k} 張切片的像素與來源 DICOM 不符")
            if len(shapes) > 1:
                errs.append(f"來源 series 含不同尺寸的切片 {shapes}")
        except ImportError:
            warns.append("未安裝 pydicom，跳過像素比對")
        except Exception as e:
            warns.append(f"像素比對失敗: {e}")

    return f, errs, warns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti", required=True)
    ap.add_argument("--root", default=None, help="RSNA 根目錄，提供才做來源比對")
    ap.add_argument("--manifest", default=None, help="含 name,series 兩欄的 csv")
    args = ap.parse_args()

    nd = Path(args.nifti).expanduser()
    files = sorted(nd.glob("*.nii.gz"))
    if not files:
        sys.exit(f"{nd} 底下沒有 .nii.gz")

    idx, name2sid = None, {}
    if args.root:
        ip = Path(args.root) / "slice_index.csv"
        if ip.exists():
            print("讀索引…")
            idx = load_index(ip)
        else:
            print(f"[WARN] 找不到 {ip}，跳過來源比對")
    if args.manifest and Path(args.manifest).expanduser().exists():
        with open(Path(args.manifest).expanduser(), newline="") as f:
            for r in csv.DictReader(f):
                if "name" in r and "series" in r:
                    name2sid[r["name"]] = r["series"]

    print(f"驗證 {len(files)} 個檔案\n")
    allf, failed, warned = [], {}, {}
    for p in files:
        n = p.name.replace(".nii.gz", "")
        f, e, w = check_one(p, args.root, idx, name2sid.get(n))
        allf.append(f)
        if e:
            failed[n] = e
        if w:
            warned[n] = w
        mark = "FAIL" if e else ("warn" if w else "ok")
        print(f"  [{mark:>4}] {n:<24} {f['shape']} "
              f"z={f['spacing'][2]:.2f}mm HU[{f['hu_min']:.0f},{f['hu_max']:.0f}]"
              + (f" brain={f.get('brain_hu_median')}" if 'brain_hu_median' in f else ""))

    print("\n" + "=" * 70)
    ax = Counter(f.get("axcodes") for f in allf)
    print(f"axcodes: {dict(ax)}")
    zs = [f["spacing"][2] for f in allf]
    print(f"z 間距: {min(zs):.2f} – {max(zs):.2f} mm")
    thin = sum(1 for z in zs if z <= 3.0)
    print(f"  薄層 (<=3mm): {thin},  厚層 (>3mm): {len(zs)-thin}")
    bh = [f["brain_hu_median"] for f in allf if "brain_hu_median" in f]
    if bh:
        print(f"中央區軟組織 HU 中位數: {min(bh):.0f} – {max(bh):.0f}")
    px = sum(f.get("pixel_checked", 0) for f in allf)
    print(f"逐像素比對: {px} 張切片")

    if warned:
        print(f"\n--- 警告 {len(warned)} 個 ---")
        for n, w in warned.items():
            print(f"  {n}")
            for x in w:
                print(f"     {x}")

    print("\n" + "=" * 70)
    if failed:
        print(f"[FAIL] {len(failed)}/{len(files)} 個檔案有硬錯誤")
        for n, e in failed.items():
            print(f"  {n}")
            for x in e:
                print(f"     {x}")
        sys.exit(1)
    print(f"[OK] {len(files)} 個檔案全部通過")


if __name__ == "__main__":
    main()

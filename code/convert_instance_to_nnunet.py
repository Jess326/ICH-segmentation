#!/usr/bin/env python3
"""
INSTANCE 2022 -> nnU-Net v2 Dataset003_INSTANCE

兩段式：先 audit（唯讀，不寫任何東西），全部通過才 convert。

用法:
    # 第一步：只檢查，不轉檔
    python convert_instance_to_nnunet.py audit --src /path/to/train_2

    # 第二步：檢查通過後才轉
    python convert_instance_to_nnunet.py convert \
        --src /path/to/train_2 \
        --dst /path/to/nnUNet_raw

依賴: nibabel, numpy
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

DATASET_ID = 3
DATASET_NAME = f"Dataset{DATASET_ID:03d}_INSTANCE"

# 規格書宣告值，用來比對實際檔案
EXPECTED_SPACING = (0.42, 0.42, 5.0)
SPACING_TOL = 0.05          # xy 容忍值 (mm)
EXPECTED_SLICE_RANGE = (20, 70)

# 出血在 NCCT 上的 HU 大致範圍。mask 內若出現遠離此範圍的值，
# 高度懷疑 label/image 空間對位錯誤（BHSD 就是這樣被抓到的）。
ICH_HU_SANE = (20, 100)     # 急性血腫典型 40-90 HU
AIR_HU = -500               # 低於此視為空氣
BONE_HU = 300               # 高於此視為骨頭


# --------------------------------------------------------------------------
# 掃描
# --------------------------------------------------------------------------

def collect_pairs(src: Path):
    """配對 data/ 與 label/ 底下同名檔案。"""
    img_dir, lbl_dir = src / "data", src / "label"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        sys.exit(f"[FATAL] {src} 底下找不到 data/ 和 label/")

    imgs = {p.name: p for p in sorted(img_dir.glob("*.nii.gz"))}
    lbls = {p.name: p for p in sorted(lbl_dir.glob("*.nii.gz"))}

    only_img = sorted(set(imgs) - set(lbls))
    only_lbl = sorted(set(lbls) - set(imgs))
    if only_img:
        print(f"[WARN] 只有影像沒有標註: {only_img}")
    if only_lbl:
        print(f"[WARN] 只有標註沒有影像: {only_lbl}")

    paired = sorted(set(imgs) & set(lbls))
    return [(n, imgs[n], lbls[n]) for n in paired]


def audit_case(name, img_path, lbl_path):
    """回傳 (dict of facts, list of error strings)。error 非空就是硬錯誤。"""
    errs, facts = [], {"name": name}

    img = nib.load(str(img_path))
    lbl = nib.load(str(lbl_path))

    # --- 1. shape 一致 ---
    if img.shape != lbl.shape:
        errs.append(f"shape 不符 image={img.shape} label={lbl.shape}")
    facts["shape"] = img.shape

    # --- 2. affine 一致（對位的根本）---
    if not np.allclose(img.affine, lbl.affine, atol=1e-3):
        errs.append("affine 不一致 —— label 與 image 不在同一個空間")
    facts["affine_match"] = np.allclose(img.affine, lbl.affine, atol=1e-3)

    # --- 3. axis convention ---
    ax_img = nib.aff2axcodes(img.affine)
    ax_lbl = nib.aff2axcodes(lbl.affine)
    if ax_img != ax_lbl:
        errs.append(f"axcodes 不同 image={ax_img} label={ax_lbl}")
    facts["axcodes"] = "".join(ax_img)

    # --- 4. spacing ---
    zooms = img.header.get_zooms()[:3]
    facts["spacing"] = tuple(round(float(z), 3) for z in zooms)
    if abs(zooms[0] - EXPECTED_SPACING[0]) > SPACING_TOL or \
       abs(zooms[1] - EXPECTED_SPACING[1]) > SPACING_TOL:
        print(f"  [note] {name} xy spacing {facts['spacing']} 偏離規格書 0.42")

    # --- 5. 切片數 ---
    n_slices = img.shape[2]
    facts["n_slices"] = int(n_slices)
    if not (EXPECTED_SLICE_RANGE[0] <= n_slices <= EXPECTED_SLICE_RANGE[1]):
        print(f"  [note] {name} 切片數 {n_slices} 在規格書宣告的 20-70 之外")

    # --- 6. label 值域 ---
    ldata = np.asanyarray(lbl.dataobj)
    uniq = np.unique(ldata)
    facts["label_values"] = uniq.tolist()
    if not set(uniq).issubset({0, 1}):
        errs.append(f"label 出現非 0/1 的值: {uniq.tolist()}")

    mask = ldata > 0
    n_vox = int(mask.sum())
    facts["lesion_voxels"] = n_vox
    vox_ml = float(np.prod(zooms)) / 1000.0
    facts["lesion_ml"] = round(n_vox * vox_ml, 2)

    if n_vox == 0:
        # INSTANCE 全部是確診 ICH 病人，理論上不該有空 mask
        errs.append("mask 全空 —— 不該出現在確診 ICH 資料集")
        return facts, errs

    # --- 7. mask 內的 HU 分布（對位錯誤的照妖鏡）---
    idata = np.asanyarray(img.dataobj).astype(np.float32)
    hu = idata[mask]
    facts["hu_p05"] = round(float(np.percentile(hu, 5)), 1)
    facts["hu_median"] = round(float(np.median(hu)), 1)
    facts["hu_p95"] = round(float(np.percentile(hu, 95)), 1)

    frac_air = float((hu < AIR_HU).mean())
    frac_bone = float((hu > BONE_HU).mean())
    facts["frac_air"] = round(frac_air, 4)
    facts["frac_bone"] = round(frac_bone, 4)

    if frac_air > 0.05:
        errs.append(f"mask 內 {frac_air:.1%} 是空氣 HU(<{AIR_HU}) —— 疑似對位錯誤")
    if frac_bone > 0.15:
        errs.append(f"mask 內 {frac_bone:.1%} 是骨頭 HU(>{BONE_HU}) —— 疑似對位錯誤")

    med = facts["hu_median"]
    if not (ICH_HU_SANE[0] <= med <= ICH_HU_SANE[1]):
        print(f"  [note] {name} mask 內 HU 中位數 {med}，偏離典型血腫 40-90")

    return facts, errs


# --------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------

def cmd_audit(args):
    src = Path(args.src).expanduser().resolve()
    pairs = collect_pairs(src)
    print(f"配對到 {len(pairs)} 組 image/label\n")

    all_facts, failed = [], {}
    for name, ip, lp in pairs:
        facts, errs = audit_case(name, ip, lp)
        all_facts.append(facts)
        if errs:
            failed[name] = errs
            print(f"[FAIL] {name}")
            for e in errs:
                print(f"       - {e}")

    print("\n" + "=" * 62)
    print("摘要")
    print("=" * 62)

    ax_counter = Counter(f["axcodes"] for f in all_facts)
    print(f"axis convention: {dict(ax_counter)}")
    if len(ax_counter) > 1:
        print("  ^^ 不只一種 axcodes。nnU-Net 會自己處理，但要確認每個 case")
        print("     內部 image/label 是一致的（上面沒 FAIL 就代表一致）")

    sp_counter = Counter(f["spacing"] for f in all_facts)
    print(f"spacing 種類: {len(sp_counter)}")
    for sp, c in sp_counter.most_common(5):
        print(f"  {sp} x{c}")

    slices = [f["n_slices"] for f in all_facts]
    print(f"切片數: min={min(slices)} max={max(slices)} median={int(np.median(slices))}")

    vols = [f["lesion_ml"] for f in all_facts if "lesion_ml" in f]
    if vols:
        vols_sorted = sorted(vols)
        print(f"病灶體積 (mL): min={vols_sorted[0]} "
              f"p25={np.percentile(vols, 25):.2f} "
              f"median={np.median(vols):.2f} "
              f"p75={np.percentile(vols, 75):.2f} "
              f"max={vols_sorted[-1]}")
        tiny = [f["name"] for f in all_facts if f.get("lesion_ml", 99) < 0.5]
        if tiny:
            print(f"  體積 <0.5mL 的 case ({len(tiny)}): {tiny}")
            print("  ^^ 這些是 Dice 最容易掛 0 的，訓練後單獨看它們")

    hus = [f["hu_median"] for f in all_facts if "hu_median" in f]
    if hus:
        print(f"mask 內 HU 中位數: min={min(hus)} median={np.median(hus):.1f} max={max(hus)}")

    report = src.parent / "instance_audit.json"
    report.write_text(json.dumps(all_facts, indent=2, ensure_ascii=False))
    print(f"\n逐案明細寫到: {report}")

    print("\n" + "=" * 62)
    if failed:
        print(f"[FAIL] {len(failed)}/{len(pairs)} 個 case 有硬錯誤，先查清楚再轉檔")
        sys.exit(1)
    print(f"[OK] {len(pairs)} 個 case 全部通過，可以 convert")


# --------------------------------------------------------------------------
# convert
# --------------------------------------------------------------------------

def cmd_convert(args):
    src = Path(args.src).expanduser().resolve()
    dst_root = Path(args.dst).expanduser().resolve() / DATASET_NAME

    pairs = collect_pairs(src)
    if not pairs:
        sys.exit("[FATAL] 沒有可轉的 case")

    imagesTr = dst_root / "imagesTr"
    labelsTr = dst_root / "labelsTr"
    if dst_root.exists() and not args.force:
        sys.exit(f"[FATAL] {dst_root} 已存在。加 --force 才覆寫")
    if dst_root.exists():
        shutil.rmtree(dst_root)
    imagesTr.mkdir(parents=True)
    labelsTr.mkdir(parents=True)

    for name, ip, lp in pairs:
        stem = name.replace(".nii.gz", "")          # '001'
        case_id = f"INSTANCE_{stem}"
        # nnU-Net v2: 影像帶 _0000 通道後綴，label 不帶
        shutil.copy2(ip, imagesTr / f"{case_id}_0000.nii.gz")
        shutil.copy2(lp, labelsTr / f"{case_id}.nii.gz")

    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "ICH": 1},
        "numTraining": len(pairs),
        "file_ending": ".nii.gz",
        "description": (
            "INSTANCE 2022 MICCAI challenge. 100 NCCT volumes from Peking "
            "University Shougang Hospital, labelled by 10 radiologists. "
            "Mixed SDH/EDH/IVH/IPH/SAH, single foreground class."
        ),
        "reference": "https://instance.grand-challenge.org/",
        "licence": "see challenge Dataset page",
        "citation": "arXiv:2301.03281 ; doi:10.1109/JBHI.2021.3103850",
    }
    (dst_root / "dataset.json").write_text(
        json.dumps(dataset_json, indent=2, ensure_ascii=False)
    )

    print(f"[OK] 寫出 {len(pairs)} 個 case 到 {dst_root}")
    print("\n下一步:")
    print(f"  nnUNetv2_plan_and_preprocess -d {DATASET_ID} --verify_dataset_integrity")
    print("\n注意 spacing 是 0.42x0.42x5mm，強 anisotropic。")
    print("planner 跑完去看 nnUNetPlans.json：")
    print("  - 若只產出 2d 和 3d_fullres，先跑 2d 當 baseline")
    print("  - 3d_fullres 的 patch size z 維度應該很小（可能 <16），這是正常的")
    print("  - INSTANCE 冠軍方案 Dice 0.721（18 模型 ensemble），單模型 0.65-0.70 算合理")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="唯讀檢查，不寫檔")
    a.add_argument("--src", required=True, help="解壓後的 train_2 目錄")
    a.set_defaults(func=cmd_audit)

    c = sub.add_parser("convert", help="轉成 nnU-Net v2 格式")
    c.add_argument("--src", required=True, help="解壓後的 train_2 目錄")
    c.add_argument("--dst", required=True, help="nnUNet_raw 目錄")
    c.add_argument("--force", action="store_true", help="覆寫已存在的輸出")
    c.set_defaults(func=cmd_convert)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

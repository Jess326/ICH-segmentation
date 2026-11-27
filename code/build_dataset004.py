#!/usr/bin/env python3
"""
Dataset004_INSTANCEdist — 在 Dataset003 之外加一個「到顱骨距離」通道。

動機：100 個 case 的統計顯示，病灶到顱骨的中位距離 <3mm 的 10 個 case
平均 Dice 只有 0.381，其餘 90 個是 0.809。這些是 extra-axial 出血
（SDH/EDH），薄層貼壁、密度可能低於腦組織，只靠亮度學不出來。
把距離圖當額外通道，等於直接告訴模型「這個位置貼著顱骨」。

距離用實際 mm（傳 sampling），不是 voxel —— spacing 是 0.45×0.45×5mm，
z 方向差 11 倍，用 voxel 算會完全失真。

channel 0: CT（直接沿用 Dataset003 的影像）
channel 1: 到顱骨距離，截斷在 CLIP_MM

用法:
    python build_dataset004.py            # 建立
    python build_dataset004.py --check    # 只驗證已建好的資料
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

SRC_ID, DST_ID = 3, 4
SRC_NAME = "Dataset003_INSTANCE"
DST_NAME = "Dataset004_INSTANCEdist"

BONE_HU = 300      # 高於此視為顱骨
CLIP_MM = 20.0     # 距離截斷：超過 20mm 對區分 extra-axial 已無鑑別力


def skull_distance_mm(ct, spacing):
    """每個 voxel 到最近顱骨的距離，單位 mm，截斷在 CLIP_MM。"""
    bone = ct > BONE_HU
    if not bone.any():
        # 理論上不該發生（頭部 CT 一定有顱骨）
        return np.full(ct.shape, CLIP_MM, dtype=np.float32)
    dist = ndimage.distance_transform_edt(~bone, sampling=spacing)
    return np.clip(dist, 0, CLIP_MM).astype(np.float32)


def build():
    raw = Path(os.path.expandvars("$nnUNet_raw"))
    src, dst = raw / SRC_NAME, raw / DST_NAME

    if not src.is_dir():
        raise SystemExit(f"找不到 {src}")
    if dst.exists():
        raise SystemExit(f"{dst} 已存在，先刪掉或改名")

    (dst / "imagesTr").mkdir(parents=True)
    (dst / "labelsTr").mkdir(parents=True)

    imgs = sorted((src / "imagesTr").glob("*_0000.nii.gz"))
    print(f"處理 {len(imgs)} 個 case\n")

    stats = []
    for i, ip in enumerate(imgs, 1):
        case = ip.name.replace("_0000.nii.gz", "")

        nii = nib.load(str(ip))
        ct = np.asanyarray(nii.dataobj).astype(np.float32)
        spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])

        dist = skull_distance_mm(ct, spacing)

        # channel 0: CT 原樣複製（不重寫，保留原始 header 位元）
        shutil.copy2(ip, dst / "imagesTr" / f"{case}_0000.nii.gz")
        # channel 1: 距離圖，affine/header 沿用 CT 以保證對位
        nib.save(nib.Nifti1Image(dist, nii.affine, nii.header),
                 str(dst / "imagesTr" / f"{case}_0001.nii.gz"))
        shutil.copy2(src / "labelsTr" / f"{case}.nii.gz",
                     dst / "labelsTr" / f"{case}.nii.gz")

        # 順手記錄病灶處的距離，之後拿來對照 Dice
        gt = np.asanyarray(
            nib.load(str(src / "labelsTr" / f"{case}.nii.gz")).dataobj) > 0
        stats.append({
            "case": case,
            "lesion_dist_median_mm": round(float(np.median(dist[gt])), 2),
            "spacing": [round(s, 3) for s in spacing],
        })

        if i % 20 == 0:
            print(f"  {i}/{len(imgs)}")

    dataset_json = {
        "channel_names": {"0": "CT", "1": "noNorm"},
        "labels": {"background": 0, "ICH": 1},
        "numTraining": len(imgs),
        "file_ending": ".nii.gz",
        "description": (
            "INSTANCE 2022 + skull-distance channel. Channel 1 is Euclidean "
            f"distance to skull (HU>{BONE_HU}) in mm, clipped at {CLIP_MM}mm, "
            "computed with physical spacing. Motivated by systematic failure "
            "on extra-axial hemorrhage (lesion-to-skull distance <3mm: "
            "mean Dice 0.381 vs 0.809 elsewhere, n=100 5-fold CV)."
        ),
        "reference": "https://instance.grand-challenge.org/",
        "citation": "arXiv:2301.03281 ; doi:10.1109/JBHI.2021.3103850",
    }
    (dst / "dataset.json").write_text(
        json.dumps(dataset_json, indent=2, ensure_ascii=False))

    Path(os.path.expanduser("~/桌面/ich-seg/dataset004_dist_stats.json")
         ).write_text(json.dumps(stats, indent=2))

    print(f"\n[OK] {dst}")
    print("\n下一步:")
    print(f"  nnUNetv2_plan_and_preprocess -d {DST_ID} --verify_dataset_integrity")
    print(f"  nnUNetv2_train {DST_ID} 3d_fullres 0 -tr nnUNetTrainer_250epochs --npz")
    print("\n注意 channel 1 設成 noNorm —— 距離圖是物理量，不要讓 nnU-Net")
    print("套 CT 的 z-score 正規化，那會把 mm 的意義洗掉。")


def check():
    raw = Path(os.path.expandvars("$nnUNet_raw"))
    dst = raw / DST_NAME
    cases = sorted(p.name.replace("_0000.nii.gz", "")
                   for p in (dst / "imagesTr").glob("*_0000.nii.gz"))
    print(f"{len(cases)} 個 case\n")
    print(f"{'case':<16}{'CT shape':>18}{'dist shape':>18}{'affine':>9}{'病灶距離':>10}")
    bad = []
    for c in cases[:10] + cases[-3:]:
        a = nib.load(str(dst / "imagesTr" / f"{c}_0000.nii.gz"))
        b = nib.load(str(dst / "imagesTr" / f"{c}_0001.nii.gz"))
        gt = np.asanyarray(nib.load(str(dst / "labelsTr" / f"{c}.nii.gz")).dataobj) > 0
        d = np.asanyarray(b.dataobj)
        same = np.allclose(a.affine, b.affine, atol=1e-3)
        if a.shape != b.shape or not same:
            bad.append(c)
        print(f"{c:<16}{str(a.shape):>18}{str(b.shape):>18}"
              f"{'OK' if same else 'FAIL':>9}{np.median(d[gt]):>9.1f}mm")
    print(f"\n{'[OK] 全部一致' if not bad else '[FAIL] ' + str(bad)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check() if a.check else build()

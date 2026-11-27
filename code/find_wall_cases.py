#!/usr/bin/env python3
"""
找出 Dataset003 裡「貼壁」的 case，寫成清單供過採樣訓練使用。

判定條件跟先前的失敗分析一致：病灶到顱骨（HU > 300）的歐氏距離，
以物理間距計算（mm），取病灶內的中位數。<3mm 歸為貼壁組。
100 例的統計：貼壁組平均 Dice 0.381，其餘 90 例 0.809。

用法:
    python find_wall_cases.py                  # 用預設 3mm 閾值
    python find_wall_cases.py --threshold 4    # 放寬閾值看看多幾個
"""

import argparse
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

BONE_HU = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset003_INSTANCE")
    ap.add_argument("--threshold", type=float, default=3.0,
                    help="病灶-顱骨中位距離低於此值（mm）即列為貼壁")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    raw = Path(os.path.expandvars("$nnUNet_raw")) / args.dataset
    out = Path(args.out) if args.out else Path(
        os.path.expandvars("$nnUNet_preprocessed")) / args.dataset / "wall_cases.json"

    labels = sorted((raw / "labelsTr").glob("*.nii.gz"))
    if not labels:
        raise SystemExit(f"{raw}/labelsTr 底下沒有標註檔")

    rows = []
    for i, lp in enumerate(labels, 1):
        case = lp.name.replace(".nii.gz", "")
        ip = raw / "imagesTr" / f"{case}_0000.nii.gz"

        nii = nib.load(str(ip))
        img = np.asanyarray(nii.dataobj).astype(np.float32)
        gt = np.asanyarray(nib.load(str(lp)).dataobj) > 0
        if not gt.any():
            continue

        spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])
        bone = img > BONE_HU
        if not bone.any():
            continue
        dist = ndimage.distance_transform_edt(~bone, sampling=spacing)

        rows.append({
            "case": case,
            "wall_dist_mm": round(float(np.median(dist[gt])), 2),
            "voxels": int(gt.sum()),
            "hu_median": round(float(np.median(img[gt])), 1),
        })
        if i % 25 == 0:
            print(f"  {i}/{len(labels)}")

    rows.sort(key=lambda r: r["wall_dist_mm"])
    hard = [r["case"] for r in rows if r["wall_dist_mm"] < args.threshold]

    print(f"\n{len(rows)} 個 case，貼壁 <{args.threshold}mm 的有 {len(hard)} 個\n")
    print(f"{'case':<16}{'貼壁mm':>9}{'voxels':>10}{'HU':>6}")
    for r in rows[:15]:
        mark = "  <-" if r["case"] in hard else ""
        print(f"{r['case']:<16}{r['wall_dist_mm']:>9.2f}{r['voxels']:>10}{r['hu_median']:>6.0f}{mark}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"threshold_mm": args.threshold, "hard_cases": hard, "all": rows},
        indent=2, ensure_ascii=False))
    print(f"\n清單寫到: {out}")
    print(f"\n訓練時用:\n  export NNUNET_OVERSAMPLE_LIST={out}")
    print("  export NNUNET_OVERSAMPLE_FACTOR=4")
    print("  nnUNetv2_train 3 3d_fullres 0 -tr nnUNetTrainer_oversample --npz")


if __name__ == "__main__":
    main()
    
#!/usr/bin/env python3
"""
BHSD -> nnU-Net Dataset006_BHSDmulti (六類別：五種亞型各自一類)

為什麼要做這個：二元版 (Dataset005) fold 0 只有 0.59，拆開看發現
單純 SDH 的 case Dice = 0.000、單純 SAH = 0.110。BHSD 有 74% 的 case
是多型並存，二元設定下模型只要抓到共存的 IPH 就能降低 loss，沒有壓力
去學 SDH 那種薄層貼壁的形態。

六類別強迫模型在同一張影像上把 SDH 標成 5 而不是 2，不能再用
「抓到亮的就好」蒙混過關。

label 對應（沿用 BHSD 原始定義，不重新編號）:
    0 background
    1 epidural          (EDH)  extra-axial
    2 intraparenchymal  (IPH)
    3 intraventricular  (IVH)
    4 subarachnoid      (SAH)
    5 subdural          (SDH)  extra-axial

用法:
    python build_bhsd_multi.py --src ~/桌面/ich-seg/BHSD/label_192 \
                               --dst $nnUNet_raw [--exclude a.nii.gz,b.nii.gz]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

DATASET_ID = 6
DATASET_NAME = f"Dataset{DATASET_ID:03d}_BHSDmulti"

SUBTYPES = {1: "epidural", 2: "intraparenchymal", 3: "intraventricular",
            4: "subarachnoid", 5: "subdural"}
MIN_VOXELS = 10

# 與 Dataset005 一致：audit 抓到 affine 不一致的四個
DEFAULT_EXCLUDE = (
    "ID_089596a9_ID_ea71b57820.nii.gz,"
    "ID_727c946e_ID_e1fd84171a.nii.gz,"
    "ID_88dbe13f_ID_01c5078fbf.nii.gz,"
    "ID_cb4c887c_ID_ec2a4643f3.nii.gz"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="BHSD/label_192 目錄")
    ap.add_argument("--dst", required=True, help="nnUNet_raw 目錄")
    ap.add_argument("--exclude", default=DEFAULT_EXCLUDE)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser().resolve() / DATASET_NAME
    excl = {x.strip() for x in args.exclude.split(",") if x.strip()}

    img_dir, lbl_dir = src / "images", src / "ground truths"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        sys.exit(f"[FATAL] {src} 底下要有 images/ 和 'ground truths/'")

    names = sorted(set(p.name for p in img_dir.glob("*.nii.gz"))
                   & set(p.name for p in lbl_dir.glob("*.nii.gz")))
    names = [n for n in names if n not in excl]
    print(f"排除 {len(excl)} 個，處理 {len(names)} 個 case\n")

    if dst.exists() and not args.force:
        sys.exit(f"[FATAL] {dst} 已存在，加 --force 覆寫")
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "imagesTr").mkdir(parents=True)
    (dst / "labelsTr").mkdir(parents=True)

    # 用跟 Dataset005 相同的編號規則，方便逐案對照
    per_type_cases = {v: 0 for v in SUBTYPES}
    per_type_vox = {v: 0 for v in SUBTYPES}
    mapping, kept, skipped = {}, 0, []

    for name in names:
        lbl = nib.load(str(lbl_dir / name))
        ld = np.asanyarray(lbl.dataobj)

        out = np.zeros(ld.shape, dtype=np.uint8)
        present = []
        for v in SUBTYPES:
            m = ld == v
            n = int(m.sum())
            if n >= MIN_VOXELS:
                out[m] = v               # 保留亞型編號，不二元化
                present.append(v)
                per_type_cases[v] += 1
                per_type_vox[v] += n

        if not present:
            skipped.append(name)
            continue

        cid = f"BHSD_{kept:03d}"
        mapping[cid] = {"file": name, "subtypes": present}
        shutil.copy2(img_dir / name, dst / "imagesTr" / f"{cid}_0000.nii.gz")
        nib.save(nib.Nifti1Image(out, lbl.affine, lbl.header),
                 str(dst / "labelsTr" / f"{cid}.nii.gz"))
        kept += 1

    if skipped:
        print(f"跳過 {len(skipped)} 個沒有有效病灶的 case")

    labels = {"background": 0}
    labels.update({SUBTYPES[v]: v for v in sorted(SUBTYPES)})

    (dst / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "CT"},
        "labels": labels,
        "numTraining": kept,
        "file_ending": ".nii.gz",
        "description": (
            "BHSD with all five hemorrhage subtypes as separate classes. "
            "Motivation: the binarised version (Dataset005) scored 0.000 Dice "
            "on SDH-only cases — with 74% of cases containing multiple "
            "subtypes, binary supervision lets the model satisfy the loss by "
            "finding the co-occurring IPH alone. Subtype labels force it to "
            "distinguish thin extra-axial collections from dense parenchymal "
            "clots."),
        "reference": "https://huggingface.co/datasets/WuBiao/BHSD",
        "licence": "see repo — terms are inconsistent across sources",
    }, indent=2, ensure_ascii=False))

    # 存對照表，之後按亞型分析結果要用
    (dst / "case_mapping.json").write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False))

    print(f"\n[OK] 寫出 {kept} 個 case 到 {dst}\n")
    print(f"{'亞型':<20}{'case數':>8}{'總voxel':>12}")
    for v in sorted(SUBTYPES):
        print(f"{SUBTYPES[v]:<20}{per_type_cases[v]:>8}{per_type_vox[v]:>12}")

    print("\n下一步:")
    print(f"  nnUNetv2_plan_and_preprocess -d {DATASET_ID} --verify_dataset_integrity")
    print(f"  nnUNetv2_train {DATASET_ID} 3d_fullres 0 -tr nnUNetTrainer_250epochs --npz")
    print("\n驗證結果會分別報 5 個前景類別的 Dice —— 直接看 label 5 (subdural)")
    print("跟 Dataset005 二元版的 SDH 表現比較。")


if __name__ == "__main__":
    main()
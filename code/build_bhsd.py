#!/usr/bin/env python3
"""
BHSD -> nnU-Net Dataset005_BHSD (二元：任何出血亞型都算前景)

跟之前 Dataset002 的關鍵差別：那次只留 label 2 (IPH)、其他四型當背景，
等於教模型「SDH 不是出血」。這次全部保留。

audit 會按亞型分開統計 mask 內的 HU —— 這是抓 label/image 對位錯誤的
照妖鏡（八月那次有 11 個 case Dice 掛 0，fingerprint 顯示 mask 混進
空氣和骨頭）。急性血腫是 40-90 HU；如果某個 case 的 mask 大量落在
空氣或骨頭的範圍，就是對位歪了。

用法:
    python build_bhsd.py audit   --src ~/桌面/ich-seg/BHSD/label_192
    python build_bhsd.py convert --src ~/桌面/ich-seg/BHSD/label_192 \
                                 --dst $nnUNet_raw [--exclude 檔名,檔名]
"""

import argparse
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

DATASET_ID = 5
DATASET_NAME = f"Dataset{DATASET_ID:03d}_BHSD"

SUBTYPES = {1: "epidural", 2: "intraparenchymal", 3: "intraventricular",
            4: "subarachnoid", 5: "subdural"}
EXTRA_AXIAL = {1, 5}          # 貼著顱骨的那兩型，本專案的關鍵族群

MIN_VOXELS = 10               # 少於此視為標註雜訊
AIR_HU, BONE_HU = -500, 300
ICH_HU_SANE = (20, 100)


def pairs(src: Path):
    img_dir, lbl_dir = src / "images", src / "ground truths"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        sys.exit(f"[FATAL] {src} 底下要有 images/ 和 'ground truths/'")
    imgs = {p.name: p for p in sorted(img_dir.glob("*.nii.gz"))}
    lbls = {p.name: p for p in sorted(lbl_dir.glob("*.nii.gz"))}
    only = (set(imgs) ^ set(lbls))
    if only:
        print(f"[WARN] {len(only)} 個檔案沒有配對: {sorted(only)[:5]}")
    return [(n, imgs[n], lbls[n]) for n in sorted(set(imgs) & set(lbls))]


def audit_case(name, ip, lp):
    errs, facts = [], {"name": name}
    img, lbl = nib.load(str(ip)), nib.load(str(lp))

    if img.shape != lbl.shape:
        errs.append(f"shape 不符 {img.shape} vs {lbl.shape}")
        return facts, errs
    if not np.allclose(img.affine, lbl.affine, atol=1e-3):
        errs.append("affine 不一致 — label 與 image 不在同一空間")

    ax_i, ax_l = nib.aff2axcodes(img.affine), nib.aff2axcodes(lbl.affine)
    if ax_i != ax_l:
        errs.append(f"axcodes 不同 {ax_i} vs {ax_l}")
    facts["axcodes"] = "".join(ax_i)
    facts["spacing"] = tuple(round(float(z), 3) for z in img.header.get_zooms()[:3])

    ld = np.asanyarray(lbl.dataobj)
    idata = np.asanyarray(img.dataobj).astype(np.float32)

    present, per_type = {}, {}
    for v in np.unique(ld):
        v = int(v)
        if v == 0:
            continue
        if v not in SUBTYPES:
            errs.append(f"未知的 label 值 {v}")
            continue
        m = ld == v
        n = int(m.sum())
        if n < MIN_VOXELS:
            continue
        hu = idata[m]
        present[v] = n
        per_type[v] = {
            "voxels": n,
            "hu_median": round(float(np.median(hu)), 1),
            "frac_air": round(float((hu < AIR_HU).mean()), 4),
            "frac_bone": round(float((hu > BONE_HU).mean()), 4),
        }

    facts["subtypes"] = present
    facts["per_type"] = per_type

    if not present:
        errs.append("沒有任何 >=10 voxel 的病灶")
        return facts, errs

    allm = ld > 0
    hu_all = idata[allm]
    facts["total_voxels"] = int(allm.sum())
    facts["hu_median_all"] = round(float(np.median(hu_all)), 1)

    fa = float((hu_all < AIR_HU).mean())
    fb = float((hu_all > BONE_HU).mean())
    facts["frac_air"], facts["frac_bone"] = round(fa, 4), round(fb, 4)
    if fa > 0.05:
        errs.append(f"mask 內 {fa:.1%} 是空氣 HU — 疑似對位錯誤")
    if fb > 0.15:
        errs.append(f"mask 內 {fb:.1%} 是骨頭 HU — 疑似對位錯誤")

    return facts, errs


def cmd_audit(args):
    src = Path(args.src).expanduser().resolve()
    ps = pairs(src)
    print(f"配對到 {len(ps)} 組\n")

    facts_all, failed = [], {}
    for name, ip, lp in ps:
        f, e = audit_case(name, ip, lp)
        facts_all.append(f)
        if e:
            failed[name] = e
            print(f"[FAIL] {name}")
            for x in e:
                print(f"       - {x}")

    print("\n" + "=" * 64)
    print("摘要")
    print("=" * 64)

    print(f"axcodes: {dict(Counter(f.get('axcodes') for f in facts_all))}")
    sp = Counter(f.get("spacing") for f in facts_all)
    print(f"spacing 種類: {len(sp)}")
    for s, c in sp.most_common(5):
        print(f"  {s} x{c}")

    print(f"\n{'亞型':<20}{'case數':>8}{'HU中位數':>12}{'可疑case':>10}")
    for v, nm in SUBTYPES.items():
        cases = [f for f in facts_all if v in f.get("per_type", {})]
        if not cases:
            print(f"{nm:<20}{0:>8}")
            continue
        hus = [f["per_type"][v]["hu_median"] for f in cases]
        sus = [f["name"] for f in cases
               if f["per_type"][v]["frac_air"] > 0.05
               or f["per_type"][v]["frac_bone"] > 0.15]
        mark = "  <- extra-axial" if v in EXTRA_AXIAL else ""
        print(f"{nm:<20}{len(cases):>8}{np.median(hus):>12.1f}{len(sus):>10}{mark}")

    n_multi = sum(1 for f in facts_all if len(f.get("subtypes", {})) > 1)
    print(f"\n多型並存的 case: {n_multi}/{len(facts_all)}")

    ea = [f["name"] for f in facts_all
          if EXTRA_AXIAL & set(f.get("per_type", {}))]
    print(f"含 extra-axial (EDH/SDH) 的 case: {len(ea)}")

    rep = src.parent / "bhsd_audit.json"
    rep.write_text(json.dumps(facts_all, indent=2, ensure_ascii=False))
    print(f"\n逐案明細: {rep}")

    print("\n" + "=" * 64)
    if failed:
        print(f"[FAIL] {len(failed)}/{len(ps)} 個 case 有問題")
        print("轉檔時用 --exclude 排除它們，或先查清楚原因")
        print("  --exclude " + ",".join(sorted(failed)))
        sys.exit(1)
    print(f"[OK] {len(ps)} 個全部通過")


def cmd_convert(args):
    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser().resolve() / DATASET_NAME
    excl = set(x.strip() for x in args.exclude.split(",") if x.strip())

    ps = [p for p in pairs(src) if p[0] not in excl]
    if excl:
        print(f"排除 {len(excl)} 個 case，剩 {len(ps)}")

    if dst.exists() and not args.force:
        sys.exit(f"[FATAL] {dst} 已存在，加 --force 覆寫")
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "imagesTr").mkdir(parents=True)
    (dst / "labelsTr").mkdir(parents=True)

    kept, skipped = 0, []
    for name, ip, lp in ps:
        lbl = nib.load(str(lp))
        ld = np.asanyarray(lbl.dataobj)

        # 二元化：任何 >=10 voxel 的亞型都算前景
        out = np.zeros(ld.shape, dtype=np.uint8)
        for v in SUBTYPES:
            m = ld == v
            if m.sum() >= MIN_VOXELS:
                out[m] = 1
        if out.sum() == 0:
            skipped.append(name)
            continue

        cid = f"BHSD_{kept:03d}"
        shutil.copy2(ip, dst / "imagesTr" / f"{cid}_0000.nii.gz")
        nib.save(nib.Nifti1Image(out, lbl.affine, lbl.header),
                 str(dst / "labelsTr" / f"{cid}.nii.gz"))
        kept += 1

    if skipped:
        print(f"跳過 {len(skipped)} 個沒有有效病灶的 case")

    (dst / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "ICH": 1},
        "numTraining": kept,
        "file_ending": ".nii.gz",
        "description": (
            "BHSD (Brain Hemorrhage Segmentation Dataset), 192 pixel-annotated "
            "volumes, binarised: ALL five subtypes (EDH/IPH/IVH/SAH/SDH) are "
            "foreground. Unlike an earlier IPH-only conversion, extra-axial "
            "bleeds are not relabelled as background."),
        "reference": "https://huggingface.co/datasets/WuBiao/BHSD",
        "licence": "see repo — terms are inconsistent across sources",
    }, indent=2, ensure_ascii=False))

    print(f"\n[OK] 寫出 {kept} 個 case 到 {dst}")
    print(f"\n  nnUNetv2_plan_and_preprocess -d {DATASET_ID} --verify_dataset_integrity")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit");  a.add_argument("--src", required=True); a.set_defaults(func=cmd_audit)
    c = sub.add_parser("convert")
    c.add_argument("--src", required=True)
    c.add_argument("--dst", required=True)
    c.add_argument("--exclude", default="")
    c.add_argument("--force", action="store_true")
    c.set_defaults(func=cmd_convert)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

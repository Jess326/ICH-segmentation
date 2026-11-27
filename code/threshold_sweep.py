#!/usr/bin/env python3
"""
門檻掃描：看降低前景機率門檻能不能救回亞急性血腫的 case。

軸順序處理：nnU-Net 存的 .npz probabilities 是 (C, Z, Y, X)，
NIfTI 是 (X, Y, Z)。用 nnU-Net 自己寫出來的 .nii.gz 當校準基準，
確認轉換正確之後才往下算，不用猜。

用法:
    python threshold_sweep.py --pred_dir ~/桌面/ich-seg/thr_test/out
"""

import argparse
import glob
import os

import nibabel as nib
import numpy as np


def dice(gt, pr):
    denom = gt.sum() + pr.sum()
    return 2.0 * (gt & pr).sum() / denom if denom else 0.0


def load_prob_as_nifti_axes(npz_path, ref_shape):
    """把 (C,Z,Y,X) 的機率陣列轉成跟 NIfTI 相同的 (X,Y,Z)。

    不猜：試所有可能的軸排列，取 shape 對得上的那個。
    """
    p = np.load(npz_path)["probabilities"]
    fg = p[1]                       # 前景通道 -> 3D

    if fg.shape == ref_shape:
        return fg

    # (Z,Y,X) -> (X,Y,Z) 是最常見的情況
    cand = np.transpose(fg, (2, 1, 0))
    if cand.shape == ref_shape:
        return cand

    for axes in [(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1)]:
        cand = np.transpose(fg, axes)
        if cand.shape == ref_shape:
            return cand

    raise ValueError(f"機率陣列 {fg.shape} 轉不出 {ref_shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--labels_dir",
                    default=os.path.expandvars(
                        "$nnUNet_raw/Dataset003_INSTANCE/labelsTr"))
    ap.add_argument("--thresholds", default="0.5,0.4,0.3,0.25,0.2,0.15,0.1")
    args = ap.parse_args()

    pred_dir = os.path.expanduser(args.pred_dir)
    thrs = [float(t) for t in args.thresholds.split(",")]

    npzs = sorted(glob.glob(os.path.join(pred_dir, "*.npz")))
    if not npzs:
        raise SystemExit(f"{pred_dir} 底下沒有 .npz，predict 時要加 --save_probabilities")

    for f in npzs:
        case = os.path.basename(f).replace(".npz", "")
        gt_path = os.path.join(args.labels_dir, case + ".nii.gz")
        nii_path = os.path.join(pred_dir, case + ".nii.gz")

        gt = np.asanyarray(nib.load(gt_path).dataobj) > 0
        prob = load_prob_as_nifti_axes(f, gt.shape)

        # 校準：用 nnU-Net 自己的輸出驗證軸順序沒搞錯
        ref = np.asanyarray(nib.load(nii_path).dataobj) > 0
        d_ref = dice(gt, ref)
        d_thr50 = dice(gt, prob > 0.5)
        ok = abs(d_ref - d_thr50) < 0.02

        # 病灶密度，判斷急性/亞急性
        img_path = os.path.expandvars(
            f"$nnUNet_raw/Dataset003_INSTANCE/imagesTr/{case}_0000.nii.gz")
        hu = np.asanyarray(nib.load(img_path).dataobj).astype(np.float32)[gt]

        print(f"\n=== {case} ===")
        print(f"    gt {int(gt.sum())} voxels, HU median {np.median(hu):.0f} "
              f"(p05 {np.percentile(hu,5):.0f}, p95 {np.percentile(hu,95):.0f})")
        print(f"    軸順序校準: nnU-Net輸出 dice={d_ref:.3f}, "
              f"本腳本thr=0.5 dice={d_thr50:.3f}  {'OK' if ok else '!! 不一致，下面數字不可信'}")
        print(f"    {'thr':>6} {'dice':>8} {'pred_vox':>10} {'漏掉%':>8} {'多抓%':>8}")

        for t in thrs:
            pr = prob > t
            d = dice(gt, pr)
            miss = (gt & ~pr).sum() / gt.sum() * 100
            extra = (pr & ~gt).sum() / gt.sum() * 100
            print(f"    {t:>6.2f} {d:>8.3f} {int(pr.sum()):>10} "
                  f"{miss:>7.1f}% {extra:>7.1f}%")

        print(f"    模型在真實病灶內的機率: "
              f"median {np.median(prob[gt]):.3f}, "
              f"p75 {np.percentile(prob[gt],75):.3f}, "
              f"max {prob[gt].max():.3f}")


if __name__ == "__main__":
    main()

"""Dataset005: 多視窗三通道。ch0 原始HU(CT正規化) / ch1 硬膜下視窗 / ch2 窄視窗"""
import nibabel as nib, numpy as np, json, shutil, os
from pathlib import Path

SRC = Path(os.path.expanduser('~/桌面/ich-seg/nnUNet_raw/Dataset003_INSTANCE'))
DST = Path(os.path.expanduser('~/桌面/ich-seg/nnUNet_raw/Dataset008_INSTANCE_MW'))
WINDOWS = {1: (50, 200), 2: (40, 40)}        # ch: (level, width)

for sub in ['imagesTr', 'labelsTr']:
    (DST / sub).mkdir(parents=True, exist_ok=True)

cases = sorted(p.name.replace('_0000.nii.gz', '') for p in (SRC / 'imagesTr').glob('*_0000.nii.gz'))
assert len(cases) == 100, f'只找到 {len(cases)} 例，預期 100'

for i, cid in enumerate(cases, 1):
    img = nib.load(SRC / 'imagesTr' / f'{cid}_0000.nii.gz')
    v = np.asanyarray(img.dataobj).astype(np.float32)
    # ch0：原封不動，交給 nnU-Net 的 CT 正規化
    nib.save(img, DST / 'imagesTr' / f'{cid}_0000.nii.gz')
    # ch1/ch2：視窗化到 [0,1]，標記 noNorm 讓 nnU-Net 不要再動它
    for ch, (lvl, wid) in WINDOWS.items():
        lo, hi = lvl - wid / 2, lvl + wid / 2
        w = np.clip((v - lo) / (hi - lo), 0, 1).astype(np.float32)
        nib.save(nib.Nifti1Image(w, img.affine, img.header),
                 DST / 'imagesTr' / f'{cid}_{ch:04d}.nii.gz')
    shutil.copy(SRC / 'labelsTr' / f'{cid}.nii.gz', DST / 'labelsTr' / f'{cid}.nii.gz')
    if i % 20 == 0: print(f'  {i}/{len(cases)}')

json.dump({
    "channel_names": {"0": "CT", "1": "noNorm", "2": "noNorm"},
    "labels": {"background": 0, "hemorrhage": 1},
    "numTraining": len(cases),
    "file_ending": ".nii.gz",
    "description": "INSTANCE2022 multi-window: raw / subdural W200L50 / narrow W40L40"
}, open(DST / 'dataset.json', 'w'), indent=2, ensure_ascii=False)

# 驗證：通道數、值域、與 label 對位
import random
for cid in random.sample(cases, 5):
    fs = sorted((DST / 'imagesTr').glob(f'{cid}_*.nii.gz'))
    a = nib.load(DST / 'labelsTr' / f'{cid}.nii.gz')
    ok = len(fs) == 3
    for f in fs:
        b = nib.load(f)
        ok &= b.shape == a.shape and np.allclose(b.affine, a.affine, atol=1e-3)
    r1 = np.asanyarray(nib.load(DST/'imagesTr'/f'{cid}_0001.nii.gz').dataobj)
    print(f'{cid}  通道{len(fs)}  對位{"OK" if ok else "FAIL"}  ch1值域[{r1.min():.2f},{r1.max():.2f}]')
print(f'\n完成：{DST}')

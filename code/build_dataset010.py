"""Dataset010 = INSTANCE 100 + RSNA正常 100 + BHSD含SDH（僅作訓練資料）"""
import nibabel as nib, numpy as np, json, shutil
from pathlib import Path
H=Path.home()/'桌面/ich-seg'
SRC=H/'nnUNet_raw/Dataset009_INSTANCE_NORM'
B=H/'nnUNet_raw/Dataset005_BHSD'
DST=H/'nnUNet_raw/Dataset010_MERGED'
for s in ['imagesTr','labelsTr']: (DST/s).mkdir(parents=True, exist_ok=True)

n=0
for p in sorted((SRC/'imagesTr').glob('*_0000.nii.gz')):
    cid=p.name.replace('_0000.nii.gz','')
    shutil.copy(p, DST/'imagesTr'/p.name)
    shutil.copy(SRC/'labelsTr'/f'{cid}.nii.gz', DST/'labelsTr'/f'{cid}.nii.gz')
    n+=1
print(f'沿用 Dataset009 {n} 例')

bh=json.load(open('bhsd_sdh_cases.json'))
got=[]; skipped=0
for cid in bh:
    src=B/'imagesTr'/f'{cid}_0000.nii.gz'
    if not src.exists(): continue
    img=nib.load(src); sz=img.header.get_zooms()[:3]
    if not (4.0 <= sz[2] <= 6.5):          # 只保留與 INSTANCE 相近的層距
        skipped+=1; continue
    new=f'BHSD_{len(got)+1:03d}'
    shutil.copy(src, DST/'imagesTr'/f'{new}_0000.nii.gz')
    lab=nib.load(B/'labelsTr'/f'{cid}.nii.gz')
    m=(np.asanyarray(lab.dataobj)>0).astype(np.uint8)   # 轉二元
    out=nib.Nifti1Image(m, lab.affine)
    out.header.set_zooms(lab.header.get_zooms()[:3])
    nib.save(out, DST/'labelsTr'/f'{new}.nii.gz')
    got.append(new)
print(f'加入 BHSD {len(got)} 例（因層距不符濾掉 {skipped} 例）')
json.dump(got, open('bhsd_added.json','w'))

json.dump({"channel_names":{"0":"CT"},
           "labels":{"background":0,"hemorrhage":1},
           "numTraining":n+len(got),
           "file_ending":".nii.gz",
           "description":"INSTANCE + RSNA normals + BHSD(SDH, 4-6.5mm) binary"},
          open(DST/'dataset.json','w'), indent=2, ensure_ascii=False)

# 驗證
import random
all_c=[p.name.replace('_0000.nii.gz','') for p in (DST/'imagesTr').glob('*_0000.nii.gz')]
bad=0
for cid in random.sample(all_c, 8):
    a=nib.load(DST/'labelsTr'/f'{cid}.nii.gz'); b=nib.load(DST/'imagesTr'/f'{cid}_0000.nii.gz')
    d=np.asanyarray(a.dataobj)
    ok = a.shape==b.shape and np.allclose(a.affine,b.affine,atol=1e-3) and set(np.unique(d))<={0,1}
    bad += not ok
    print(f'{cid:<14} {"OK" if ok else "FAIL"}  前景 {int((d>0).sum())}vox')
print(f'\n總計 {n+len(got)} 例  異常 {bad}  -> {DST}')
print(f'影像 {len(list((DST/"imagesTr").glob("*.nii.gz")))}  標註 {len(list((DST/"labelsTr").glob("*.nii.gz")))}')

"""Dataset009: INSTANCE 100 例(有出血) + RSNA 100 例(正常, 標註全零)"""
import nibabel as nib, numpy as np, json, shutil
from pathlib import Path

H   = Path.home()/'桌面/ich-seg'
SRC = H/'nnUNet_raw/Dataset003_INSTANCE'
NRM = H/'rsna_normals/nifti'
DST = H/'nnUNet_raw/Dataset009_INSTANCE_NORM'
for s in ['imagesTr','labelsTr']: (DST/s).mkdir(parents=True, exist_ok=True)

# --- 有出血案例：直接複製 ---
inst=sorted(p.name.replace('_0000.nii.gz','') for p in (SRC/'imagesTr').glob('*_0000.nii.gz'))
for cid in inst:
    shutil.copy(SRC/'imagesTr'/f'{cid}_0000.nii.gz', DST/'imagesTr'/f'{cid}_0000.nii.gz')
    shutil.copy(SRC/'labelsTr'/f'{cid}.nii.gz',      DST/'labelsTr'/f'{cid}.nii.gz')
print(f'有出血 {len(inst)} 例')

# --- 正常案例：複製影像，產生全零標註 ---
norm=[]
for p in sorted(NRM.glob('NORM_*_0000.nii.gz')):
    cid=p.name.replace('_0000.nii.gz','')
    img=nib.load(p)
    shutil.copy(p, DST/'imagesTr'/p.name)
    z=nib.Nifti1Image(np.zeros(img.shape, np.uint8), img.affine)
    z.header.set_zooms(img.header.get_zooms()[:3])
    nib.save(z, DST/'labelsTr'/f'{cid}.nii.gz')
    norm.append(cid)
print(f'正常   {len(norm)} 例')

json.dump({"channel_names":{"0":"CT"},
           "labels":{"background":0,"hemorrhage":1},
           "numTraining":len(inst)+len(norm),
           "file_ending":".nii.gz",
           "description":"INSTANCE2022 (100 positive) + RSNA normals (100 negative, empty labels)"},
          open(DST/'dataset.json','w'), indent=2, ensure_ascii=False)

# --- 驗證 ---
import random
bad=[]
for cid in random.sample(inst,3)+random.sample(norm,3):
    a=nib.load(DST/'labelsTr'/f'{cid}.nii.gz'); b=nib.load(DST/'imagesTr'/f'{cid}_0000.nii.gz')
    d=np.asanyarray(a.dataobj)
    ok = a.shape==b.shape and np.allclose(a.affine,b.affine,atol=1e-3)
    exp = 0 if cid.startswith('NORM') else 1
    if not ok or (d>0).any()!=bool(exp): bad.append(cid)
    print(f'{cid:<16} 對位{"OK" if ok else "FAIL"}  前景{int((d>0).sum())}vox')
print(f'\n異常 {len(bad)} 例 -> {DST}')
print(f'影像 {len(list((DST/"imagesTr").glob("*.nii.gz")))}  標註 {len(list((DST/"labelsTr").glob("*.nii.gz")))}')

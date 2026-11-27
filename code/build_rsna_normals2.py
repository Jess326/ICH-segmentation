"""再挑 200 例 RSNA 正常案例（跳過已用過的區段），僅作訓練資料"""
import pandas as pd, pydicom, nibabel as nib, numpy as np, json
from pathlib import Path
ROOT=Path('/media/eng/Transcend/RSNA2019_Data/rsna-intracranial-hemorrhage-detection')
DCM=ROOT/'stage_2_train'
OUT=Path.home()/'桌面/ich-seg/rsna_normals2/nifti'; OUT.mkdir(parents=True, exist_ok=True)
N_WANT, SKIP = 200, 4000

idx=pd.read_csv(ROOT/'slice_index.csv')
lab=pd.read_csv(ROOT/'stage_2_train.csv')
p=lab['ID'].str.rsplit('_',n=1,expand=True); lab['sop'],lab['sub']=p[0],p[1]
w=lab.pivot_table(index='sop',columns='sub',values='Label',aggfunc='max')
m=idx.merge(w['any'].rename('any'),left_on='sop',right_index=True,how='inner')
g=m.groupby('series')['any'].agg(['max','size'])
cand=g[(g['max']==0)&g['size'].between(20,40)].index.tolist()[SKIP:]
print(f'候選 {len(cand)} 例（已跳過前 {SKIP} 例）')

used=set()
mf=Path.home()/'桌面/ich-seg/rsna_normals_test/manifest.csv'
if mf.exists():
    used=set(pd.read_csv(mf)['series']); print(f'排除測試集已用 {len(used)} 例')

def po(s):
    s=str(s); q=DCM/(s if s.endswith('.dcm') else f'{s}.dcm')
    return q if q.exists() else DCM/f'ID_{s}.dcm'

rows=[]; ok=skip=0
for ser in cand:
    if ok>=N_WANT: break
    if ser in used: continue
    try:
        ds=[pydicom.dcmread(po(s)) for s in m[m['series']==ser]['sop']]
        ds.sort(key=lambda d: float(d.ImagePositionPatient[2]))
        z=np.array([float(d.ImagePositionPatient[2]) for d in ds])
        py,px=[float(v) for v in ds[0].PixelSpacing]
    except Exception:
        skip+=1; continue
    dz=np.diff(z)
    if (len(set(np.round(z,2)))!=len(z) or dz.std()>0.3 or not (4.0<=abs(dz.mean())<=6.0)
        or len({d.Rows for d in ds})!=1 or len({d.Columns for d in ds})!=1):
        skip+=1; continue
    try:
        vol=np.stack([d.pixel_array.astype(np.float32)*float(getattr(d,'RescaleSlope',1))
                      +float(getattr(d,'RescaleIntercept',0)) for d in ds], axis=-1)
    except Exception:
        skip+=1; continue
    ok+=1
    aff=np.diag([-px,-py,abs(dz.mean()),1.0])
    aff[:3,3]=[-float(ds[0].ImagePositionPatient[0]),-float(ds[0].ImagePositionPatient[1]),z[0]]
    nib.save(nib.Nifti1Image(vol,aff), OUT/f'NORM2_{ok:03d}_0000.nii.gz')
    rows.append({'name':f'NORM2_{ok:03d}','series':ser,'n_slices':len(ds),'spacing_z':round(abs(dz.mean()),3)})
    if ok%50==0: print(f'  轉好 {ok} (跳過 {skip})')
pd.DataFrame(rows).to_csv(Path.home()/'桌面/ich-seg/rsna_normals2/manifest.csv', index=False)
print(f'\n完成 {ok} 例，跳過 {skip} -> {OUT}')

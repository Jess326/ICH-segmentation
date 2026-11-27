"""挑 RSNA 無出血案例並轉 NIfTI，用於量測特異度"""
import sys, numpy as np, pandas as pd, pydicom, nibabel as nib
from pathlib import Path

ROOT = Path('/media/eng/Transcend/RSNA2019_Data/rsna-intracranial-hemorrhage-detection')
DCM  = ROOT / 'stage_2_train'
OUT  = Path.home() / '桌面/ich-seg/rsna_normals_test/nifti'
N_WANT, MIN_SL, MAX_SL, SP_LO, SP_HI = 100, 20, 40, 4.0, 6.0

idx = pd.read_csv(ROOT / 'slice_index.csv')
print('索引', len(idx), '列  sop 範例:', idx['sop'].iloc[0])

lab = pd.read_csv(ROOT / 'stage_2_train.csv')
print('標籤', len(lab), '列  ID 範例:', lab['ID'].iloc[0])
parts = lab['ID'].str.rsplit('_', n=1, expand=True)
lab['sop'], lab['sub'] = parts[0], parts[1]
wide = lab.pivot_table(index='sop', columns='sub', values='Label', aggfunc='max')
print('亞型欄位:', list(wide.columns))

m = idx.merge(wide['any'].rename('any'), left_on='sop', right_index=True, how='inner')
print(f'成功對上 {len(m)}/{len(idx)} 列')
if len(m) < len(idx) * 0.5:
    sys.exit('對不上，sop 格式不一致 — 把上面兩個範例貼給我')

g = m.groupby('series')['any'].agg(['max', 'size'])
cand = g[(g['max'] == 0) & g['size'].between(MIN_SL, MAX_SL)].index.tolist()
cand = cand[2000:]   # 跳過訓練用過的區段
print(f'\n全陰性且切片數 {MIN_SL}-{MAX_SL} 的 series: {len(cand)}')

def path_of(sop):
    s = str(sop)
    p = DCM / (s if s.endswith('.dcm') else f'{s}.dcm')
    return p if p.exists() else DCM / f'ID_{s}.dcm'

if not path_of(m['sop'].iloc[0]).exists():
    sys.exit(f'找不到 DICOM: {path_of(m["sop"].iloc[0])} — 貼 ls {DCM} | head -3 給我')

OUT.mkdir(parents=True, exist_ok=True)
ok = skip = 0
for ser in cand:
    if ok >= N_WANT: break
    sops = m[m['series'] == ser]['sop'].tolist()
    try:
        ds = [pydicom.dcmread(path_of(s)) for s in sops]
        ds.sort(key=lambda d: float(d.ImagePositionPatient[2]))
        z = np.array([float(d.ImagePositionPatient[2]) for d in ds])
        py, px = [float(v) for v in ds[0].PixelSpacing]
    except Exception:
        skip += 1; continue
    dz = np.diff(z)
    if (len(set(np.round(z, 2))) != len(z) or dz.std() > 0.3
            or not (SP_LO <= abs(dz.mean()) <= SP_HI)
            or len({d.Rows for d in ds}) != 1 or len({d.Columns for d in ds}) != 1):
        skip += 1; continue
    try:
        vol = np.stack([d.pixel_array.astype(np.float32) *
                        float(getattr(d, 'RescaleSlope', 1)) +
                        float(getattr(d, 'RescaleIntercept', 0)) for d in ds], axis=-1)
    except Exception:
        skip += 1; continue
    ok += 1
    aff = np.diag([-px, -py, abs(dz.mean()), 1.0])
    aff[:3, 3] = [-float(ds[0].ImagePositionPatient[0]),
                  -float(ds[0].ImagePositionPatient[1]), z[0]]
    nib.save(nib.Nifti1Image(vol, aff), OUT / f'NTEST_{ok:03d}_0000.nii.gz')
    if ok % 20 == 0: print(f'  轉好 {ok}  (跳過 {skip})')

print(f'\n完成 {ok} 例，跳過 {skip} 例 -> {OUT}')

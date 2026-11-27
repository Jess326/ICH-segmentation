import json, glob, os, sys
import numpy as np, nibabel as nib
from scipy import ndimage

RAW = os.path.expanduser('~/桌面/ich-seg/nnUNet_raw/Dataset003_INSTANCE')
RES = os.path.expanduser('~/桌面/ich-seg/nnUNet_results/Dataset003_INSTANCE')
TRAINER = sys.argv[1] if len(sys.argv) > 1 else 'nnUNetTrainer__nnUNetPlans__3d_fullres'

# ---- 1. 從五個 fold 的 summary.json 收 per-case Dice ----
dice = {}
for f in sorted(glob.glob(f'{RES}/{TRAINER}/fold_*/validation/summary.json')):
    for rec in json.load(open(f))['metric_per_case']:
        cid = os.path.basename(rec['reference_file']).replace('.nii.gz', '')
        dice[cid] = float(rec['metrics']['1']['Dice'])
print(f'讀到 {len(dice)} 個 case 的 Dice（trainer: {TRAINER}）')
if not dice:
    sys.exit('找不到 summary.json，確認 trainer 資料夾名稱')

# ---- 2. 每個 case 算四個幾何/密度特徵 ----
rows = []
for cid in sorted(dice):
    lab = nib.load(f'{RAW}/labelsTr/{cid}.nii.gz')
    img = nib.load(f'{RAW}/imagesTr/{cid}_0000.nii.gz')
    m = np.asanyarray(lab.dataobj) > 0
    v = np.asanyarray(img.dataobj).astype(np.float32)
    n = int(m.sum())
    if n < 10:
        print(f'  跳過 {cid}（只有 {n} vox）'); continue
    sp = lab.header.get_zooms()[:3]

    # 扁平度：表面體素佔比，1.0 = 全是表面（薄片）
    inner = ndimage.binary_erosion(m, iterations=1)
    flat = (n - int(inner.sum())) / n
    # 實際厚度(mm)：病灶內部距離變換最大值 x2
    thick = 2.0 * float(ndimage.distance_transform_edt(m, sampling=sp).max())

    # 貼壁距離：病灶離顱骨最近的物理距離（mm）
    bone = v > 300
    d = ndimage.distance_transform_edt(~bone, sampling=sp)
    wall = float(d[m].min())

    # 密度中位數 + 體積
    hu = float(np.median(v[m]))
    vol = n * float(np.prod(sp)) / 1000.0   # mL

    rows.append((cid, dice[cid], flat, wall, hu, vol, thick))

d  = np.array([r[1] for r in rows])
fl = np.array([r[2] for r in rows])
wa = np.array([r[3] for r in rows])
hu = np.array([r[4] for r in rows])
lv = np.log10([r[5] for r in rows])
th = np.array([r[6] for r in rows])

# ---- 3. 相關係數 ----
from scipy.stats import pearsonr, spearmanr
print(f'\nn = {len(rows)}')
print(f'{"因素":<14}{"Pearson r":>12}{"p":>10}{"Spearman ρ":>13}{"p":>10}')
for name, x in [('厚度mm', th), ('扁平度', fl), ('貼壁距離mm', wa), ('HU中位數', hu), ('log10體積mL', lv)]:
    r, pr = pearsonr(x, d); s, ps = spearmanr(x, d)
    print(f'{name:<14}{r:>+12.3f}{pr:>10.4f}{s:>+13.3f}{ps:>10.4f}')

# ---- 4. 偏相關：扁平度與貼壁距離互相控制 ----
def partial(x, y, z):
    rxy, rxz, ryz = pearsonr(x,y)[0], pearsonr(x,z)[0], pearsonr(y,z)[0]
    return (rxy - rxz*ryz) / np.sqrt((1-rxz**2)*(1-ryz**2))

print(f'\n厚度 vs log體積 的相關: r = {pearsonr(th, lv)[0]:+.3f}  (扁平度 vs log體積: {pearsonr(fl, lv)[0]:+.3f})')
print(f'控制體積後，厚度   r(Dice) = {partial(th, d, lv):+.3f}')
print(f'控制體積後，扁平度 r(Dice) = {partial(fl, d, lv):+.3f}')
print(f'控制厚度後，HU     r(Dice) = {partial(hu, d, th):+.3f}')
print(f'\n扁平度 vs 貼壁距離 本身的相關: r = {pearsonr(fl, wa)[0]:+.3f}')
print(f'控制貼壁距離後，扁平度 r(Dice) = {partial(fl, d, wa):+.3f}')
print(f'控制扁平度後，貼壁距離 r(Dice) = {partial(wa, d, fl):+.3f}')

# ---- 5. 最差 15 例 ----
print('\n最差 15 例：')
print(f'{"case":<16}{"Dice":>7}{"厚度mm":>9}{"扁平度":>9}{"貼壁mm":>9}{"HU":>7}{"mL":>8}')
for cid, dc, f_, w_, h_, v_, t_ in sorted(rows, key=lambda r: r[1])[:15]:
    print(f'{cid:<16}{dc:>7.3f}{t_:>9.2f}{f_:>9.2f}{w_:>9.2f}{h_:>7.0f}{v_:>8.1f}')

np.save('/tmp/factors.npy', np.array(rows, dtype=object), allow_pickle=True)

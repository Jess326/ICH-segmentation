#!/usr/bin/env python
"""ICH 分割模型評估工具組

用法:
  python eval/evaluate.py clinical   -d Dataset009_INSTANCE_NORM
  python eval/evaluate.py factors    -d Dataset009_INSTANCE_NORM
  python eval/evaluate.py detection  -d Dataset009_INSTANCE_NORM
  python eval/evaluate.py operating  -d Dataset009_INSTANCE_NORM --neg rsna_normals_test/pred
  python eval/evaluate.py compare    -d Dataset009_INSTANCE_NORM Dataset010_MERGED Dataset011_MERGED_MORENORM
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage
from scipy.stats import pearsonr, spearmanr, wilcoxon, fisher_exact

HOME    = Path.home()/'桌面/ich-seg'
REF     = HOME/'nnUNet_raw/Dataset003_INSTANCE'      # 參考標註與原始影像
RESULTS = Path(os.environ['nnUNet_results'])
TRAINER = 'nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres'

# ---------- 共用 ----------
def pred_paths(ds, pattern='INSTANCE_*'):
    return sorted(glob.glob(str(RESULTS/ds/TRAINER/f'fold_*/validation/{pattern}.nii.gz')))

def pred_of(ds, cid):
    f = glob.glob(str(RESULTS/ds/TRAINER/f'fold_*/validation/{cid}.nii.gz'))
    return nib.load(f[0]) if f else None

def mask(img):           return np.asanyarray(img.dataobj) > 0
def vox_ml(sp):          return float(np.prod(sp))/1000

def thickness_mm(m, sp):
    """切面內最大厚度 = 2 x 逐切片 2D 距離變換的最大值"""
    zs = [z for z in range(m.shape[2]) if m[:, :, z].any()]
    if not zs: return 0.0
    return 2*max(ndimage.distance_transform_edt(m[:, :, z], sampling=sp[:2]).max() for z in zs)

def largest_blob_ml(m, sp):
    cc, k = ndimage.label(m)
    if k == 0: return 0.0
    return float(ndimage.sum(m, cc, range(1, k+1)).max()*vox_ml(sp))

def contrast_hu(m, vol):
    """病灶 HU 中位數 − 鄰近腦實質 HU 中位數"""
    shell = ndimage.binary_dilation(m, iterations=6) & ~ndimage.binary_dilation(m, iterations=2)
    shell &= (vol > 15) & (vol < 50)
    if shell.sum() < 200: return np.nan
    return float(np.median(vol[m])) - float(np.median(vol[shell]))

def cases(ds):
    """逐例產出 (cid, 參考遮罩, 影像HU, 預測遮罩, spacing)"""
    for p in pred_paths(ds):
        cid = os.path.basename(p)[:-7]
        lab = nib.load(REF/'labelsTr'/f'{cid}.nii.gz')
        sp  = lab.header.get_zooms()[:3]
        g   = mask(lab)
        if g.sum() < 10: continue
        vol = np.asanyarray(nib.load(REF/'imagesTr'/f'{cid}_0000.nii.gz').dataobj).astype(np.float32)
        yield cid, g, vol, mask(nib.load(p)), sp

# ---------- clinical：厚度 / 體積 / 10mm 門檻 ----------
def cmd_clinical(a):
    rows = []
    for cid, g, vol, p, sp in cases(a.d):
        rows.append((cid, thickness_mm(g, sp), thickness_mm(p, sp),
                     g.sum()*vox_ml(sp), p.sum()*vox_ml(sp)))
    tg = np.array([r[1] for r in rows]); tp = np.array([r[2] for r in rows])
    vg = np.array([r[3] for r in rows]); vp = np.array([r[4] for r in rows])
    e  = tp - tg
    print(f'n = {len(rows)}   ({a.d})')
    print(f'厚度誤差  絕對中位數 {np.median(abs(e)):.2f} mm   偏差 {e.mean():+.2f}   '
          f'≤2mm {(abs(e)<=2).mean():.0%}   p95 {np.percentile(abs(e),95):.1f}')
    print(f'體積誤差  絕對中位數 {np.median(abs(vp-vg)):.1f} mL   偏差 {(vp-vg).mean():+.1f}')
    A, B = tg >= 10, tp >= 10
    print(f'\n10mm 門檻一致性 {(A==B).mean():.0%}   '
          f'真陽 {int((A&B).sum())}  真陰 {int((~A&~B).sum())}  '
          f'偽陰 {int((A&~B).sum())}  偽陽 {int((~A&B).sum())}')
    print('\n偽陰性（真值 ≥10mm 但預測 <10mm）:')
    for cid, g_, p_, _, _ in sorted(rows, key=lambda r: -(r[1]-r[2])):
        if g_ >= 10 > p_: print(f'  {cid:<16}{g_:>7.1f} → {p_:>6.1f} mm')

# ---------- factors：失效因素相關性 ----------
def cmd_factors(a):
    D = json.load(open(RESULTS/a.d/TRAINER/'fold_0/validation/summary.json')) if False else None
    dice = {}
    for f in glob.glob(str(RESULTS/a.d/TRAINER/'fold_*/validation/summary.json')):
        for r in json.load(open(f))['metric_per_case']:
            cid = os.path.basename(r['reference_file'])[:-7]
            if cid.startswith('INSTANCE'): dice[cid] = float(r['metrics']['1']['Dice'])
    rows = []
    for cid, g, vol, p, sp in cases(a.d):
        if cid not in dice: continue
        ct = contrast_hu(g, vol)
        if np.isnan(ct): continue
        rows.append((cid, dice[cid], ct, thickness_mm(g, sp),
                     float(np.median(vol[g])), g.sum()*vox_ml(sp)))
    d  = np.array([r[1] for r in rows]); ct = np.array([r[2] for r in rows])
    th = np.array([r[3] for r in rows]); hu = np.array([r[4] for r in rows])
    lv = np.log10([r[5] for r in rows])
    print(f'n = {len(rows)}   ({a.d})')
    print(f'{"因素":<16}{"Pearson":>10}{"Spearman":>11}')
    for nm, x in [('對比 病灶−腦', ct), ('切面內厚度mm', th), ('HU中位數', hu), ('log10體積', lv)]:
        print(f'{nm:<16}{pearsonr(x,d)[0]:>+10.3f}{spearmanr(x,d)[0]:>+11.3f}')
    def partial(x, y, z):
        a_, b_, c_ = pearsonr(x,y)[0], pearsonr(x,z)[0], pearsonr(y,z)[0]
        return (a_-b_*c_)/np.sqrt((1-b_**2)*(1-c_**2))
    print(f'\n控制厚度後  對比 r(Dice) = {partial(ct,d,th):+.3f}   HU r(Dice) = {partial(hu,d,th):+.3f}')
    X = np.column_stack([np.ones_like(ct), ct, th])
    b, *_ = np.linalg.lstsq(X, d, rcond=None); pr = X@b
    print(f'Dice ~ 對比 + 厚度   R² = {1-((d-pr)**2).sum()/((d-d.mean())**2).sum():.3f}')

# ---------- detection：病灶層級偵測 ----------
def cmd_detection(a):
    MERGE_MM = 5.0
    buckets = {}; fps = []
    for cid, g, vol, p, sp in cases(a.d):
        vx = vox_ml(sp)
        dist = ndimage.distance_transform_edt(~g, sampling=sp)
        cc, k = ndimage.label(dist <= MERGE_MM/2)      # 合併鄰近碎片為一個臨床病灶
        for i in range(1, k+1):
            c = (cc == i) & g
            if not c.any(): continue
            ml = c.sum()*vx
            b = '<1mL' if ml < 1 else '1-5mL' if ml < 5 else '5-20mL' if ml < 20 else '>=20mL'
            s = buckets.setdefault(b, [0, 0]); s[0] += 1
            s[1] += (c & p).sum()/c.sum() >= 0.10
        pc, pk = ndimage.label(p)
        fps.append(sum(1 for i in range(1, pk+1)
                       if (pc == i).sum()*vx >= 0.05 and not ((pc == i) & g).any()))
    print(f'{a.d}   合併 {MERGE_MM}mm 內碎片後的臨床病灶')
    tot = hit = 0
    for b in ['<1mL', '1-5mL', '5-20mL', '>=20mL']:
        if b in buckets:
            n, h = buckets[b]; tot += n; hit += h
            print(f'  {b:<8}{h}/{n} = {h/n:.0%}')
    print(f'  {"全部":<8}{hit}/{tot} = {hit/tot:.0%}')
    big_n = sum(buckets[b][0] for b in buckets if b != '<1mL')
    big_h = sum(buckets[b][1] for b in buckets if b != '<1mL')
    print(f'\n≥1mL 病灶敏感度 {big_h}/{big_n} = {big_h/big_n:.1%}')
    print(f'每病人偽陽性病灶 平均 {np.mean(fps):.2f}  中位數 {np.median(fps):.0f}  最多 {max(fps)}')

# ---------- operating：敏感度／特異度操作點 ----------
def cmd_operating(a):
    pos = [largest_blob_ml(p, sp) for _, _, _, p, sp in cases(a.d)]
    neg = []
    for f in sorted(Path(HOME/a.neg).glob('*.nii.gz')):
        img = nib.load(f)
        neg.append(largest_blob_ml(mask(img), img.header.get_zooms()[:3]))
    pos, neg = np.array(pos), np.array(neg)
    print(f'陽性 {len(pos)} 例（交叉驗證）  陰性 {len(neg)} 例（{a.neg}）')
    print(f'陰性組完全無輸出 {int((neg==0).sum())}/{len(neg)} = {(neg==0).mean():.0%}\n')
    print(f'{"最小病灶門檻":<13}{"敏感度":>9}{"特異度":>9}{"Youden":>9}')
    best = None
    for t in [1e-4, .2, .3, .5, .75, 1., 1.5, 2., 3., 5.]:
        se, sp_ = (pos >= t).mean(), (neg < t).mean()
        if best is None or se+sp_-1 > best[0]: best = (se+sp_-1, t, se, sp_)
        print(f'{("≥"+format(t,".2f")+" mL"):<13}{se:>9.1%}{sp_:>9.1%}{se+sp_-1:>9.3f}')
    print(f'\n最佳操作點 ≥{best[1]:.2f} mL   敏感度 {best[2]:.1%}   特異度 {best[3]:.1%}')

# ---------- compare：多模型對照 ----------
def cmd_compare(a):
    res = {}
    for ds in a.d:
        tg = []; tp = []; sb = []; nb = []
        for cid, g, vol, p, sp in cases(ds):
            tg.append(thickness_mm(g, sp)); tp.append(thickness_mm(p, sp))
            sb.append(largest_blob_ml(p, sp))
        for q in pred_paths(ds, 'NORM_*'):
            img = nib.load(q); nb.append(largest_blob_ml(mask(img), img.header.get_zooms()[:3]))
        res[ds] = tuple(np.array(x) for x in (tg, tp, sb, nb))
    keys = list(res)
    short = [k.split('_')[0].replace('Dataset', 'D') for k in keys]
    print(f'{"指標":<18}' + ''.join(f'{s:>9}' for s in short))
    def row(nm, fn, fmt):
        print(f'{nm:<18}' + ''.join(f'{format(fn(*res[k]),fmt):>9}' for k in keys))
    row('偽陰性例數',    lambda g,p,s,n: int(((g>=10)&(p<10)).sum()), 'd')
    row('10mm 一致性',   lambda g,p,s,n: ((g>=10)==(p>=10)).mean(), '.0%')
    row('厚度誤差中位數', lambda g,p,s,n: np.median(abs(p-g)), '.2f')
    row('≥1mL 敏感度',   lambda g,p,s,n: (s>=1).mean(), '.0%')
    row('≥1mL 特異度',   lambda g,p,s,n: (n<1).mean(), '.0%')
    row('完全無輸出',     lambda g,p,s,n: (n==0).mean(), '.0%')
    if len(keys) >= 2:
        A, B = res[keys[0]], res[keys[-1]]
        x, y, N = int((A[3]<1).sum()), int((B[3]<1).sum()), len(A[3])
        print(f'\n特異度 {short[0]} {x}/{N} vs {short[-1]} {y}/{N}  '
              f'Fisher p={fisher_exact([[x,N-x],[y,N-y]])[1]:.4f}')
        d = abs(B[1]-B[0]) - abs(A[1]-A[0]); nz = d[d != 0]
        if len(nz) > 5:
            print(f'厚度誤差 配對 Wilcoxon p={wilcoxon(nz)[1]:.4f}  變好 {int((d<0).sum())}/{len(d)}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ['clinical', 'factors', 'detection']:
        s = sub.add_parser(name); s.add_argument('-d', required=True)
    s = sub.add_parser('operating'); s.add_argument('-d', required=True)
    s.add_argument('--neg', default='rsna_normals_test/pred')
    s = sub.add_parser('compare'); s.add_argument('-d', nargs='+', required=True)
    args = ap.parse_args()
    globals()[f'cmd_{args.cmd}'](args)

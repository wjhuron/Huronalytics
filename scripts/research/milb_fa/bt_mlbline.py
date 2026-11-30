"""Does the base season's MLB line belong in the all-level inputs? The shipped xall_
average covers minor league levels only; the variant adds the MLB rows, translated
with that season's MLB offset. Same frames, leave-one-pair-out, within level.

    BT_H=1 python3 scripts/research/milb_fa/bt_mlbline.py pit
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_run as BT  # noqa: E402
import bt_features as BF  # noqa: E402

side = sys.argv[1]
STATS = {'bat': ['wRC+', 'K%', 'BB%', 'ISO', 'SwStr%', 'IFFB%'], 'pit': ['K-BB%', 'SwStr%', 'xFIP', 'GB%']}[side]
EXTRA = {'bat': ['age', 'ps_wRC+', 'has_wRC+'], 'pit': ['isSP', 'age', 'agerel']}[side]
K = {'bat': 50, 'pit': 25}[side]
fr = pd.read_csv(os.path.join(BT.D, f'_bt_{side}_h{BT.H}.csv'))
if side == 'pit':
    fr['isSP'] = (fr.role == 'SP').astype(float)
    fr = BF.add_agerel(fr, {y: BT.load(y, side) for y in sorted(fr.pair.unique())})
else:
    fr = fr[fr.pair >= 2022]
    fr, _ = BF.add_prev(fr, {y: BT.load(y - 1, side) for y in sorted(fr.pair.unique())})
for y in sorted(fr.pair.unique()):
    d = BT.load(y, side)
    m = fr.pair == y
    for s in STATS:
        off = BT.offsets(d, s)[0]
        q = d[d[s].notna()].assign(x=lambda t: (t[s] - t.lvl.map(off)) * t.w)
        agg = q.groupby('mlbId')[['x', 'w']].sum()
        fr.loc[m, 'xallm_' + s] = fr.loc[m, 'mlbId'].map(agg.x / agg.w)
    mw = d[d.lvl == 'MLB'].set_index('mlbId').w
    fr.loc[m, 'mlbN'] = fr.loc[m, 'mlbId'].map(mw).fillna(0)
base = ['xall_' + s for s in STATS] + EXTRA
alt = ['xallm_' + s for s in STATS] + EXTRA
for t in [c[2:] for c in fr.columns if c.startswith('T_')]:
    sc = fr[(fr.tw > 0) & fr['T_' + t].notna()].dropna(subset=base + alt)
    pairs = sorted(sc.pair.unique())
    res = {}
    for name, cols in (('MiLB only (shipped)', base), ('MiLB + MLB line', alt)):
        col = pd.Series(np.nan, index=sc.index)
        for hp in pairs:
            te = sc[sc.pair == hp]
            col[te.index], _ = BT.fit_predict(sc[sc.pair != hp], te, cols, t, k=K, nkey='nAll')
        groups = {lv: sc.lvl == lv for lv in ('AAA', 'AA', 'A+', 'A')}
        groups['had MLB time'] = sc.mlbN > 0
        res[name] = {g: [BT.wcorr(col[gm & (sc.pair == hp)].values, sc.loc[gm & (sc.pair == hp), 'T_' + t].values,
                                  sc.loc[gm & (sc.pair == hp), 'tw'].values) for hp in pairs] for g, gm in groups.items()}
    b, a = res['MiLB only (shipped)'], res['MiLB + MLB line']
    print(f'{side} h{BT.H} {t:6s} n={len(sc)}, MLB-time n={int((sc.mlbN > 0).sum())}: ' + ' | '.join(
        f'{g} {np.mean(b[g]):.3f}->{np.mean(a[g]):.3f} ({sum(x > y for x, y in zip(a[g], b[g]))}/{len(pairs)})' for g in b))

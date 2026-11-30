"""Does the PRIOR season, or age relative to the level, add to the shipped C5 model?

Prior season (Y-1): all-level translated stat (MLB included, translated with that
season's offsets), shrunk toward the mean by n/(n+k) on Y-1 PA / TBF, plus a
has-prior flag (a missing prior season is filled with the mean, not dropped).
k is swept. Age vs level: age minus the PA- (TBF-) weighted mean age at his primary level.
Pairs need a Y-1 season, so 2022->23 ... 2025->26 (horizon 1) and 2022->24 ...
(horizon 2). Leave-one-pair-out; scored within level and on the old-for-level subset.

    BT_H=2 python3 scripts/research/milb_fa/bt_history.py bat
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_run as BT  # noqa: E402

side = sys.argv[1]
C5 = {'bat': ['xall_wRC+', 'xall_K%', 'xall_BB%', 'xall_ISO', 'age'],
      'pit': ['xall_K-BB%', 'xall_SwStr%', 'xall_xFIP', 'xall_GB%', 'isSP', 'age']}[side]
PREV = {'bat': ['wRC+'], 'pit': ['K-BB%', 'nRA9']}[side]
K0 = {'bat': 50, 'pit': 25}[side]
KS = [25, 50, 100, 200, 400, 800]
df = pd.read_csv(os.path.join(BT.D, f'_bt_{side}_h{BT.H}.csv'))
if side == 'pit':
    df['isSP'] = (df.role == 'SP').astype(float)
df = df[df.pair >= 2022].copy()
data = {y: BT.load(y, side) for y in range(2021, 2026)}
for y in sorted(df.pair.unique()):
    prev = data[y - 1]
    for s in PREV:
        off = BT.offsets(prev, s)[0]
        q = prev[prev[s].notna()].assign(x=lambda t: (t[s] - t.lvl.map(off)) * t.w)
        agg = q.groupby('mlbId')[['x', 'w']].sum()
        m = df.pair == y
        df.loc[m, 'prev_' + s] = df.loc[m, 'mlbId'].map(agg.x / agg.w)
        df.loc[m, 'prevN_' + s] = df.loc[m, 'mlbId'].map(agg.w).fillna(0)
    cur = data[y][data[y].lvl != 'MLB']
    ok = cur.Age.notna() & (cur.w > 0)
    mean_age = cur[ok].assign(x=cur.Age * cur.w).groupby('lvl')[['x', 'w']].sum().pipe(lambda t: t.x / t.w)
    df.loc[df.pair == y, 'agerel'] = df.loc[df.pair == y, 'age'] - df.loc[df.pair == y, 'lvl'].map(mean_age)


def with_prev(d, k):
    d = d.copy()
    cols = []
    for s in PREV:
        has = d['prev_' + s].notna()
        mu = np.average(d.loc[has, 'prev_' + s], weights=d.loc[has, 'prevN_' + s])
        f = d['prevN_' + s] / (d['prevN_' + s] + k)
        d['ps_' + s] = mu + (d['prev_' + s].fillna(mu) - mu) * f
        d['has_' + s] = has.astype(float)
        cols += ['ps_' + s, 'has_' + s]
    return d, cols


pairs = sorted(df.pair.unique())
for t in [c[2:] for c in df.columns if c.startswith('T_')]:
    sc = df[(df.tw > 0) & df['T_' + t].notna()].dropna(subset=C5).copy()
    cands = {'C5': (sc, C5), 'C5 + agerel': (sc, C5 + ['agerel'])}
    for k in KS:
        d, pc = with_prev(sc, k)
        cands[f'C5 + prior (k={k})'] = (d, C5 + pc)
    d, pc = with_prev(sc, K0 if side == 'pit' else 100)
    cands['C5 + prior + agerel'] = (d, C5 + pc + ['agerel'])
    groups = {lv: (lambda d, lv=lv: d.lvl == lv) for lv in ('AAA', 'AA', 'A+', 'A')}
    groups['old for level (agerel >= 2)'] = lambda d: d.agerel >= 2
    groups['had a prior season'] = lambda d: d['prev_' + PREV[0]].notna()
    res = {}
    for name, (d, cols) in cands.items():
        col = pd.Series(np.nan, index=d.index)
        for hp in pairs:
            te = d[d.pair == hp]
            col[te.index], _ = BT.fit_predict(d[d.pair != hp], te, cols, t, k=K0, nkey='nAll')
        res[name] = {g: [BT.wcorr(col[gf(d) & (d.pair == hp)].values, d.loc[gf(d) & (d.pair == hp), 'T_' + t].values,
                                  d.loc[gf(d) & (d.pair == hp), 'tw'].values) for hp in pairs] for g, gf in groups.items()}
        if name == 'C5 + prior + agerel':
            _, beta = BT.fit_predict(d, d.head(1), cols, t, k=K0, nkey='nAll')
            coef = dict(zip(['const'] + cols, np.round(beta, 4)))
    print(f'\n=== {side} target {t}, horizon {BT.H}, n={len(sc)}, pairs {pairs}: mean r (wins vs C5)')
    for name, r in res.items():
        cells = [f'{g[:12]:12s} {np.mean(v):.3f}' + ('' if name == 'C5' else
                 f' ({sum(a > b for a, b in zip(v, res["C5"][g]))}/{len(v)})') for g, v in r.items()]
        print(f'  {name:22s} ' + ' | '.join(cells))
    print('  C5 + prior + agerel coefficients:', coef)

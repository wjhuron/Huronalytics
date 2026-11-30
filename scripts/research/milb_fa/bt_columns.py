"""Which stat columns earn their place? Each candidate is added ALONE to the shipped
C5 model (bt_run.py), leave-one-pair-out, and scored within level (AAA, AA, A+, A)
at horizons 1 and 2. 'wins' = held-out pairs where the column raised r.

    BT_H=1 python3 scripts/research/milb_fa/bt_columns.py bat
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_run as BT  # noqa: E402

side = sys.argv[1]
EXTRA = {'bat': ['SwStr%', 'Spd', 'GB%', 'FB%', 'IFFB%', 'Pull%', 'HR/FB', 'BABIP', 'AVG', 'OBP', 'SLG'],
         'pit': ['K%', 'BB%', 'LOB%', 'BABIP', 'HR/FB', 'HR/9', 'ERA', 'FIP', 'LD%', 'IFFB%']}[side]
C5 = {'bat': ['xall_wRC+', 'xall_K%', 'xall_BB%', 'xall_ISO', 'age'],
      'pit': ['xall_K-BB%', 'xall_SwStr%', 'xall_xFIP', 'xall_GB%', 'isSP', 'age']}[side]
K = {'bat': 50, 'pit': 25}[side]
df, tgts, _ = BT.build(side, EXTRA)
if side == 'pit':
    df['isSP'] = (df.role == 'SP').astype(float)
pairs = sorted(df.pair.unique())
for t in tgts:
    sc = df[(df.tw > 0) & df['T_' + t].notna()].dropna(subset=C5 + ['xall_' + e for e in EXTRA]).copy()
    preds = {}
    for name, cols in [('C5', C5)] + [(f'+ {e}', C5 + ['xall_' + e]) for e in EXTRA]:
        col = pd.Series(np.nan, index=sc.index)
        for hp in pairs:
            te = sc[sc.pair == hp]
            col[te.index], _ = BT.fit_predict(sc[sc.pair != hp], te, cols, t, k=K, nkey='nAll')
        preds[name] = col
    rows = []
    for name, col in preds.items():
        rec = {'cand': name}
        for lv in ('AAA', 'AA', 'A+', 'A'):
            m = sc.lvl == lv
            r = [BT.wcorr(col[m & (sc.pair == hp)].values, sc.loc[m & (sc.pair == hp), 'T_' + t].values,
                          sc.loc[m & (sc.pair == hp), 'tw'].values) for hp in pairs]
            rec[lv] = np.mean(r)
            rec[lv + '_r'] = r
        rows.append(rec)
    base = rows[0]
    print(f'\n=== {side} target {t}, horizon {BT.H}, n={len(sc)}: mean r within level (wins vs C5 / pairs)')
    for rec in rows:
        cells = []
        for lv in ('AAA', 'AA', 'A+', 'A'):
            w = sum(a > b for a, b in zip(rec[lv + '_r'], base[lv + '_r']))
            cells.append(f'{lv} {rec[lv]:.3f}' + ('' if rec is base else f' ({w}/{len(pairs)})'))
        print(f'  {rec["cand"]:10s} ' + '   '.join(cells))

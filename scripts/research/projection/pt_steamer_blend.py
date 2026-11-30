#!/usr/bin/env python3
"""pt_steamer_blend.py: Steamer playing time alone, or blended with our two-part model? (2026-11-30, research only)

The plan of 2026-11-04 / 11-28 is a switch to Steamer playing time for the hpWAR total in spring, when Steamer has
rosters. This prepares the choice: on the seasons where a Steamer file exists (T 2018, 2019, 2021-2025), the weight on
Steamer along a grid, the rest on the shipped two-part model (pt_backtest.twopart_predict on the full + EXTRA columns,
fit leaving the target season out). Pool: the Steamer-matched pool of pt_model_arms.py (a player with MLB history in
B-2..B whom Steamer projects); truth is MLB PA or IP in T, absent = 0.
The Steamer files here are the preseason files, so this is the SPRING comparison. In November Steamer has less roster
news; this test cannot say what a November Steamer file is worth.

  .venv/bin/python scripts/research/projection/pt_steamer_blend.py
Output: console + data/_proj/_pt_steamer_blend.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pt_backtest as PT
import pt_model_arms as AR

ST_T = (2018, 2019, 2021, 2022, 2023, 2024, 2025)
GRID = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def run(side):
    R = AR.build(side)
    T_ALL = PT.TARGETS
    Y = {T: np.array([y for _, _, y in R[T]]) for T in T_ALL}
    cap = {T: max(Y[t].max() for t in T_ALL if t != T) for T in T_ALL}
    cols, ex = PT.ARMS[side]['full'], AR.EXTRA[side]
    allx = ex['+games'] + ex['+career'] + ex['+shape']
    X = {T: AR.design(R[T], cols, allx) for T in T_ALL}
    key = 'IP' if side == 'pit' else 'PA'
    mse = {w: [] for w in GRID}
    rr = {w: [] for w in GRID}
    npool = []
    for T in ST_T:
        tr = [t for t in T_ALL if t != T]
        ours = PT.twopart_predict(np.vstack([X[t] for t in tr]), np.concatenate([Y[t] for t in tr]), X[T], cap[T])
        fn = os.path.join(PT.P, 'fg', f"steamer_{T}_{'pit' if side == 'pit' else 'bat'}.json")
        st = {int(r['xMLBAMID']): float(r.get(key) or 0.0) for r in json.load(open(fn)) if r.get('xMLBAMID')}
        idx = [i for i, (pid, _, _) in enumerate(R[T]) if pid in st]
        sv = np.array([st[R[T][i][0]] for i in idx])
        o, y = ours[idx], Y[T][idx]
        npool.append(len(idx))
        for w in GRID:
            p = w * sv + (1 - w) * o
            mse[w].append(float(((p - y) ** 2).mean()))
            rr[w].append(float(np.corrcoef(p, y)[0, 1]))
    unit = key
    print(f'\n== {side}: weight on Steamer {unit}, the rest on our two-part model; pools {npool}')
    base = np.array(mse[1.0])
    res = {}
    for w in GRID:
        m, r = np.array(mse[w]), np.array(rr[w])
        d = 100 * (m / base - 1)
        res[w] = {'rmse': float(np.sqrt(m.mean())), 'r': float(r.mean()), 'dmse_pct_vs_steamer': d.tolist()}
        print(f'   weight {w:.1f}: RMSE {np.sqrt(m.mean()):6.2f} {unit}  r {r.mean():.4f}  MSE against Steamer alone {d.mean():+6.2f}% '
              f'(SE {d.std(ddof=1) / np.sqrt(len(d)):.2f}, better in {int((d < 0).sum())}/{len(d)} seasons)')
    best = min(GRID, key=lambda w: np.mean(mse[w]))
    print(f'   lowest mean MSE at weight {best}; by season the best weight is ' + ' '.join(f'{T}:{min(GRID, key=lambda w: mse[w][i])}' for i, T in enumerate(ST_T)))
    return res


def main():
    out = {side: run(side) for side in ('hit', 'pit')}
    fn = os.path.join(PT.P, '_pt_steamer_blend.json')
    with open(fn + '.tmp', 'w') as f:
        json.dump(out, f, indent=1)
    os.replace(fn + '.tmp', fn)
    print('wrote data/_proj/_pt_steamer_blend.json')


if __name__ == '__main__':
    main()

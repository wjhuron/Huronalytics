#!/usr/bin/env python3
"""aaa_to_mlb_checks.py: four outside checks on the two MLB numbers of aaa_to_mlb_era.py (2026-11-30, per Wally).

The two numbers (the chance of an MLB pitch next season, and the MLB ERA if he pitches) were fit on Triple-A 2023-2025
from data/_aaa_battery.json and a Stuff+ file of 2026-11-09, and are applied to the 2026 pool, which is built on today's
designs with neutral-air values. The held-out-season scores in read() cannot see a definition gap between the two.

  1. THE 2026 SEASON, never fitted: the shipped ERA model, applied to the 2026 pool exactly as the tabs read it
     (data/_milb2026/aaa_mlb_era_2027.json), against the SAME season's MLB lines. It is not a next-season test (the
     model was fit for next season, so the scale may differ); it asks whether today's inputs rank MLB results as the
     2023-2025 inputs did. Wrong if: r near 0, or the K% and BB% forecasts stop tracking MLB K% and BB%.
  2. THE TAB POPULATION: the tabs hold free agents and Rule 5 players, not optioned 40-man arms. Inside the fitted
     seasons, held out by season, the chance and the ERA are read on pitchers with NO MLB time in Y, age 25+, and
     on the others. Wrong if: the chance is off by more than a few points there, or the ERA miss is far from 0.
  3. A PLACEBO for the walk stage: Triple-A BB% shuffled between pitchers inside each season. The MLB BB% forecast
     must fall to r 0, and the ERA model must lose what walks gave it. Wrong if: the shuffled model scores the same.
  4. The chance by Triple-A walk rate, held out: forecast against the share who reached MLB.

  .venv/bin/python scripts/research/projection/aaa_to_mlb_checks.py
Output: console + data/_proj/_aaa_to_mlb_checks.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aaa_to_mlb_era as M

OUT = os.path.join(M.D, '_proj', '_aaa_to_mlb_checks.json')


def slope(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.average((x - mx) ** 2, weights=w))


def held_out(rows, price):
    """Held-out-by-season ERA (for reachers), K% and BB% forecasts, and chance (for everyone)."""
    R = [r for r in rows if r['tbf'] > 0]
    Y = np.array([r['Y'] for r in R])
    era, kh, bh = np.zeros(len(R)), np.zeros(len(R)), np.zeros(len(R))
    for s in M.BASE_SEASONS:
        m = M.component_fit([r for r in R if r['Y'] != s], price)
        i = np.flatnonzero(Y == s)
        era[i], kh[i], bh[i] = M.component_predict(m, [R[j] for j in i], price, parts=True)
    Ya = np.array([r['Y'] for r in rows])
    ya = np.array([r['reached'] for r in rows])
    Xa, _ = M.mat(rows, M.P_COLS)
    p = np.zeros(len(rows))
    for s in M.BASE_SEASONS:
        tr, te = Ya != s, Ya == s
        p[te] = 1 / (1 + np.exp(-M.logit_lp(M.logit_fit(Xa[tr], ya[tr]), Xa[te])))
    return R, era, kh, bh, p


def main():
    res = {}
    price = M.mlb_price()
    rows, _rm = M.base_rows()

    # ---- 1. the 2026 season with today's inputs
    a = json.load(open(M.APPLIED))
    mlb = M.lines('lines_pitching', 2026)
    lg = M.mlb_league(mlb)
    P, E, K, B, yE, yK, yB, wo, wt = [], [], [], [], [], [], [], [], []
    for pid, v in a['pitchers'].items():
        m = mlb.get(int(pid))
        o, t = int((m or {}).get('outs') or 0), int((m or {}).get('battersFaced') or 0)
        if o and t:
            E.append(v['era']); K.append(v['k']); B.append(v['bb'])
            yE.append(27.0 * int(m.get('earnedRuns') or 0) / o); yK.append(int(m.get('strikeOuts') or 0) / t); yB.append(int(m.get('baseOnBalls') or 0) / t)
            wo.append(o); wt.append(t)
    E, K, B, yE, yK, yB, wo, wt = (np.array(x, float) for x in (E, K, B, yE, yK, yB, wo, wt))
    res['season2026'] = {'n': len(E), 'era_r': M.wr(E, yE, wo), 'era_slope': slope(E, yE, wo), 'k_r': M.wr(K, yK, wt), 'k_slope': slope(K, yK, wt),
                         'bb_r': M.wr(B, yB, wt), 'bb_slope': slope(B, yB, wt)}
    v = res['season2026']
    print(f'1. THE 2026 SEASON, today\'s pool inputs against the same season\'s MLB lines ({len(E)} pitchers with an MLB out)')
    print(f'   ERA forecast  r {v["era_r"]:.3f}  slope {v["era_slope"]:.2f}   (held out on 2023-2025, next season: r .187, slope .96)')
    print(f'   K% forecast   r {v["k_r"]:.3f}  slope {v["k_slope"]:.2f}   (next season: r .449)')
    print(f'   BB% forecast  r {v["bb_r"]:.3f}  slope {v["bb_slope"]:.2f}   (next season: r .325)')
    print(f'   mean forecast ERA {np.average(E, weights=wo):.2f} against actual {np.average(yE, weights=wo):.2f} (league {lg["era"]:.2f})')

    # ---- 2 and 4. the tab population and the chance by walk rate, held out by season
    R, era, kh, bh, p = held_out(rows, price)
    ya = np.array([r['reached'] for r in rows])
    age = np.array([r['age'] for r in rows], float)
    mY = np.array([r['mlbY'] for r in rows])
    grp = {'no MLB time in Y, age 25+ (the tab shape)': (mY == 0) & (age >= 25), 'no MLB time in Y, under 25': (mY == 0) & (age < 25), 'MLB time in Y': mY == 1}
    print('\n2. THE TAB POPULATION, held out by season')
    res['groups'] = {}
    for lab, m in grp.items():
        ids = {(r['pid'], r['Y']) for r, k in zip(rows, m) if k}
        k2 = np.array([(r['pid'], r['Y']) in ids and r['outs'] > 0 for r in R])
        y = np.array([r['era'] for r in R], float)
        w = np.array([r['outs'] for r in R], float)
        miss = float(np.average((y - era)[k2], weights=w[k2]))
        se = float(np.sqrt(np.sum((w[k2] * ((y - era)[k2] - miss)) ** 2)) / w[k2].sum())
        res['groups'][lab] = {'n': int(m.sum()), 'chance': float(p[m].mean()), 'reached': float(ya[m].mean()), 'era_n': int(k2.sum()), 'era_miss': miss, 'era_se': se,
                              'era_r': M.wr(era[k2], y[k2], w[k2])}
        print(f'   {lab:44s} n {int(m.sum()):4d}  chance forecast {p[m].mean():.3f}  reached {ya[m].mean():.3f}   |  ERA: {int(k2.sum())} reachers, miss {miss:+.2f} (SE {se:.2f}), r {M.wr(era[k2], y[k2], w[k2]):.3f}')
    tab = grp['no MLB time in Y, age 25+ (the tab shape)']
    print('   the chance inside the tab shape, in fifths: ' + '  '.join(f'{p[i].mean():.2f}/{ya[i].mean():.2f}' for i in np.array_split(np.flatnonzero(tab)[np.argsort(p[tab])], 5)) + '  (forecast / reached)')
    print('\n4. THE CHANCE BY TRIPLE-A WALK RATE, held out (forecast / reached / n)')
    bb = np.array([r['bbraw'] for r in rows], float)
    res['chance_by_bb'] = {}
    for lo, hi in ((0, .07), (.07, .10), (.10, .13), (.13, .16), (.16, .20), (.20, 1)):
        m = (bb >= lo) & (bb < hi)
        res['chance_by_bb'][f'{lo}-{hi}'] = [float(p[m].mean()), float(ya[m].mean()), int(m.sum())]
        print(f'   BB {100 * lo:2.0f}-{100 * hi:<3.0f}%  {p[m].mean():.3f} / {ya[m].mean():.3f} / {int(m.sum())}')

    # ---- 3. placebo: Triple-A BB% shuffled inside each season
    y = np.array([r['era'] for r in R], float)
    w = np.array([r['outs'] for r in R], float)
    wt = np.array([r['tbf'] for r in R], float)
    bT = np.array([r['bbT'] for r in R])
    ok = w > 0
    mse = lambda e: float(np.average((y[ok] - e[ok]) ** 2, weights=w[ok]))
    real = {'bb_r': M.wr(bh, bT, wt), 'era_mse': mse(era)}
    rng = np.random.default_rng(0)
    pl = []
    for _ in range(30):
        sh = [dict(r) for r in rows]
        for s in M.BASE_SEASONS:
            idx = [i for i, r in enumerate(sh) if r['Y'] == s]
            perm = rng.permutation(idx)
            vals = [rows[j]['bb'] for j in perm]
            for i, val in zip(idx, vals):
                sh[i]['bb'] = val
        R2, era2, _k2, bh2, p2 = held_out(sh, price)
        y2 = np.array([r['era'] for r in R2], float)
        w2 = np.array([r['outs'] for r in R2], float)
        o2 = w2 > 0
        ll = lambda q: float(-np.mean(ya * np.log(np.clip(q, 1e-6, 1)) + (1 - ya) * np.log(np.clip(1 - q, 1e-6, 1))))
        pl.append([M.wr(bh2, np.array([r['bbT'] for r in R2]), np.array([r['tbf'] for r in R2], float)),
                   float(np.average((y2[o2] - era2[o2]) ** 2, weights=w2[o2])), ll(p2)])
    pl = np.array(pl)
    ll_real = float(-np.mean(ya * np.log(np.clip(p, 1e-6, 1)) + (1 - ya) * np.log(np.clip(1 - p, 1e-6, 1))))
    res['placebo'] = {'real': dict(real, chance_ll=ll_real), 'shuffled_mean': pl.mean(axis=0).tolist(), 'shuffled_sd': pl.std(axis=0).tolist()}
    print('\n3. PLACEBO, Triple-A BB% shuffled inside each season (30 draws)')
    print(f'   MLB BB% forecast r: real {real["bb_r"]:.3f}; shuffled {pl[:, 0].mean():+.3f} (SD {pl[:, 0].std():.3f})')
    print(f'   ERA model MSE: real {real["era_mse"]:.4f}; shuffled {pl[:, 1].mean():.4f} (SD {pl[:, 1].std():.4f}); real is {100 * (real["era_mse"] / pl[:, 1].mean() - 1):+.2f}% '
          f'({(real["era_mse"] - pl[:, 1].mean()) / pl[:, 1].std():+.1f} SD of the shuffle)')
    print(f'   chance log loss: real {ll_real:.4f}; shuffled {pl[:, 2].mean():.4f} (SD {pl[:, 2].std():.4f}); {(ll_real - pl[:, 2].mean()) / pl[:, 2].std():+.1f} SD')
    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(OUT + '.tmp', OUT)
    print(f'\nwrote {os.path.relpath(OUT, M.ROOT)}')


if __name__ == '__main__':
    main()

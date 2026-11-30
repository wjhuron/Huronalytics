#!/usr/bin/env python3
"""pitcherplus_noise_proj.py: two follow-ups to pitcherplus_full_audit.py (2026-11-30, per Wally).

A. NOISE of season Pitcher+ by sample size, for a plus-minus beside the number. Each odd / even half of a season is
   scored like a pitcher with that many pitches: z against the FULL-season pool of its season (300+ pitches), the shipped
   weights and shrinkage constants, points = 10 x composite / the pool's composite SD. Both halves share one talent, so
   the sampling variance of one half's Pitcher+ is the mean of (A - B)^2 / 2. Reported by pitch bucket and as one curve
   SE(n)^2 = B x n / (n + K)^2 (a shrunk mean's form), K and B by least squares on the squared half-differences.
   The curve is read at the pitcher's own n. It is the noise of the SHRUNK number, so it falls toward 0 as n -> 0: a
   tiny sample reads near 100 with a small bar, which says "little is known", not "known to be average".

B. PITCHER+ PROJ blend. Shipped: 70% current, 30% prior-season Pitcher+ (fit July 2026 on 2021-2025 year pairs with a
   gate on both seasons). Here: the weight on the prior season along a grid, target next-season xRV/100, no gate on the
   target, pitch-weighted, by pair, with the unseen 2025 -> 2026 pair (2024 and 2025 Pitcher+ -> 2026).

  PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/pitcherplus_noise_proj.py
Output: printed tables and data/_pplus_noise_proj.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import pitcherplus_full_audit as FA  # noqa: E402

OUT = os.path.join(FA.DATA, '_pplus_noise_proj.json')


def season_points(t):
    """Pitcher+ points for every row (full and half), each scored against its season's FULL-season pool."""
    t = t[t.season <= 2025].copy()
    t['pp'] = np.nan
    for _s, g in t.groupby('season'):
        full = g[(g.half == 'full') & (g.n >= FA.Q_FULL)]
        comp = np.zeros(len(g))
        for f in FA.SIX:
            v = full[f].dropna()
            mu = float(np.average(v, weights=full.loc[v.index, 'n']))
            z = ((g[f] - mu) / float(v.std())).to_numpy(float)
            comp += FA.W6[f] * np.where(np.isfinite(z), z, 0.0) * (g.n.to_numpy(float) / (g.n.to_numpy(float) + FA.K6[f]))
        pool = comp[((g.half == 'full') & (g.n >= FA.Q_FULL)).to_numpy()]
        t.loc[g.index, 'pp'] = 100 + 10 * (comp - pool.mean()) / pool.std()
    return t


def main():
    res = {}
    t = season_points(FA.load())

    # ---- A. noise
    A = t[t.half == 'A'][['pid', 'season', 'n', 'pp']]
    B = t[t.half == 'B'][['pid', 'season', 'n', 'pp']]
    ab = A.merge(B, on=['pid', 'season'], suffixes=('_a', '_b'))
    ab = ab[(ab.n_a >= 30) & (ab.n_b >= 30)]
    ab = ab[(np.minimum(ab.n_a, ab.n_b) / np.maximum(ab.n_a, ab.n_b)) >= 0.7]         # halves of like size
    n = ((ab.n_a + ab.n_b) / 2).to_numpy(float)
    v = ((ab.pp_a - ab.pp_b) ** 2 / 2).to_numpy(float)
    print(f'A. NOISE OF PITCHER+ ({len(ab)} pitcher-seasons with two like-sized halves, 2021-2025)')
    best = None
    for K in (0, 25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1200):
        x = n / (n + K) ** 2
        Bc = float((x * v).sum() / (x * x).sum())
        sse = float(((v - Bc * x) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, K, Bc)
        res.setdefault('fit_grid', []).append([K, Bc, sse])
    _sse, K, Bc = best
    print('   fit SE^2 = B n / (n + K)^2: sum of squares along K: ' + '  '.join(f'{k}:{s / 1e6:.3f}' for k, _b, s in res['fit_grid']))
    print(f'   best K {K}, B {Bc:.0f}')
    res['fit'] = {'K': K, 'B': Bc}
    print(f'   {"pitches in the half":22s} {"pairs":>6s} {"measured SE":>12s} {"curve":>8s} {"SD of Pitcher+":>15s}')
    res['buckets'] = []
    for lo, hi in ((30, 100), (100, 200), (200, 300), (300, 500), (500, 800), (800, 1200), (1200, 2000)):
        m = (n >= lo) & (n < hi)
        if m.sum() < 30:
            continue
        nb = float(n[m].mean())
        se, fit = float(np.sqrt(v[m].mean())), float(np.sqrt(Bc * nb / (nb + K) ** 2))
        sd = float(np.concatenate([ab.pp_a[m], ab.pp_b[m]]).std())
        res['buckets'].append([lo, hi, int(m.sum()), nb, se, fit, sd])
        print(f'   {lo:>5d} to {hi:<12d} {int(m.sum()):>6d} {se:>12.1f} {fit:>8.1f} {sd:>15.1f}')
    print('   curve at season sizes: ' + '  '.join(f'{x} pitches {np.sqrt(Bc * x / (x + K) ** 2):.1f}' for x in (150, 315, 600, 1000, 1500, 2500, 3000)))

    # ---- B. Proj blend
    full = t[(t.half == 'full')][['pid', 'season', 'n', 'pp']]
    tgt = FA.load()
    tgt = tgt[tgt.half == 'full'][['pid', 'season', 'n', 'xrv100']].rename(columns={'n': 'wy', 'xrv100': 'y'})
    tgt = tgt.assign(season=tgt.season - 1)
    cur = full[full.n >= FA.BASE_MIN]
    pri = full.rename(columns={'pp': 'pp_prior', 'n': 'n_prior'}).assign(season=full.season + 1)
    p = cur.merge(tgt, on=['pid', 'season']).merge(pri[pri.n_prior >= FA.BASE_MIN], on=['pid', 'season'])
    p = p[p.y.notna()]
    print(f'\nB. PITCHER+ PROJ: weight on the prior season ({len(p)} pitcher pairs with a prior season; pitch-weighted r with next-season xRV/100)')
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    res['proj'] = {}
    print(f'   {"pair":12s} {"n":>5s} ' + ' '.join(f'{w:>7.1f}' for w in grid) + '   best')
    tot = np.zeros(len(grid))
    for s, g in p.groupby('season'):
        rs = [FA.wr(((1 - w) * g.pp + w * g.pp_prior).to_numpy(float), g.y.to_numpy(float), g.wy.to_numpy(float)) for w in grid]
        res['proj'][int(s)] = rs
        tot += np.array(rs)
        print(f'   {int(s)}->{int(s) + 1:<6d} {len(g):>5d} ' + ' '.join(f'{r:7.4f}' for r in rs) + f'   {grid[int(np.argmax(rs))]:.1f}')
    tot /= p.season.nunique()
    print(f'   {"mean":12s} {"":>5s} ' + ' '.join(f'{r:7.4f}' for r in tot) + f'   {grid[int(np.argmax(tot))]:.1f}')
    res['proj']['mean'] = tot.tolist()
    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(OUT + '.tmp', OUT)
    print(f'\nwrote {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()

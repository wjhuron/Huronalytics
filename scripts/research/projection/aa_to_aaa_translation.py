#!/usr/bin/env python3
"""aa_to_aaa_translation.py: what a Double-A line reads as in Triple-A (2026-11-30, per Wally; research only).

Purpose: a player on the AAA Free Agents or Rule 5 tabs can have a thin Triple-A sample and a full Double-A one
(fa_r5_aa_crosscheck.py found 43 pitchers and 26 hitters). A translated Double-A line would put the two on one scale.
Double-A has no Statcast, so this is results only.

Data: FanGraphs minor-league lines, levels 1 (AAA) and 2 (AA), 2021-2026, cached in data/_milb2026/fg_levels/.
Design: players with BOTH levels in one season (a promotion or a demotion inside the season). For each rate,
    AAA rate = a + b x AA rate        weighted least squares, weight = the harmonic mean of the two samples
fit on five seasons and scored on the sixth (r and RMSE on the held-out season against the naive "AAA = AA").
b under 1 is partly the level and partly noise in the Double-A rate: the fit is what a Double-A rate PREDICTS, which is
the question a translation answers.
Known limit: these players changed level, mostly because they played well at the first one, so the Double-A rate of a
promoted player is selected high and the measured drop overstates the level gap. The fit absorbs that in a and b for
players like them; it is not a pure league-difficulty factor.

  .venv/bin/python scripts/research/projection/aa_to_aaa_translation.py
Output: printed tables and data/_proj/_aa_to_aaa_translation.json
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', '_milb2026', 'fg_levels')
OUT = os.path.join(ROOT, 'data', '_proj', '_aa_to_aaa_translation.json')
SEASONS = range(2021, 2027)
MIN = {'bat': 100, 'pit': 80}            # plate appearances / batters faced at EACH level (a convention)
SIZE = {'bat': 'PA', 'pit': 'TBF'}
STATS = {'bat': ['wRC+', 'K%', 'BB%', 'ISO', 'wOBA'], 'pit': ['K%', 'BB%', 'K-BB%', 'FIP', 'xFIP']}


def load(side, yr, lvl):
    with open(os.path.join(D, f'{side}_{yr}_L{lvl}.json')) as f:
        return {int(r['xMLBAMID']): r for r in json.load(f)}


def wls(x, y, w):
    A = np.column_stack([np.ones(len(x)), x]) * np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return float(beta[0]), float(beta[1])


def wr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def main():
    res = {}
    for side in ('bat', 'pit'):
        rows = []
        for yr in SEASONS:
            aa, aaa = load(side, yr, 2), load(side, yr, 1)
            for mid in aa.keys() & aaa.keys():
                a, b = aa[mid], aaa[mid]
                na, nb = float(a.get(SIZE[side]) or 0), float(b.get(SIZE[side]) or 0)
                if na >= MIN[side] and nb >= MIN[side]:
                    rows.append((yr, 2 * na * nb / (na + nb), a, b))
        yrs = np.array([r[0] for r in rows])
        w = np.array([r[1] for r in rows])
        print(f'\n{"HITTERS" if side == "bat" else "PITCHERS"}: {len(rows)} player-seasons with {MIN[side]}+ {SIZE[side]} at each level, 2021-2026 '
              f'({", ".join(f"{y} {int((yrs == y).sum())}" for y in SEASONS)})')
        print(f'   {"rate":7s} {"AA mean":>8s} {"AAA mean":>9s} {"shift":>7s} {"a":>8s} {"b":>6s}   held-out season: {"r":>5s} {"RMSE fit":>9s} {"RMSE naive":>11s}   b by held-out fit')
        res[side] = {'n': len(rows)}
        for st in STATS[side]:
            ok = np.array([r[2].get(st) is not None and r[3].get(st) is not None for r in rows])
            x = np.array([r[2][st] for r, k in zip(rows, ok) if k], float)
            y = np.array([r[3][st] for r, k in zip(rows, ok) if k], float)
            ww, yy = w[ok], yrs[ok]
            a_all, b_all = wls(x, y, ww)
            pred = np.full(len(x), np.nan)
            bs = []
            for s in SEASONS:
                tr, te = yy != s, yy == s
                a, b = wls(x[tr], y[tr], ww[tr])
                pred[te] = a + b * x[te]
                bs.append(b)
            rm = lambda e: float(np.sqrt(np.average(e ** 2, weights=ww)))
            res[side][st] = {'aa_mean': float(np.average(x, weights=ww)), 'aaa_mean': float(np.average(y, weights=ww)), 'a': a_all, 'b': b_all,
                             'r_oof': wr(pred, y, ww), 'rmse_fit': rm(pred - y), 'rmse_naive': rm(x - y), 'b_by_fold': bs}
            v = res[side][st]
            print(f'   {st:7s} {v["aa_mean"]:8.3f} {v["aaa_mean"]:9.3f} {v["aaa_mean"] - v["aa_mean"]:+7.3f} {a_all:8.3f} {b_all:6.2f}   '
                  f'{"":17s}{v["r_oof"]:5.2f} {v["rmse_fit"]:9.3f} {v["rmse_naive"]:11.3f}   ' + ' '.join(f'{b:.2f}' for b in bs))
    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + '.tmp', OUT)
    print(f'\nwrote {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()

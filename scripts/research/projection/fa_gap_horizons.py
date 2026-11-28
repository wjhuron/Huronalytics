"""fa_gap_horizons.py: the free-agent hitter gap at 1, 3 and 5 seasons out (2026-11-28, research only, per Wally).

fa_class_calibration.py: hitters who reached free agency come in .006 wOBA under their one-season projection (SE .002,
5/6 seasons, age and experience controlled). Before a correction goes on the site, which horizons should take it?

FA class Y = the row in data/_fa_contracts/dataset.csv with that Y: the player was a free agent in the winter before
season Y. Base season B = Y - 1, target T = B + h. Residual = actual minus projected wOBA against league, PA_T weighted,
every non-pitcher with >= 1 PA in T (hpWAR is conditional on the player still playing).
Projection: the production level without the Triple-A bridge (xwOBA/wOBA 75/25, three seasons, n0 450, c -.04, k 200),
the shipped aging to the target age, and the shipped under-24 term. It is the form of bat_youth_horizons.py, because
the full production chain has no 3 and 5 season harness; the one-season row here is checked against the known -.0061.
Classes: h 1 Y 2021-2026 (as fa_class_calibration), h 3 Y 2020-2024, h 5 Y 2020-2022. The dataset starts in 2020, so
the long horizons have few classes: read the per-class values, not only the mean.

Read: FA minus the rest, raw and with age-bin, experience-bin and season controls (fa_class_calibration.controlled),
bootstrap SE over players within season.

Usage: .venv/bin/python scripts/research/projection/fa_gap_horizons.py
Output: console + data/_proj/_fa_gap_horizons.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bat_youth_horizons as yh
import fa_class_calibration as fc

P = yh.P
N0, C, K = 450, -0.04, 200
CLASSES = {1: list(range(2021, 2027)), 3: list(range(2020, 2025)), 5: list(range(2020, 2023))}


def main():
    FA = fc.fa_rows()
    Sw = yh.seasons_w(); Sx = yh.seasons_x()
    cum = {}
    for y in sorted(Sw):
        for pid, v in Sw[y].items():
            cum.setdefault(pid, []).append((y, v[0]))
    career = lambda pid, B: sum(pa for y, pa in cum.get(pid, ()) if y <= B)
    res = {}
    for h, classes in CLASSES.items():
        A = dict(resid=[], fa=[], age=[], E=[], w=[], T=[])
        for Y in classes:
            B, T = Y - 1, Y - 1 + h
            for pid, (pa_t, y, age_t) in Sx[T].items():
                hist = [Sx[B - k].get(pid) if (B - k) in Sx else None for k in range(3)]
                if not any(hist):
                    continue
                num = den = agew = 0.0
                for k, hh in enumerate(hist):
                    if hh:
                        wt = yh.D ** k * hh[0]; num += wt * hh[1]; den += wt; agew += wt * (age_t - h - k)
                a0 = agew / den; E = career(pid, B); age1 = age_t - (h - 1)
                peak = 29 if h == 5 else 30
                lo = min(age_t, peak) - min(a0, peak); hi = max(age_t, peak) - max(a0, peak)
                p = (num + N0 * C / (1 + E / K)) / (den + N0) + yh.YS * lo - yh.OS_ * hi + yh.G0 * max(0, yh.A00 - age1)
                A['resid'].append(y - p); A['fa'].append((Y, int(pid)) in FA); A['age'].append(age1); A['E'].append(E); A['w'].append(pa_t); A['T'].append(Y)
        A = {k: np.array(v) for k, v in A.items()}
        print(f'\n== {h} season(s) out: FA classes {classes[0]}-{classes[-1]} ({len(classes)}), rows {len(A["resid"])}, FA rows {int(A["fa"].sum())}, '
              f'FA share of weight {A["w"][A["fa"]].sum()/A["w"].sum():.3f}, mean age at B+1 FA {np.average(A["age"][A["fa"]], weights=A["w"][A["fa"]]):.1f} / rest {np.average(A["age"][~A["fa"]], weights=A["w"][~A["fa"]]):.1f}')
        out = {'all': fc.report('all FA vs rest', A['resid'], A['fa'], A['age'], A['E'], A['w'], A['T'], 'wOBA')}
        out['age<=30'] = fc.report('age <= 30', A['resid'], A['fa'], A['age'], A['E'], A['w'], A['T'], 'wOBA', sub=A['age'] <= 30)
        out['age31+'] = fc.report('age 31+', A['resid'], A['fa'], A['age'], A['E'], A['w'], A['T'], 'wOBA', sub=A['age'] >= 31)
        # the same hitters at every horizon: FA rows who still play at T, by how much history they had
        res[h] = out
    fn = os.path.join(P, '_fa_gap_horizons.json')
    with open(fn + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

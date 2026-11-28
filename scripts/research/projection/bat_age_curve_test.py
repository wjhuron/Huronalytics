"""bat_age_curve_test.py: one age curve for young hitters, on top of the shipped under-24 term (2026-11-28, research only).

After the under-24 term shipped, two gaps were left, and both are age terms, so they are tested TOGETHER:
  A  hitters aged 24 to 26 still beat the one-season projection by about 5 wOBA points
  B  the under-24 gap grows with the horizon (5 points at one season, 12 at five for a 23-year-old)
Base = the shipped form: level, shipped aging (+.002 per year to peak 30, 29 at five seasons; -.0045 after) and the shipped
under-24 level .006 x max(0, 24 - age1), age1 = age in the first projected season.
Candidates, added to the base:
  hinge  g2 x max(0, A2 - age1)                         a second level reaching past 24 (gap A), carried to every horizon
  slope  e x (min(age_T, Ay) - min(age1, Ay))           extra aging for each year lived under Ay AFTER the first projected
                                                        season (gap B). It is zero at one season by construction.
  both   hinge + slope
Selection without the test seasons: constants are chosen on the EARLY bases (target season <= 2017, wOBA form W), on the mean
of the three horizons' relative MSE, and scored unchanged on the LATE bases (target >= 2018) of form W and on form X
(xwOBA/wOBA production level, bases 2017 on, which shares no input with the early choice). Also a nested choice over all
W bases. Forms W and X, pools and limits are bat_youth_horizons.py's (conditional on playing in T; overlapping bases).

Usage: .venv/bin/python scripts/research/projection/bat_age_curve_test.py
Output: console + data/_proj/_bat_age_curve_test.json
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bat_youth_horizons as yh

P = yh.P
HS = (1, 3, 5)
G2 = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005]
A2 = [25, 26, 27, 28, 29]
E_ = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008]
AY = [24, 25, 26, 27, 28, 29]


def setup(S, nhist, first_base, n0, c, k, Sw):
    cum = {}
    for y in sorted(Sw):
        for pid, v in Sw[y].items():
            cum.setdefault(pid, []).append((y, v[0]))
    career = lambda pid, B: sum(pa for y, pa in cum.get(pid, ()) if y <= B)
    Z = {}
    for h in HS:
        for B in range(first_base, 2027 - h):
            z = yh.build(S, career, B, h, nhist)
            z['age1'] = z['ageT'] - (h - 1)
            z['base'] = yh.base_proj(z, h, n0, c, k) + yh.G0 * np.maximum(0, yh.A00 - z['age1'])
            z['m0'] = yh.wm(z['base'], z)
            Z[(h, B)] = z
    return Z


def term(z, g2, a2, e, ay):
    return g2 * np.maximum(0, a2 - z['age1']) + e * (np.minimum(z['ageT'], ay) - np.minimum(z['age1'], ay))


def rel(Z, keys, cb):
    return np.array([100 * (yh.wm(Z[k]['base'] + term(Z[k], *cb), Z[k]) / Z[k]['m0'] - 1) for k in keys])


def main():
    Sw = yh.seasons_w()
    ZW = setup(Sw, 4, 2007, 450, -0.02, 800, Sw)
    ZX = setup(yh.seasons_x(), 3, 2017, 450, -0.04, 200, Sw)
    early = {h: [(h, B) for (hh, B) in ZW if hh == h and B + h <= 2017] for h in HS}
    late = {h: [(h, B) for (hh, B) in ZW if hh == h and B + h >= 2018] for h in HS}
    allw = {h: early[h] + late[h] for h in HS}
    xk = {h: [(h, B) for (hh, B) in ZX if hh == h] for h in HS}
    print('bases: ' + '; '.join(f'h {h}: early {len(early[h])}, late {len(late[h])}, X {len(xk[h])}' for h in HS))
    # the gaps left after the shipped term
    for lab, Z, keys in (('W all bases', ZW, allw), ('X', ZX, xk)):
        for h in HS:
            s = f'   left after the shipped term, {lab}, {h} season(s) out, actual minus projected x1000 by age1: '
            for lo, hi in ((19, 22), (22, 23), (23, 24), (24, 25), (25, 26), (26, 27), (27, 28), (28, 30), (30, 45)):
                r = w = 0.0
                for k in keys[h]:
                    z = Z[k]; m = (z['age1'] >= lo) & (z['age1'] < hi)
                    r += (z['w'][m] * (z['y'][m] - z['base'][m])).sum(); w += z['w'][m].sum()
                s += f'{lo}-{hi}: {1000*r/w:+.1f}; '
            print(s)
    forms = {'hinge': list(itertools.product(G2, A2, [0.0], [26])), 'slope': list(itertools.product([0.0], [26], E_, AY)),
             'both': list(itertools.product(G2, A2, E_, AY))}
    res = {}
    for name, combos in forms.items():
        obj = np.array([np.mean([rel(ZW, early[h], cb).mean() for h in HS]) for cb in combos])
        pick = combos[int(np.argmin(obj))]
        print(f'\n== {name}: chosen on the early bases (g2, A2, e, Ay) = {pick}; early objective {obj.min():+.3f}%')
        out = {'pick': list(pick)}
        for lab, Z, keys in (('W late', ZW, late), ('X', ZX, xk)):
            for h in HS:
                d = rel(Z, keys[h], pick)
                print(f'   {lab:7s} {h} season(s) out: {d.mean():+.2f}% (SE {d.std(ddof=1)/np.sqrt(len(d)):.2f}), better in {int((d < 0).sum())}/{len(d)}')
                out[f'{lab}|{h}'] = d.tolist()
        # nested over all W bases: leave one TARGET season out (every base whose target is that season, at every horizon)
        tseas = sorted({B + h for h in HS for (_, B) in allw[h]})
        R = {h: np.array([rel(ZW, allw[h], cb) for cb in combos]) for h in HS}       # combos x bases
        tb = {h: np.array([B + h for (_, B) in allw[h]]) for h in HS}
        held = {h: [] for h in HS}; chosen = []
        for t in tseas:
            o = np.mean([R[h][:, tb[h] != t].mean(axis=1) for h in HS], axis=0)
            ci = int(np.argmin(o)); chosen.append(combos[ci])
            for h in HS:
                held[h] += R[h][ci, tb[h] == t].tolist()
        print('   nested over all W bases (constants chosen without the target season): ' +
              '; '.join(f'h {h}: {np.mean(held[h]):+.2f}% (SE {np.std(held[h], ddof=1)/np.sqrt(len(held[h])):.2f}, {int((np.array(held[h]) < 0).sum())}/{len(held[h])})' for h in HS))
        from collections import Counter
        print('   picks across the folds: ' + ', '.join(f'{c} x{n}' for c, n in Counter(chosen).most_common(4)))
        out['nested'] = {str(h): held[h] for h in HS}
        res[name] = out
    # curves around the 'both' pick on ALL W bases (in-sample, for the shape only)
    g2, a2, e, ay = res['both']['pick']
    allk = [k for h in HS for k in allw[h]]
    print('\ncurves on all W bases, mean of the three horizons (in-sample, shape only), other constants at the early pick:')
    f = lambda cb: np.mean([rel(ZW, allw[h], cb).mean() for h in HS])
    print('   g2: ' + '  '.join(f'{v}:{f((v, a2, e, ay)):+.2f}' for v in G2))
    print('   A2: ' + '  '.join(f'{v}:{f((g2, v, e, ay)):+.2f}' for v in A2))
    print('   e:  ' + '  '.join(f'{v}:{f((g2, a2, v, ay)):+.2f}' for v in E_))
    print('   Ay: ' + '  '.join(f'{v}:{f((g2, a2, e, v)):+.2f}' for v in AY))
    fn = os.path.join(P, '_bat_age_curve_test.json')
    with open(fn + '.tmp', 'w') as fh:
        json.dump(res, fh, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

"""bat_youth_horizons.py: the under-24 hitter term at 1, 3 and 5 seasons out (2026-11-28, research only).

bat_youth_early_era.py chose a level term on T 2008-2017 at one season out: +g x max(0, A0 - age), (g, A0) = (.006, 24),
and it held on the shipped form for T 2018-2026. hpWAR also ships 3 and 5 year values. Three ways the term could enter them:
  fixed    the level of age at B + 1, carried unchanged to every horizon (how the catcher x age term ships)
  target   the same rule read at the TARGET age: g x max(0, A0 - age_T). It fades to 0 as the hitter passes A0.
  none     the term at one season out only
The production aging already adds ys .002 per year up to the peak (30; 29 at five seasons), integrated from the history
age to the target age, so at a longer horizon part of the youth gap may already be inside the aging.

Forms: (W) wOBA from the season lines, history of four seasons, n0 450, c -.02, k 800 (the form of the early-era test),
bases 2007 on; (X) xwOBA/wOBA 75/25 from Savant, history of three seasons (it starts in 2015), n0 450, c -.04, k 200,
bases 2017 on. Neither has the Triple-A bridge. Pool: every non-pitcher with >= 1 PA in T = B + h and history in the
window, PA_T weighted, no gate on the target beyond playing (hpWAR is conditional on the player still playing).

Reads per horizon: calibration of the base form by age at B + 1; the two fixed-pick arms (no constant chosen here); then
a scale s on each arm, chosen leaving the base season out, with its curve, so the horizon's own best size is visible.
Replicates overlap in players across horizons and across adjacent bases, so the SE over bases is optimistic.

Usage: .venv/bin/python scripts/research/projection/bat_youth_horizons.py
Output: console + data/_proj/_bat_youth_horizons.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bat_rate_backtest as v1
import bat_youth_early_era as ye

P = ye.P
D, YS, OS_ = 0.70, 0.002, 0.0045
G0, A00 = 0.006, 24
SCALES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
AGE_BINS = ((19, 22), (22, 23), (23, 24), (24, 26), (26, 28), (28, 30), (30, 33), (33, 45))


def seasons_w():
    return {y: {pid: (v[0], v[1], v[2]) for pid, v in ye.season(y).items()} for y in range(2000, 2027)}   # pa, dev, age


def seasons_x():
    out = {}
    for y in range(2015, 2027):
        X = v1.load_xstats(y); lw, lx = v1.league(X); A = v1.load_ages(y)
        out[y] = {pid: (pa, 0.75 * (x - lx) + 0.25 * (w - lw), A[pid][0]) for pid, (pa, w, x) in X.items() if pid in A and A[pid][1] != 'P'}
    return out


def build(S, career, B, h, nhist):
    T = B + h
    rows = []
    for pid, (pa_t, y, age_t) in S[T].items():
        hist = [S[B - k].get(pid) if (B - k) in S else None for k in range(nhist)]
        if not any(hist):
            continue
        num = den = agew = 0.0
        for k, hh in enumerate(hist):
            if hh:
                wt = D ** k * hh[0]; num += wt * hh[1]; den += wt; agew += wt * (age_t - h - k)
        rows.append((num, den, agew / den, age_t, career(pid, B), y, pa_t))
    a = np.array(rows, float)
    return dict(num=a[:, 0], den=a[:, 1], a0=a[:, 2], ageT=a[:, 3], E=a[:, 4], y=a[:, 5], w=a[:, 6])


def base_proj(z, h, n0, c, k):
    peak = 29 if h == 5 else 30
    lo = np.minimum(z['ageT'], peak) - np.minimum(z['a0'], peak); hi = np.maximum(z['ageT'], peak) - np.maximum(z['a0'], peak)
    return (z['num'] + n0 * c / (1 + z['E'] / k)) / (z['den'] + n0) + YS * lo - OS_ * hi


def term(z, h, kind):
    age1 = z['ageT'] - (h - 1)
    return G0 * np.maximum(0, A00 - (age1 if kind == 'fixed' else z['ageT']))


def wm(p, z, m=None):
    m = np.ones(len(p), bool) if m is None else m
    return float((z['w'][m] * (p[m] - z['y'][m]) ** 2).sum() / z['w'][m].sum())


def run(lab, S, nhist, first_base, n0, c, k, Sw):
    cum = {}
    for y in sorted(Sw):
        for pid, v in Sw[y].items():
            cum.setdefault(pid, []).append((y, v[0]))
    career = lambda pid, B: sum(pa for y, pa in cum.get(pid, ()) if y <= B)
    out = {}
    print(f'\n######## form {lab}: n0 {n0}, c {c}, k {k}, history {nhist} seasons')
    for h in (1, 3, 5):
        bases = [B for B in range(first_base, 2027 - h)]
        Z = {B: build(S, career, B, h, nhist) for B in bases}
        n = len(bases)
        b0 = np.array([wm(base_proj(Z[B], h, n0, c, k), Z[B]) for B in bases])
        print(f'\n== {lab}, {h} season(s) out: bases {bases[0]}-{bases[-1]} ({n}), pool {int(np.mean([len(Z[B]["y"]) for B in bases]))} per base, base MSE x1e4 {b0.mean()*1e4:.3f}')
        tot = sum(Z[B]['w'].sum() for B in bases)
        s = '   base calibration by age at B+1, actual minus projected x1000 (PA share): '
        for lo, hi in AGE_BINS:
            r = w = 0.0
            for B in bases:
                z = Z[B]; a1 = z['ageT'] - (h - 1); m = (a1 >= lo) & (a1 < hi)
                r += (z['w'][m] * (z['y'][m] - base_proj(z, h, n0, c, k)[m])).sum(); w += z['w'][m].sum()
            s += f'{lo}-{hi}: {1000*r/w:+.1f} ({w/tot:.3f}); '
        print(s)
        res = {}
        for kind in ('fixed', 'target'):
            L = np.array([[wm(base_proj(Z[B], h, n0, c, k) + sc * term(Z[B], h, kind), Z[B]) for B in bases] for sc in SCALES])
            rel = 100 * (L / b0 - 1)
            d = rel[SCALES.index(1.0)]
            young = []
            for B in bases:
                z = Z[B]; m = (z['ageT'] - (h - 1)) < A00
                p = base_proj(z, h, n0, c, k)
                young.append(100 * (wm(p + term(z, h, kind), z, m) / wm(p, z, m) - 1))
            young = np.array(young)
            ch = [int(np.argmin(rel[:, [j for j in range(n) if j != i]].mean(axis=1))) for i in range(n)]
            held = np.array([rel[ch[i], i] for i in range(n)])
            late = np.array([B + h >= 2018 for B in bases])
            print(f'   {kind:6s} at the fixed pick (s 1): {d.mean():+.2f}% (SE {d.std(ddof=1)/np.sqrt(n):.2f}), better in {int((d < 0).sum())}/{n}'
                  + (f' | T <= 2017 {d[~late].mean():+.2f}% ({int((d[~late] < 0).sum())}/{int((~late).sum())}), T >= 2018 {d[late].mean():+.2f}% ({int((d[late] < 0).sum())}/{int(late.sum())})' if (~late).any() and late.any() else '')
                  + f' | on the under-{A00} hitters alone {young.mean():+.2f}% ({int((young < 0).sum())}/{n})')
            print(f'          scale curve: ' + '  '.join(f'{sc}:{rel[i].mean():+.2f}' for i, sc in enumerate(SCALES)))
            print(f'          scale chosen on the other bases: {sorted(set(SCALES[x] for x in ch))} -> {held.mean():+.2f}% (SE {held.std(ddof=1)/np.sqrt(n):.2f}), better in {int((held < 0).sum())}/{n}')
            res[kind] = {'d_pct': d.tolist(), 'curve': {str(sc): float(rel[i].mean()) for i, sc in enumerate(SCALES)}, 'held': held.tolist(), 'chosen': [SCALES[x] for x in ch]}
        out[h] = res
    return out


def main():
    Sw = seasons_w()
    res = {'W': run('W (wOBA, lines)', Sw, 4, 2007, 450, -0.02, 800, Sw),
           'X': run('X (xwOBA/wOBA, production level)', seasons_x(), 3, 2017, 450, -0.04, 200, Sw)}
    fn = os.path.join(P, '_bat_youth_horizons.json')
    with open(fn + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

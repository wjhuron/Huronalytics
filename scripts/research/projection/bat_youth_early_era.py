"""bat_youth_early_era.py: the youth level term on seasons the projection never used (2026-11-28, research only).

wed_bat_youth.py found the shipped hitter projection 9 wOBA points low on hitters under 24 and a youth level term
g x max(0, A0 - age) worth -.32% MSE (SE .28, 6/9) on T 2018-2026: inside the noise. Those nine seasons are all the
shipped design can be tested on, because xwOBA and the Triple-A lines start in 2015.

This runs the same FORM on wOBA alone (MLB season lines, 2000 on), where T 2008-2017 are ten more target seasons that no
constant of the model was chosen on. Projection: history of four seasons at d .70, shrunk at n0 toward c / (1 + E / k),
plus the shipped aging (ys .002 to peak 30, os .0045 after). No xwOBA, no Triple-A bridge, so n0, c and k are re-chosen
for this form (pooled, on its own era). Then the youth term, with (g, A0) chosen leaving the target season out.

Reads, per era (2008-2017 = new replicates, 2018-2026 = the bridge to the known result):
  calibration by age of the base form; held-out MSE change of the youth term; the same with the young-side aging slope
  ys re-chosen first, because a wrong ys could pass as a youth level.
Pool: every non-pitcher with >= 1 PA in T and >= 1 PA in T-1..T-4, PA_T weighted (no target gate).

Usage: .venv/bin/python scripts/research/projection/bat_youth_early_era.py
Output: console + data/_proj/_bat_youth_early_era.json
"""
import itertools
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P = os.path.join(ROOT, 'data', '_proj')
D, OS_, PEAK = 0.70, 0.0045, 30
ERAS = {'2008-2017 (new)': list(range(2008, 2018)), '2018-2026 (bridge)': list(range(2018, 2027))}
G = [0.0, 0.001, 0.002, 0.003, 0.004, 0.006, 0.008]
A0 = [21, 22, 23, 24, 25, 26, 27, 28, 30]


def season(y):
    out = {}
    for r in json.load(open(os.path.join(P, f'lines_hitting_{y}.json'))):
        if r.get('pos') == 'P' or r.get('age') is None:
            continue
        g = lambda k: int(r.get(k) or 0)
        pa = g('plateAppearances')
        if pa <= 0:
            continue
        h, d2, d3, hr = g('hits'), g('doubles'), g('triples'), g('homeRuns')
        ubb = g('baseOnBalls') - g('intentionalWalks')
        den = g('atBats') + ubb + g('sacFlies') + g('hitByPitch')
        if den <= 0:
            continue
        num = 0.69 * ubb + 0.72 * g('hitByPitch') + 0.89 * (h - d2 - d3 - hr) + 1.27 * d2 + 1.62 * d3 + 2.10 * hr
        out[r['id']] = [pa, num / den, r['age']]
    lg = sum(v[0] * v[1] for v in out.values()) / sum(v[0] for v in out.values())
    for v in out.values():
        v[1] -= lg
    return out


def main():
    S = {y: season(y) for y in range(2000, 2027)}
    Z = {}
    for T in range(2008, 2027):
        rows = []
        for pid, (pa, y, age) in S[T].items():
            hist = [S[T - 1 - k].get(pid) for k in range(4)]
            if not any(hist):
                continue
            num = den = agew = 0.0
            for k, h in enumerate(hist):
                if h:
                    wt = D ** k * h[0]; num += wt * h[1]; den += wt; agew += wt * (age - 1 - k)
            E = sum(S[yy][pid][0] for yy in range(2000, T) if pid in S[yy])
            rows.append((num, den, agew / den, age, E, y, pa))
        a = np.array(rows, float)
        Z[T] = dict(num=a[:, 0], den=a[:, 1], a0=a[:, 2], age=a[:, 3], E=a[:, 4], y=a[:, 5], w=a[:, 6])

    def proj(T, n0, c, k, ys, g=0.0, a0=27):
        z = Z[T]
        lo = np.minimum(z['age'], PEAK) - np.minimum(z['a0'], PEAK); hi = np.maximum(z['age'], PEAK) - np.maximum(z['a0'], PEAK)
        mu = c / (1 + z['E'] / k)
        return (z['num'] + n0 * mu) / (z['den'] + n0) + ys * lo - OS_ * hi + g * np.maximum(0, a0 - z['age'])

    def mse(T, p):
        z = Z[T]
        return float((z['w'] * (p - z['y']) ** 2).sum() / z['w'].sum())

    res = {}
    for era, Ts in ERAS.items():
        n = len(Ts)
        grid = list(itertools.product([300, 450, 600, 800, 1000, 1300, 1700], [0.0, -0.01, -0.02, -0.03, -0.04, -0.05], [100, 200, 400, 800]))
        L = np.array([[mse(T, proj(T, n0, c, k, 0.002)) for T in Ts] for n0, c, k in grid])
        n0, c, k = grid[int(np.argmin(L.mean(axis=1)))]
        print(f'\n== {era}: {n} target seasons, pool {[len(Z[T]["y"]) for T in Ts]}')
        print(f'   base form re-chosen (pooled): n0 {n0}, c {c}, k {k}; MSE x1e4 {L.min(axis=0).mean()*0+L[int(np.argmin(L.mean(axis=1)))].mean()*1e4:.3f}')
        print('   n0 curve at the chosen c, k: ' + '  '.join(f'{a}:{L[grid.index((a, c, k))].mean()*1e4:.3f}' for a in [300, 450, 600, 800, 1000, 1300, 1700]))
        out = {'base': [n0, c, k]}
        for lab, ys_grid in (('shipped ys .002', [0.002]), ('ys re-chosen with the term', [0.0, 0.001, 0.002, 0.003, 0.004, 0.006])):
            # base for this arm: ys chosen (leaving T out) with NO youth term
            Lb = np.array([[mse(T, proj(T, n0, c, k, ys)) for T in Ts] for ys in ys_grid])
            chb = [int(np.argmin(Lb[:, [j for j in range(n) if j != i]].mean(axis=1))) for i in range(n)]
            base = np.array([Lb[chb[i], i] for i in range(n)])
            combos = list(itertools.product(ys_grid, G, A0))
            Lc = np.array([[mse(T, proj(T, n0, c, k, ys, g, a0)) for T in Ts] for ys, g, a0 in combos])
            ch = [int(np.argmin(Lc[:, [j for j in range(n) if j != i]].mean(axis=1))) for i in range(n)]
            held = np.array([Lc[ch[i], i] for i in range(n)])
            d = 100 * (held - base) / base
            best = combos[int(np.argmin(Lc.mean(axis=1)))]
            print(f'   {lab}: base ys chosen {sorted(set(ys_grid[x] for x in chb))}; youth term pooled best (ys, g, A0) {best}')
            print(f'      held-out MSE change {d.mean():+.2f}% (SE {d.std(ddof=1)/np.sqrt(n):.2f}), better in {int((d < 0).sum())}/{n}; per season {np.round(d, 2).tolist()}')
            if len(ys_grid) == 1:
                print('      g curve at the best A0: ' + '  '.join(f'{g}:{Lc[combos.index((0.002, g, best[2]))].mean()*1e4:.3f}' for g in G))
                print('      A0 curve at the best g: ' + '  '.join(f'{a}:{Lc[combos.index((0.002, best[1], a))].mean()*1e4:.3f}' for a in A0))
                print('      calibration by age, actual minus projected x1000 (base -> with the term, PA share):', end=' ')
                tot = sum(Z[T]['w'].sum() for T in Ts)
                for lo, hi in ((19, 24), (24, 26), (26, 28), (28, 30), (30, 33), (33, 45)):
                    r0 = r1 = w = 0.0
                    for T in Ts:
                        z = Z[T]; m = (z['age'] >= lo) & (z['age'] < hi)
                        r0 += (z['w'][m] * (z['y'][m] - proj(T, n0, c, k, 0.002)[m])).sum(); r1 += (z['w'][m] * (z['y'][m] - proj(T, n0, c, k, *best)[m])).sum(); w += z['w'][m].sum()
                    print(f'{lo}-{hi}: {1000*r0/w:+.1f} -> {1000*r1/w:+.1f} ({w/tot:.2f});', end=' ')
                print()
            out[lab] = {'d_pct': d.tolist(), 'best': list(best), 'chosen': [list(combos[x]) for x in ch]}
        # forward only: (g, A0) from seasons before T
        f = []
        for i, T in enumerate(Ts):
            if i < 3:
                continue
            combos = list(itertools.product(G, A0))
            Lf = np.array([[mse(t, proj(t, n0, c, k, 0.002, g, a0)) for t in Ts[:i]] for g, a0 in combos])
            g, a0 = combos[int(np.argmin(Lf.mean(axis=1)))]
            b = mse(T, proj(T, n0, c, k, 0.002)); f.append(100 * (mse(T, proj(T, n0, c, k, 0.002, g, a0)) - b) / b)
        f = np.array(f)
        print(f'   forward only (term chosen on earlier seasons of the era): {f.mean():+.2f}% (SE {f.std(ddof=1)/np.sqrt(len(f)):.2f}), better in {int((f < 0).sum())}/{len(f)}')
        out['forward'] = f.tolist()
        res[era] = out
    # ---- cross-era transfer: a level function of age chosen on ONE era, applied unchanged to the OTHER
    #   lev(age) = g * max(0, A0 - age) - h * max(0, min(age, 33) - A1)      (h = 0: the youth term alone)
    n0, c, k = res['2008-2017 (new)']['base']
    H = [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003]; A1 = [26, 27, 28, 29, 30]

    def lev(T, g, a0, h, a1):
        z = Z[T]
        return g * np.maximum(0, a0 - z['age']) - h * np.maximum(0, np.minimum(z['age'], 33) - a1)

    names = list(ERAS)
    picks = {}
    print('\n== cross-era transfer (chosen on one era, scored on the other)')
    for form, hs in (('youth term', [0.0]), ('youth + prime-age term', H)):
        for src, dst in ((names[0], names[1]), (names[1], names[0])):
            combos = list(itertools.product(G, A0, hs, A1 if len(hs) > 1 else [28]))
            Ls = np.array([np.mean([mse(T, proj(T, n0, c, k, 0.002) + lev(T, *cb)) for T in ERAS[src]]) for cb in combos])
            cb = combos[int(np.argmin(Ls))]
            d = np.array([100 * (mse(T, proj(T, n0, c, k, 0.002) + lev(T, *cb)) / mse(T, proj(T, n0, c, k, 0.002)) - 1) for T in ERAS[dst]])
            print(f'   {form:24s} chosen on {src[:9]} (g, A0, h, A1) {cb} -> on {dst[:9]}: {d.mean():+.2f}% (SE {d.std(ddof=1)/np.sqrt(len(d)):.2f}), better in {int((d < 0).sum())}/{len(d)}')
            picks[(form, src)] = cb
            res[f'transfer|{form}|{src}'] = {'pick': list(cb), 'd_pct': d.tolist()}

    # ---- the decisive test: the EARLY era's picks, unchanged, on the SHIPPED production form (bat_experience_test), T 2018-2026.
    # No constant here was chosen on a 2018-2026 season.
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bat_experience_test as BX
    Dr, Aaa, Mlb = BX.build()
    N0s, Cs, Ks, WAs = 450, -0.04, 200, 0.75
    print('\n== SHIPPED production form, T 2018-2026, with the term chosen on 2008-2017 only')
    for form in ('youth term', 'youth + prime-age term'):
        g, a0, h, a1 = picks[(form, names[0])]
        d, dreg, cal = [], [], {}
        for T in BX.TARGETS:
            z = BX.arrays(Dr[T], BX.bridge_beta(Aaa, Mlb, T)); age = np.array([r['age'] for r in Dr[T]], float)
            p0 = BX.project(z, N0s, Cs, Ks, WAs)
            p1 = p0 + g * np.maximum(0, a0 - age) - h * np.maximum(0, np.minimum(age, 33) - a1)
            d.append(100 * (BX.wmse(p1, z) / BX.wmse(p0, z) - 1)); m = z['w'] >= 200
            dreg.append(100 * (BX.wmse(p1, z, m) / BX.wmse(p0, z, m) - 1))
            for lo, hi in ((19, 24), (24, 26), (26, 28), (28, 30), (30, 33), (33, 45)):
                mm = (age >= lo) & (age < hi); e = cal.setdefault((lo, hi), [0.0, 0.0, 0.0])
                e[0] += (z['w'][mm] * (z['y'][mm] - p0[mm])).sum(); e[1] += (z['w'][mm] * (z['y'][mm] - p1[mm])).sum(); e[2] += z['w'][mm].sum()
        d = np.array(d); dreg = np.array(dreg)
        print(f'   {form:24s} {(g, a0, h, a1)}: held-out MSE {d.mean():+.2f}% (SE {d.std(ddof=1)/3:.2f}), better in {int((d < 0).sum())}/9; per season {np.round(d, 2).tolist()}')
        print(f'      200+ PA_T slice (gated on the target, shown only for reference): {dreg.mean():+.2f}% ({int((dreg < 0).sum())}/9)')
        print('      calibration by age x1000 (shipped -> with the term): ' + '; '.join(f'{lo}-{hi}: {1000*e[0]/e[2]:+.1f} -> {1000*e[1]/e[2]:+.1f}' for (lo, hi), e in cal.items()))
        res[f'production|{form}'] = {'pick': [g, a0, h, a1], 'd_pct': d.tolist()}
    # ---- one constant pair from all 19 seasons (wOBA-only form), and what each candidate is worth in the production form
    allT = ERAS[names[0]] + ERAS[names[1]]
    G2 = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.010]
    combos = list(itertools.product(G2, A0))
    base19 = np.array([mse(T, proj(T, n0, c, k, 0.002)) for T in allT])
    L19 = np.array([[mse(T, proj(T, n0, c, k, 0.002, g, a0)) for T in allT] for g, a0 in combos])
    rel = 100 * (L19 / base19 - 1)
    bi = int(np.argmin(rel.mean(axis=1))); gb, ab = combos[bi]
    ch = [int(np.argmin(rel[:, [j for j in range(19) if j != i]].mean(axis=1))) for i in range(19)]
    held = np.array([rel[ch[i], i] for i in range(19)])
    print(f'\n== all 19 seasons, wOBA-only form: pooled best (g, A0) ({gb}, {ab}); held-out with the pair chosen on the other 18: {held.mean():+.2f}% (SE {held.std(ddof=1)/np.sqrt(19):.2f}), better in {int((held < 0).sum())}/19')
    print('   mean % change by (g, A0); rows g, columns A0 ' + str(A0))
    for g in G2:
        print(f'   g {g:.3f}: ' + '  '.join(f'{rel[combos.index((g, a))].mean():+.2f}' for a in A0))
    print('== production form, T 2018-2026, by candidate pair (the last two saw these seasons when chosen):')
    Zp = {T: (BX.arrays(Dr[T], BX.bridge_beta(Aaa, Mlb, T)), np.array([r['age'] for r in Dr[T]], float)) for T in BX.TARGETS}
    for lab, (g, a0) in (('2008-2017 pick', picks[('youth term', names[0])][:2]), ('19-season pick', (gb, ab)), ('wed_bat_youth pick', (0.002, 27))):
        d = []
        for T in BX.TARGETS:
            z, age = Zp[T]; p0 = BX.project(z, N0s, Cs, Ks, WAs); d.append(100 * (BX.wmse(p0 + g * np.maximum(0, a0 - age), z) / BX.wmse(p0, z) - 1))
        d = np.array(d)
        print(f'   {lab:20s} ({g}, {a0}): {d.mean():+.2f}% (SE {d.std(ddof=1)/3:.2f}), better in {int((d < 0).sum())}/9')
        res[f'production|{lab}'] = {'pick': [g, a0], 'd_pct': d.tolist()}
    res['pooled19'] = {'pick': [gb, ab], 'held': held.tolist()}
    # who moves in the 2027 projection, at the 2008-2017 pick
    import csv
    g, a0 = picks[('youth term', names[0])][:2]
    try:
        rows = list(csv.DictReader(open(os.path.join(P, 'projections_hitters.csv'))))
        agek = next(kk for kk in rows[0] if kk.lower().startswith('age'))
        mv = sorted(((float(r[agek]), r.get('name') or r.get('player'), r.get('pa_2026')) for r in rows if r.get(agek) not in (None, '') and float(r[agek]) < a0), key=lambda x: x[0])
        print(f'== 2027: {len(mv)} of {len(rows)} projected hitters are under {a0} ({agek}); 100+ PA in 2026:')
        for age, nm, pa in mv:
            if pa not in (None, '') and float(pa) >= 100:
                print(f'   {nm:24s} age {age:.0f}  pa_2026 {float(pa):.0f}  wOBA {1000*g*(a0-age):+.0f} points, about {g*(a0-age)/1.24*600/10.2:+.2f} WAR per 600 PA')
    except (StopIteration, FileNotFoundError, KeyError) as e:
        print('2027 list not built:', repr(e))
    fn = os.path.join(P, '_bat_youth_early_era.json')
    with open(fn + '.tmp', 'w') as fh:
        json.dump(res, fh, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

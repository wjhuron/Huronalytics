"""bat_batspeed_addon.py: does bat speed add to the batting projection? (2026-11-28, research only)

Bat tracking starts in 2024, so only two target seasons exist: T 2025 (history 2024) and T 2026 (history 2024-2025).
That is too few to settle anything; this measures the size and the sign so the test can be repeated when 2027 is in.

Base: the shipped production form (bat_experience_test.project at n0 450, c -.04, k 200, wa .75), wOBA against league,
every non-pitcher with >= 1 PA in T, PA_T weighted. Channel: the hitter's competitive bat speed (mean of the fastest 90%
of his tracked swings, bunts out, regular season) minus the season's swing-weighted league mean, history weighted d^k by
tracked swings, shrunk at N0 swings toward 0. A hitter with no tracked swings gets 0.
Fit: residual (actual minus projected) on the channel with an intercept, on ONE target season, scored on the OTHER.
Also: the same channel on top of the xwOBA-heavy base tells whether bat speed carries anything xwOBA does not; the
age split asks whether it matters more for the young, whose history is thin.

Usage: .venv/bin/python scripts/research/projection/bat_batspeed_addon.py
Output: console + data/_proj/_bat_batspeed_addon.json
"""
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bat_experience_test as bx

P = bx.v1.P
ROOT = os.path.dirname(os.path.dirname(P))
D_ = 0.7
N0S = [0, 50, 100, 200, 400, 800, 1600]
TARGETS = [2025, 2026]
BUNT = ('bunt',)


def season_bs(y):
    df = pickle.load(open(os.path.join(ROOT, 'data', f'_battrack_pitch_{y}.pkl'), 'rb'))
    df = df[(df['game_type'] == 'R') & df['bat_speed'].notna()]
    df = df[~df['description'].astype(str).str.contains('bunt')]
    out = {}
    for pid, g in df.groupby('batter')['bat_speed']:
        v = np.sort(g.to_numpy(dtype=float))
        v = v[int(np.floor(0.1 * len(v))):]          # the fastest 90%: Savant's competitive-swing rule
        out[int(pid)] = (float(v.mean()), len(v))
    lg = sum(m * n for m, n in out.values()) / sum(n for _, n in out.values())
    return {k: (m - lg, n) for k, (m, n) in out.items()}, lg


def main():
    BS = {}
    for y in (2024, 2025):
        BS[y], lg = season_bs(y)
        print(f'{y}: {len(BS[y])} hitters with tracked swings, league competitive bat speed {lg:.2f}')
    D, Aaa, Mlb = bx.build()
    R = {}
    for T in TARGETS:
        Z = bx.arrays(D[T], bx.bridge_beta(Aaa, Mlb, T))
        R[T] = dict(p=bx.project(Z, 450, -0.04, 200, 0.75), y=Z['y'], w=Z['w'], E=Z['E'], ids=[int(r['id']) for r in D[T]],
                    age=np.array([r['age'] for r in D[T]], float))

    def channel(T, n0):
        out = []
        for i in R[T]['ids']:
            num = den = 0.0
            for k in range(2):
                r = BS.get(T - 1 - k, {}).get(i)
                if r:
                    num += D_ ** k * r[1] * r[0]; den += D_ ** k * r[1]
            out.append(num / (den + n0) if den + n0 > 0 else 0.0)
        return np.array(out)

    res = {}
    print('\nchannel fit on one target season, scored on the other (gain = % of held-out MSE removed; + is better)')
    for n0 in N0S:
        C = {T: channel(T, n0) for T in TARGETS}
        line = []
        for T in TARGETS:
            S = [s for s in TARGETS if s != T][0]
            X = np.column_stack([np.ones(len(C[S])), C[S]]); sw = np.sqrt(R[S]['w'])
            b = np.linalg.lstsq(X * sw[:, None], (R[S]['y'] - R[S]['p']) * sw, rcond=None)[0]
            q = R[T]['p'] + b[0] + b[1] * C[T]
            m0 = np.average((R[T]['y'] - R[T]['p']) ** 2, weights=R[T]['w']); m1 = np.average((R[T]['y'] - q) ** 2, weights=R[T]['w'])
            # the intercept alone, so the channel's own part is visible
            qi = R[T]['p'] + np.average(R[S]['y'] - R[S]['p'], weights=R[S]['w'])
            mi = np.average((R[T]['y'] - qi) ** 2, weights=R[T]['w'])
            line.append((T, 100 * (1 - m1 / m0), 100 * (1 - mi / m0), b[1]))
        print(f'  N0 {n0:5d}: ' + '   '.join(f'T {T}: {g:+.2f}% (intercept alone {gi:+.2f}%), slope {1000*s:+.2f} wOBA pts per mph' for T, g, gi, s in line))
        res[str(n0)] = [[T, g, gi, s] for T, g, gi, s in line]
    # in-sample slope with a bootstrap SE over players, by season and by age and history size, at N0 200
    C = {T: channel(T, 200) for T in TARGETS}
    rng = np.random.default_rng(0)
    print('\nslope of the residual on the channel (N0 200), wOBA points per mph, bootstrap SE over hitters:')
    for lab, mask in (('all', lambda T: np.ones(len(C[T]), bool)), ('age under 26', lambda T: R[T]['age'] < 26), ('age 26 and over', lambda T: R[T]['age'] >= 26),
                      ('history under 600 PA', lambda T: R[T]['E'] < 600), ('history 600+ PA', lambda T: R[T]['E'] >= 600)):
        for T in TARGETS + ['both']:
            Ts = TARGETS if T == 'both' else [T]
            x = np.concatenate([C[t][mask(t)] for t in Ts]); r = np.concatenate([(R[t]['y'] - R[t]['p'])[mask(t)] for t in Ts]); w = np.concatenate([R[t]['w'][mask(t)] for t in Ts])
            def sl(ii):
                xx, rr, ww = x[ii], r[ii], w[ii]; mx = np.average(xx, weights=ww); mr = np.average(rr, weights=ww)
                return float((ww * (xx - mx) * (rr - mr)).sum() / (ww * (xx - mx) ** 2).sum())
            b = sl(np.arange(len(x))); bs = [sl(rng.integers(0, len(x), len(x))) for _ in range(400)]
            print(f'  {lab:22s} T {T}: {1000*b:+.2f} (SE {1000*np.std(bs):.2f}), n {len(x)}')
            res[f'slope|{lab}|{T}'] = [1000 * b, 1000 * float(np.std(bs)), len(x)]
    fn = os.path.join(P, '_bat_batspeed_addon.json')
    with open(fn + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

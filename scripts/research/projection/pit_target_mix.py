"""pit_target_mix.py: does the pitcher projection gain from a FIP share in its FIT target? (2026-11-28, research only)

The shipped pitcher level is one weighted OLS fit on next-season RA9. Against Steamer it ties on a runs-allowed target and
loses on fWAR, which is FIP-based. RA9 is the noisier target (defense, sequencing), so coefficients fit on it carry more
noise than coefficients fit on FIP. Question: fit on (1 - w) x RA9 + w x FIP, score the held-out season on RA9 AND on FIP.
A gain counts only if RA9 does not lose: RA9 is what hpWAR values.

Also: K, BB and HR rate as separate history channels beside the shipped K-BB (Steamer projects components).

Design = pit_fulldesign.py's (shipped): history channels, start share, experience term, Stuff+ (N0 250), park history and
target park, EV allowed (N0 100), age offset. Three pools, each leave-one-target-season-out, IP_T weighted:
  A  full design with Stuff+           T 2022-2026 (5)
  B  no Stuff+                         T 2020-2026 (7)
  C  no Stuff+, no park, no EV         T 2018-2026 (9)   more replicates for the target question itself

Usage: .venv/bin/python scripts/research/projection/pit_target_mix.py
Output: console + data/_proj/_pit_target_mix.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pit_ev_addon as pe
import pit_horizon_backtest as ph
import pit_rate_backtest as pr
import pit_stuff_addon as pst

ROOT, P = pr.ROOT, pr.P
BASE = 2026
PIT_EXP_K, N0_EV = 20, 100
WS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def main():
    S = {y: pr.season(y) for y in range(2015, BASE + 1)}
    # component rates, centered on the season's BF-weighted mean
    for y in S:
        L = {r['id']: r for r in json.load(open(os.path.join(P, f'lines_pitching_{y}.json')))}
        tot = {c: 0.0 for c in ('k', 'bb', 'hr')}; bf = 0.0
        for pid, s in S[y].items():
            l = L[pid]
            s['k'] = int(l.get('strikeOuts') or 0) / s['bf']
            s['bb'] = (int(l.get('baseOnBalls') or 0) + int(l.get('hitByPitch') or 0)) / s['bf']
            s['hr'] = int(l.get('homeRuns') or 0) / s['bf']
            for c in tot:
                tot[c] += s[c] * s['bf']
            bf += s['bf']
        for s in S[y].values():
            for c in tot:
                s[c] -= tot[c] / bf
    stuff = json.load(open(os.path.join(ROOT, 'data', '_era_internal_stuff.json')))
    H1 = json.load(open(os.path.join(P, '_pit_horizon_backtest.json')))['1']['pooled']
    par = (H1['d'], H1['n0'], H1['peak'], H1['yi'], H1['od'])
    pl = {y: json.load(open(os.path.join(P, f'lines_pitching_{y}.json'))) for y in range(2017, BASE + 1)}
    club = {y: {r['id']: r.get('team') for r in pl[y]} for y in pl}
    lgr = {y: 27 * sum(int(r.get('runs') or 0) for r in pl[y]) / sum(int(r.get('outs') or 0) for r in pl[y]) for y in pl}
    PF = json.load(open(os.path.join(P, 'park_factors_hist.json')))
    tab, lg = pe.ev_table()

    def peff(y, team):
        pf = PF.get(str(y), {}).get(str(team))
        return 0.0 if pf is None else ((pf / 100 + 1) / 2 - 1) * lgr[y]

    def rows_all(B):
        T = B + 1
        return [(pid, t, [S[B - k].get(pid) for k in range(3)]) for pid, t in S[T].items() if any(S[B - k].get(pid) for k in range(3))]

    def chan(rows, c, n0=None):
        out = []
        for _, _, hist in rows:
            num = den = 0.0
            for k, h in enumerate(hist):
                if h:
                    num += par[0] ** k * h['bf'] * h[c]; den += par[0] ** k * h['bf']
            out.append(num / (den + (par[1] if n0 is None else n0)))
        return np.array(out)

    def design(rows, B, use_stuff, use_park, use_ev, comps=False, only=None, n0=None):
        X = ph.feats(rows, 1, *par)[0]
        cols = [X[:, :-1]]
        if use_stuff:
            cols.append(pst.stuff_channel(rows, B + 1, stuff, H1['d'], 250)[0])
        cols.append(np.array([1 / (1 + sum(h['bf'] for h in hist if h) / PIT_EXP_K) for _, _, hist in rows]))
        if use_park:
            pk = []
            for pid, _, hist in rows:
                num = den = 0.0
                for k, h in enumerate(hist):
                    if h:
                        num += par[0] ** k * h['bf'] * peff(B - k, club[B - k].get(pid)); den += par[0] ** k * h['bf']
                pk.append((num / den if den else 0.0, peff(B + 1, club[B + 1].get(pid))))
            cols.append(np.array(pk))
        if use_ev:
            ev = []
            for pid, _, _ in rows:
                num = den = 0.0
                for k in range(3):
                    r = tab[B - k].get(int(pid))
                    if r:
                        num += par[0] ** k * r[1] * (r[0] - lg[B - k]); den += par[0] ** k * r[1]
                ev.append(num / (den + N0_EV) if den + N0_EV > 0 else 0.0)
            cols.append(np.array(ev))
        if comps:
            cols += [chan(rows, c, n0) for c in (only or ('k', 'bb', 'hr'))]
        cols.append(X[:, -1])
        return np.column_stack(cols)

    res = {}
    for lab, Ts, us, upk, uev in (('A full design, T 2022-2026', list(range(2022, 2027)), True, True, True),
                                  ('B no Stuff+, T 2020-2026', list(range(2020, 2027)), False, True, True),
                                  ('C no Stuff+/park/EV, T 2018-2026', list(range(2018, 2027)), False, False, False)):
        R = {T: rows_all(T - 1) for T in Ts}
        Y = {k: {T: np.array([r[1][k] for r in R[T]]) for T in Ts} for k in ('ra9', 'fip')}
        W = {T: np.array([r[1]['ip'] for r in R[T]]) for T in Ts}
        n = len(Ts)
        out = {}
        for comps in (False, True):
            X = {T: design(R[T], T - 1, us, upk, uev, comps) for T in Ts}
            L = {k: np.zeros((len(WS), n)) for k in ('ra9', 'fip')}
            for i, w in enumerate(WS):
                for j, T in enumerate(Ts):
                    tr = [s for s in Ts if s != T]
                    ytr = np.concatenate([(1 - w) * Y['ra9'][s] + w * Y['fip'][s] for s in tr])
                    p, _ = pr.fit_predict(np.vstack([X[s] for s in tr]), ytr, np.concatenate([W[s] for s in tr]), X[T])
                    # the mixed-target prediction sits on a mixed level; each score removes its own held-out mean gap
                    # using the TRAINING seasons' gap between the mix and the scored target (no target-season information)
                    for k in ('ra9', 'fip'):
                        ptr, _ = pr.fit_predict(np.vstack([X[s] for s in tr]), ytr, np.concatenate([W[s] for s in tr]), np.vstack([X[s] for s in tr]))
                        wt = np.concatenate([W[s] for s in tr]); yk = np.concatenate([Y[k][s] for s in tr])
                        if w == 0.0 and k == 'ra9':
                            a, b = 0.0, 1.0          # the shipped fit, untouched
                        else:                        # level and scale of the scored target, from the training seasons
                            sw = np.sqrt(wt); A = np.column_stack([np.ones(len(ptr)), ptr])
                            (a, b), *_ = np.linalg.lstsq(A * sw[:, None], yk * sw, rcond=None)
                        L[k][i, j] = pr.wmse(a + b * p, Y[k][T], W[T])
            out[comps] = L
        base = out[False]
        print(f'\n== {lab}  (n {[len(R[T]) for T in Ts]})')
        print('   shipped fit (w 0): RA9 MSE ' + f"{base['ra9'][0].mean():.4f}" + '  FIP MSE ' + f"{base['fip'][0].mean():.4f}")
        print('   target mix w: change in held-out MSE against w 0, % (SE over seasons, seasons better)')
        for i, w in enumerate(WS):
            s = f'   w {w:.1f}'
            for k in ('ra9', 'fip'):
                d = 100 * (base[k][i] - base[k][0]) / base[k][0]
                s += f'   {k.upper()} {d.mean():+6.2f} ({d.std(ddof=1)/np.sqrt(n):.2f}, {int((d < 0).sum())}/{n})'
            print(s)
        # nested choice of w on RA9 alone
        ch = [int(np.argmin(base['ra9'][:, [k for k in range(n) if k != j]].mean(axis=1))) for j in range(n)]
        held = np.array([base['ra9'][ch[j], j] for j in range(n)]); d = 100 * (held - base['ra9'][0]) / base['ra9'][0]
        heldf = np.array([base['fip'][ch[j], j] for j in range(n)]); df = 100 * (heldf - base['fip'][0]) / base['fip'][0]
        print(f'   w chosen on the other seasons by RA9: {[WS[c] for c in ch]} -> RA9 {d.mean():+.2f}% (SE {d.std(ddof=1)/np.sqrt(n):.2f}, {int((d < 0).sum())}/{n}), '
              f'FIP {df.mean():+.2f}% (SE {df.std(ddof=1)/np.sqrt(n):.2f}, {int((df < 0).sum())}/{n})')
        c = out[True]
        for k in ('ra9', 'fip'):
            d = 100 * (c[k][0] - base[k][0]) / base[k][0]
            print(f'   + K, BB, HR rate channels (w 0): {k.upper()} {d.mean():+.2f}% (SE {d.std(ddof=1)/np.sqrt(n):.2f}, {int((d < 0).sum())}/{n})')
        # which component, and its shrinkage (BF), RA9 target, shipped fit
        N0C = [50, 100, 250, 500, 1000, 2000, 4000]
        comp_curves = {}
        for only in (('k',), ('bb',), ('hr',), ('k', 'bb'), ('k', 'bb', 'hr')):
            line = []
            for n0 in N0C:
                Xc = {T: design(R[T], T - 1, us, upk, uev, True, only, n0) for T in Ts}
                l = []
                for T in Ts:
                    tr = [s for s in Ts if s != T]
                    p, _ = pr.fit_predict(np.vstack([Xc[s] for s in tr]), np.concatenate([Y['ra9'][s] for s in tr]), np.concatenate([W[s] for s in tr]), Xc[T])
                    l.append(pr.wmse(p, Y['ra9'][T], W[T]))
                d = 100 * (np.array(l) - base['ra9'][0]) / base['ra9'][0]
                line.append((n0, d.mean(), d.std(ddof=1) / np.sqrt(n), int((d < 0).sum())))
            comp_curves['+'.join(only)] = line
            print(f"   channel {'+'.join(only):8s} RA9 % by N0: " + '  '.join(f'{n0}:{m:+.2f}({se:.2f},{wn}/{n})' for n0, m, se, wn in line))
        res[lab] = {'ws': WS, 'ra9': base['ra9'].tolist(), 'fip': base['fip'].tolist(), 'comps_ra9': c['ra9'][0].tolist(), 'comps_fip': c['fip'][0].tolist(),
                    'w_nested': [WS[x] for x in ch], 'comp_curves': comp_curves}
    fn = os.path.join(P, '_pit_target_mix.json')
    with open(fn + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

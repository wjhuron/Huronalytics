"""pt_stated_starter.py: innings for a pitcher whose NEXT-season role is stated as starter (2026-11-28, research only).

Six free agents carry a stated SP role (ROLE_SP in build_free_agents.py): under half of their 2026 games were starts, but
they will be signed as starters. Their hpWAR rate is the starter rate; their total still multiplies it by the playing-time
model's innings, which read a swingman's base season and do not know the stated role.

No backtest can know a role in advance, so "the model with the role told to it" has to condition on the target season:
    cond   E(IP_T | he pitches in T AND at least half of his games in T are starts), OLS on the shipped columns,
           fit on the pitcher-seasons that met the condition; times the shipped model's chance that he pitches at all.
This is NOT a forecast for an ordinary pitcher: holding a starting job follows performance, so the condition selects on
the outcome. It is the right quantity only where the role is an input someone states, which is the case here.

Reads, each leaving the target season out:
  1. every pitcher who started at least half of his games in T: cond against the shipped model (shipped must be low there)
  2. the slice like the six: start share .2 to .5 in B with 8 or more starts, and a starter in T: both models' bias and error
  3. how often that slice IS a starter in T, and what the others threw: the size of the bet in the stated role
  4. the six, 2027: shipped innings, cond innings, and the hpWAR total at each

Usage: .venv/bin/python scripts/research/projection/pt_stated_starter.py
Output: console + data/_proj/_pt_stated_starter.json
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pt_backtest as PT

ROOT = os.path.dirname(os.path.dirname(PT.P))
P = PT.P
TARGETS = PT.TARGETS
BASE = 2026
SP_T = PT.STARTER_SHARE_T


def main():
    side = 'pit'
    lo = TARGETS[0] - 10
    S = {y: PT.pitch_season(y) for y in range(lo, BASE + 1)}
    L = {y: PT.raw_lines(side, y) for y in S}
    A = {y: PT.aaa_pt(y, 'outs') for y in S}
    S[BASE + 1] = {}
    cols, extra = PT.ARMS[side]['full'], PT.EXTRA[side]
    R = {T: PT.rows_ext(side, S, L, A, T - 1) for T in TARGETS}
    X = {T: PT.design_ext(R[T], cols, extra) for T in TARGETS}
    Y = {T: np.array([y for _, _, y in R[T]]) for T in TARGETS}
    shT = {T: np.array([(S[T].get(pid) or {}).get('gs', np.nan) for pid, _, _ in R[T]]) for T in TARGETS}   # start share in T (nan: did not pitch)
    shB = {T: np.array([f['gs'] for _, f, _ in R[T]]) for T in TARGETS}
    gsB = {T: np.array([f['gs0'] for _, f, _ in R[T]]) for T in TARGETS}
    ipB = {T: np.array([f['pt0'] for _, f, _ in R[T]]) for T in TARGETS}

    def fit_cond(tr):
        Xtr = np.vstack([X[t] for t in tr]); Ytr = np.concatenate([Y[t] for t in tr]); st = np.concatenate([shT[t] for t in tr])
        b = PT.starter_fit(Xtr, Ytr, st)
        return b, PT.logit_fit(Xtr, (Ytr > 0).astype(float)), Ytr.max()

    ship, cond_if, cond = {}, {}, {}
    for T in TARGETS:
        tr = [t for t in TARGETS if t != T]
        Xtr = np.vstack([X[t] for t in tr]); Ytr = np.concatenate([Y[t] for t in tr])
        ship[T] = PT.twopart_predict(Xtr, Ytr, X[T], Ytr.max())
        b, pf, cap = fit_cond(tr)
        cond_if[T] = np.clip(X[T] @ b, 0, cap)            # innings IF he pitches as a starter
        cond[T] = pf(X[T]) * cond_if[T]

    def cat(d, masks):
        return np.concatenate([d[T][masks[T]] for T in TARGETS])

    res = {}
    print('held out by target season, 2016-2026 less 2020')
    slices = {
        '1. every starter in T (start share_T >= .5)': {T: shT[T] >= SP_T for T in TARGETS},
        '2. swingman in B (share .2-.5, 8+ GS) AND starter in T': {T: (shB[T] >= 0.2) & (shB[T] < 0.5) & (gsB[T] >= 8) & (shT[T] >= SP_T) for T in TARGETS},
        '2b. the same, base IP 80-140 (the six run 96-135)': {T: (shB[T] >= 0.2) & (shB[T] < 0.5) & (gsB[T] >= 8) & (ipB[T] >= 80) & (ipB[T] <= 140) & (shT[T] >= SP_T) for T in TARGETS},
    }
    for lab, M in slices.items():
        y = cat(Y, M); a = cat(ship, M); c = cat(cond_if, M); c2 = cat(cond, M)
        print(f'  {lab}: n {len(y)}, actual {y.mean():.1f} IP | shipped {a.mean():.1f} (bias {np.mean(y-a):+.1f}, RMSE {np.sqrt(np.mean((y-a)**2)):.1f}) | '
              f'cond, given he pitches {c.mean():.1f} (bias {np.mean(y-c):+.1f}, RMSE {np.sqrt(np.mean((y-c)**2)):.1f}) | cond x chance he pitches {c2.mean():.1f} (bias {np.mean(y-c2):+.1f})')
        res[lab] = {'n': int(len(y)), 'actual': float(y.mean()), 'shipped': float(a.mean()), 'cond_if': float(c.mean()), 'cond': float(c2.mean())}
    # 3. the bet
    for lab, extra_m in (('share .2-.5, 8+ GS in B', lambda T: np.ones(len(Y[T]), bool)), ('the same, base IP 80-140', lambda T: (ipB[T] >= 80) & (ipB[T] <= 140)),
                         ('the same, base IP 80-140, age 30+', lambda T: (ipB[T] >= 80) & (ipB[T] <= 140) & (np.array([f['age'] for _, f, _ in R[T]]) >= 30))):
        M = {T: (shB[T] >= 0.2) & (shB[T] < 0.5) & (gsB[T] >= 8) & extra_m(T) for T in TARGETS}
        y = cat(Y, M); st = cat(shT, M); a = cat(ship, M)
        sp = (y > 0) & (st >= SP_T); rp = (y > 0) & (st < SP_T)
        print(f'  3. {lab}: n {len(y)}; starter in T {sp.mean():.0%} (mean {y[sp].mean():.1f} IP), reliever or swing in T {rp.mean():.0%} (mean {y[rp].mean():.1f} IP), '
              f'did not pitch {np.mean(y == 0):.0%}; all {y.mean():.1f} IP against shipped {a.mean():.1f}')
        res['3. ' + lab] = {'n': int(len(y)), 'p_sp': float(sp.mean()), 'ip_sp': float(y[sp].mean()), 'p_rp': float(rp.mean()), 'ip_rp': float(y[rp].mean()), 'p_out': float(np.mean(y == 0))}

    # 4. the six
    b, pf, cap = fit_cond(TARGETS)
    Rb = PT.rows_ext(side, S, L, A, BASE)
    Xb = PT.design_ext(Rb, cols, extra)
    idx = {pid: i for i, (pid, _, _) in enumerate(Rb)}
    fa = json.load(open(os.path.join(ROOT, 'data', 'free_agents.json')))['players']
    hp = json.load(open(os.path.join(ROOT, 'data', 'hpwar_projections.json')))['pitchers']
    proj = {r['mlbId']: r for r in csv.DictReader(open(os.path.join(P, 'projections_pitchers.csv')))}
    meta = json.load(open(os.path.join(ROOT, 'data', 'metadata_rs.json')))
    war, rpw = meta['eraPlusConstants']['war'], meta['hwarConstants']['rpw']
    print('\n4. the stated starters, 2027 (rate per 180 IP is unchanged):')
    out = []
    for e in fa:
        if e.get('role') != 'SP':
            continue
        i = idx[e['mlbId']]; f = Rb[i][1]; rec = hp[str(e['mlbId'])]; r = proj[str(e['mlbId'])]
        ip_if = float(np.clip(Xb[i] @ b, 0, cap)); pp = float(pf(Xb[i:i + 1])[0]); ipc = pp * ip_if
        per9 = (war['lgRA9'] - float(r['RA9_SP_2027'])) / rpw + war['replSp']
        print(f"   {e['name']:26s} 2026: {f['pt0']:.0f} IP, {f['gs0']:.0f} GS of {f['g0']:.0f} G, age 2027 {f['age']:.0f} | shipped {rec['pt']:.0f} IP, total {rec['tot']:.2f} | "
              f"as a starter: {ip_if:.0f} IP if he pitches x {pp:.2f} = {ipc:.0f} IP, total {per9 * ipc / 9:.2f}")
        out.append({'id': e['mlbId'], 'name': e['name'], 'shipped_ip': rec['pt'], 'shipped_tot': rec['tot'], 'cond_if': ip_if, 'p': pp, 'cond_ip': ipc, 'cond_tot': per9 * ipc / 9})
    res['six'] = out
    fn = os.path.join(P, '_pt_stated_starter.json')
    with open(fn + '.tmp', 'w') as fh:
        json.dump(res, fh, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

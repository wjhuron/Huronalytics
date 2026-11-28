"""pt_backtest.py: next-season playing time (pitcher IP, hitter PA) for a TOTAL hpWAR.

hpWAR ships as a rate (per 180 IP / 60 IP / 600 PA). A total needs projected playing time. The pool is
the projection pool (project_players.py): every player with MLB history in B-2..B (pitchers >= 1 BF,
position players excluded; hitters >= 1 PA, pitchers excluded). Truth: MLB IP or PA in T = B + 1, and a
player who does not reach the majors in T counts as 0. A total projection has to carry that risk, so the
zeros stay in the score.

Arms (each scored per player, unweighted MSE of IP_T or PA_T, OLS refit leaving the target season out):
  marcel   Tango's published playing-time rule. Hitters .5 PA1 + .1 PA2 + 200. Pitchers .5 IP1 + .1 IP2
           + 60 if a starter in B (GS/G > .5) else + 25.
  hist     OLS on PT_B, PT_B-1, PT_B-2 (and GS share in B for pitchers)
  full     hist + age, age^2 + shrunk quality history + Triple-A PT in B (+ catcher flag for hitters)
Predictions are clipped to [0, max PT_T in the training seasons].

SHIPPED MODEL (2026-11-28, per Wally): project() is the TWO-PART model, P(plays in T) by a ridge logistic times E(PT | plays)
by OLS on the players who played, both on the `full` columns plus EXTRA (games and PT per game in B, starts and saves + holds
for pitchers, MLB PT in B-3..B-9, sqrt(PT_B), PT_B x age, PT_B x PT_B-1). scripts/research/projection/pt_model_arms.py holds the
test: against `full`, held out by target season, hitters RMSE 129.1 against 131.4 PA (-3.55% MSE, SE .66, 10/10), pitchers 33.07
against 33.35 IP (-1.58%, SE .53, 9/10). The columns carry most of it (two-part on the `full` columns alone: -.63% and -.40%). The
logistic ridge is flat from 1e-6 to 1. xgboost on the same columns reads -4.1% and -2.0% and was not taken: the two-part model
needs no package in the build. Against Steamer's preseason playing time it closes 6 to 15% of the gap in r; the rest is roster news.
main() below still prints the marcel / hist / full arms, the record of the earlier choice.

Quality (history d^k by PT, shrunk to league at N0 PT):
  pitchers  RA9 and FIP deltas from the season league;  hitters OPS delta.
Swept 2026-10-07 on the full arm (LOSO RMSE, nested choice validated per season):
  pitchers  FLAT: d .5-.8 x N0 500-2000 spans .03 IP; the nested choice beat the rate model's (.65, 500)
            in 3/10, so (.65, 500) stays. "Flat, so anything here works."
  hitters   d .3 interior (.2 131.46, .3 131.41, .4 131.46); N0 improves monotonically toward the LIMIT
            form, flat beyond 4000 (<.03 PA), so N0 = None: the PA-weighted total of the OPS delta per
            1000 PA (quality times playing time, which is what decides a job). Nested choice beat the
            borrowed (.7, 450) in 9/10, RMSE 131.46 vs 132.22.

2020 (60 games): history counting stats are scaled by 162/60 and T = 2020 is not a target. A convention.
Targets 2016-2026 minus 2020 (usage drifts: starter innings fell over the period; a recent window).

Usage: python3 scripts/research/projection/pt_backtest.py
Output: console + data/_proj/_pt_backtest.json
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P = os.path.join(ROOT, 'data', '_proj')
TARGETS = [T for T in range(2016, 2027) if T != 2020]
SCALE = {2020: 162 / 60}
PIT_Q = (0.65, 500)
HIT_Q = (0.3, None)     # None: the limit form, see the docstring


def load(kind, y):
    path = os.path.join(P, f'{kind}_{y}.json')
    return json.load(open(path)) if os.path.exists(path) else []


def pitch_season(y):
    out = {}
    for r in load('lines_pitching', y):
        if r.get('pos') not in ('P', 'TWP'):
            continue
        outs, bf = int(r.get('outs') or 0), int(r.get('battersFaced') or 0)
        if bf <= 0:
            continue
        g, gs = int(r.get('gamesPlayed') or 0), int(r.get('gamesStarted') or 0)
        k, bb, hbp, hr = (int(r.get(c) or 0) for c in ('strikeOuts', 'baseOnBalls', 'hitByPitch', 'homeRuns'))
        ip = outs / 3
        out[r['id']] = {'ip': ip * SCALE.get(y, 1), 'bf': bf * SCALE.get(y, 1), 'age': r.get('age'),
                        'gs': gs / g if g else 0.0,
                        'ra9': 9 * int(r.get('runs') or 0) / ip if ip else None,
                        'fip': (13 * hr + 3 * (bb + hbp) - 2 * k) / ip if ip else None, 'raw_ip': ip}
    for c in ('ra9', 'fip'):
        v = [(s[c], s['raw_ip']) for s in out.values() if s[c] is not None and s['raw_ip'] > 0]
        lg = sum(a * b for a, b in v) / sum(b for _, b in v)
        for s in out.values():
            if s[c] is not None:
                s[c] -= lg
    return out


def hit_season(y):
    out = {}
    for r in load('lines_hitting', y):
        if r.get('pos') == 'P':
            continue
        pa = int(r.get('plateAppearances') or 0)
        if pa <= 0:
            continue
        ops = float(r['ops']) if r.get('ops') not in (None, '', '-.--', '.---') else None
        out[r['id']] = {'pa': pa * SCALE.get(y, 1), 'raw_pa': pa, 'age': r.get('age'), 'pos': r.get('pos'), 'ops': ops}
    v = [(s['ops'], s['raw_pa']) for s in out.values() if s['ops'] is not None]
    lg = sum(a * b for a, b in v) / sum(b for _, b in v)
    for s in out.values():
        if s['ops'] is not None:
            s['ops'] -= lg
    return out


def aaa_pt(y, key):
    return {r['id']: int(r.get(key) or 0) / (3 if key == 'outs' else 1) for r in load('aaa_lines_' + ('pitching' if key == 'outs' else 'hitting'), y)}


def shrunk(hist, ch, wkey, d, n0):
    num = den = 0.0
    for k, h in enumerate(hist):
        if h and h.get(ch) is not None:
            num += d ** k * h[wkey] * h[ch]; den += d ** k * h[wkey]
    if n0 is None:
        return num / 1000.0
    return num / (den + n0) if den + n0 > 0 else 0.0


def rows(side, S, A, B):
    T = B + 1
    pt = 'ip' if side == 'pit' else 'pa'
    ids = set().union(*[set(S[B - k]) for k in range(3)])
    out = []
    for pid in ids:
        hist = [S[B - k].get(pid) for k in range(3)]
        h0 = next(h for h in hist if h)
        k0 = hist.index(h0)
        age = (h0['age'] or 28) + k0 + 1
        t = S[T].get(pid)
        y = (t['raw_ip'] if side == 'pit' else t['raw_pa']) if t else 0.0
        f = {'pt0': hist[0][pt] if hist[0] else 0.0, 'pt1': hist[1][pt] if hist[1] else 0.0,
             'pt2': hist[2][pt] if hist[2] else 0.0, 'age': age, 'aaa': A[B].get(pid, 0.0)}
        if side == 'pit':
            f['gs'] = hist[0]['gs'] if hist[0] else (h0['gs'])
            f['q_ra9'] = shrunk(hist, 'ra9', 'bf', *PIT_Q)
            f['q_fip'] = shrunk(hist, 'fip', 'bf', *PIT_Q)
        else:
            f['q_ops'] = shrunk(hist, 'ops', 'pa', *HIT_Q)
            f['c'] = 1.0 if h0.get('pos') == 'C' else 0.0
        out.append((pid, f, y))
    return out


def marcel(side, R):
    if side == 'pit':
        return np.array([0.5 * f['pt0'] + 0.1 * f['pt1'] + (60 if f['gs'] > 0.5 else 25) for _, f, _ in R])
    return np.array([0.5 * f['pt0'] + 0.1 * f['pt1'] + 200 for _, f, _ in R])


ARMS = {
    'pit': {'hist': ['pt0', 'pt1', 'pt2', 'gs'],
            'full': ['pt0', 'pt1', 'pt2', 'gs', 'age', 'age2', 'q_ra9', 'q_fip', 'aaa', 'gs_pt0']},
    'hit': {'hist': ['pt0', 'pt1', 'pt2'],
            'full': ['pt0', 'pt1', 'pt2', 'age', 'age2', 'q_ops', 'aaa', 'c', 'q_pt0']},
}


def design(R, cols):
    X = []
    for _, f, _ in R:
        g = dict(f)
        g['age2'] = (f['age'] - 28) ** 2
        g['gs_pt0'] = f.get('gs', 0) * f['pt0']
        g['q_pt0'] = f.get('q_ops', 0) * f['pt0']
        X.append([1.0] + [g[c] for c in cols])
    return np.array(X)


# ---- the shipped playing-time model (2026-11-28): two parts on the `full` columns plus games, career and shape columns.
# pt_model_arms.py: against the one-OLS `full` arm, held out by target season, hitters -3.55% MSE (SE .66, 10/10) and pitchers
# -1.58% (SE .53, 9/10); it removes the full arm's bias at the edges (no MLB time in B: -15.7 PA to +1.2; 100-300 PA: +14.9 to +2.6).
EXTRA = {
    'pit': ['g0', 'ptg0', 'gs0', 'svh0', 'career', 'sq0', 'pt0_age', 'pt0_pt1'],
    'hit': ['g0', 'ptg0', 'career', 'sq0', 'pt0_age', 'pt0_pt1'],
}
LOGIT_L2 = 1e-3     # ridge on the standardized logistic; held-out error is flat from 1e-6 to 1 (pt_model_arms.py l2 sweep)


def raw_lines(side, y):
    return {r['id']: r for r in load('lines_pitching' if side == 'pit' else 'lines_hitting', y)}


def rows_ext(side, S, L, A, B):
    """rows() plus the columns of EXTRA: games and PT per game in B (starts and saves + holds for pitchers), MLB PT summed
    over B-3..B-9, and three shape terms. S and L must reach back to B - 9."""
    ptk = 'ip' if side == 'pit' else 'pa'
    out = []
    for pid, f, y in rows(side, S, A, B):
        f = dict(f)
        l = L[B].get(pid) or {}
        sc = SCALE.get(B, 1)
        g = int(l.get('gamesPlayed') or 0) * sc
        f['g0'] = g
        f['ptg0'] = f['pt0'] / g if g else 0.0
        if side == 'pit':
            f['gs0'] = int(l.get('gamesStarted') or 0) * sc
            f['svh0'] = (int(l.get('saves') or 0) + int(l.get('holds') or 0)) * sc
        f['career'] = sum((S[B - k].get(pid) or {}).get(ptk, 0.0) for k in range(3, 10))
        f['sq0'] = np.sqrt(f['pt0'])
        f['pt0_age'] = f['pt0'] * (f['age'] - 28)
        f['pt0_pt1'] = f['pt0'] * f['pt1'] / 100.0
        out.append((pid, f, y))
    return out


def design_ext(R, cols, extra):
    X0 = design(R, cols)
    if not extra:
        return X0
    return np.column_stack([X0, np.array([[f[c] for c in extra] for _, f, _ in R])])


def logit_fit(X, y, l2=LOGIT_L2, it=60):
    """Ridge logistic by Newton steps on standardized columns (column 0 is the intercept). Returns a predictor."""
    mu = X.mean(axis=0); sd = X.std(axis=0); sd[sd == 0] = 1.0; mu[0] = 0.0; sd[0] = 1.0
    Z = (X - mu) / sd
    b = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ b))
        W = p * (1 - p) + 1e-9
        H = Z.T @ (Z * W[:, None]) + l2 * np.eye(Z.shape[1])
        b = b + np.linalg.solve(H, Z.T @ (y - p) - l2 * b)
    return lambda Xn: 1 / (1 + np.exp(-((Xn - mu) / sd) @ b))


def twopart_predict(Xtr, Ytr, Xte, cap, l2=LOGIT_L2):
    """P(plays in T) x E(PT | plays): the logistic on every row, the OLS on the rows that played."""
    pf = logit_fit(Xtr, (Ytr > 0).astype(float), l2)
    m = Ytr > 0
    b, *_ = np.linalg.lstsq(Xtr[m], Ytr[m], rcond=None)
    return np.clip(pf(Xte) * np.clip(Xte @ b, 0, cap), 0, cap)


def project(side, base):
    """Fit the two-part model on every target season and project T = base + 1 for the base pool.
    Returns {mlbId: projected IP or PA}."""
    lo = TARGETS[0] - 10
    S = {y: (pitch_season if side == 'pit' else hit_season)(y) for y in range(lo, base + 1)}
    L = {y: raw_lines(side, y) for y in S}
    A = {y: aaa_pt(y, 'outs' if side == 'pit' else 'plateAppearances') for y in S}
    S[base + 1] = {}
    cols, extra = ARMS[side]['full'], EXTRA[side]
    R = {T: rows_ext(side, S, L, A, T - 1) for T in TARGETS}
    X = np.vstack([design_ext(R[T], cols, extra) for T in TARGETS])
    Y = np.concatenate([np.array([y for _, _, y in R[T]]) for T in TARGETS])
    Rb = rows_ext(side, S, L, A, base)
    p = twopart_predict(X, Y, design_ext(Rb, cols, extra), Y.max())
    if not np.isfinite(p).all() or len(p) < 300:
        raise RuntimeError(f'pt_backtest.project({side}): {len(p)} rows, finite {int(np.isfinite(p).sum())}; the season lines are incomplete. '
                           f'Re-run scripts/research/projection/pull_season_lines.py.')
    return {pid: float(v) for (pid, _, _), v in zip(Rb, p)}


STARTER_SHARE_T = 0.5      # "a starter in T": at least half of his games in T are starts (the SP_SHARE convention of build_hpwar.py)


def starter_fit(X, Y, share_t):
    """E(IP_T | he pitches in T as a starter): OLS on the pitcher-seasons that met the condition. share_t is the start share
    in T (nan where he did not pitch). Returns the coefficients."""
    m = (Y > 0) & (share_t >= STARTER_SHARE_T)
    b, *_ = np.linalg.lstsq(X[m], Y[m], rcond=None)
    return b


def project_stated_starters(base, ids):
    """Innings in T = base + 1 for pitchers whose NEXT-season role is STATED as starter (ROLE_SP in build_free_agents.py):
    the shipped chance that he pitches at all x E(IP | he pitches as a starter). pt_stated_starter.py: on swingmen who did
    start the next season (start share .2-.5 and 8+ starts in B), held out by season, the two-part model read 71 IP against
    111 actual and this read 110. Conditioning on the target role selects on the outcome, so this is NOT a forecast for a
    pitcher whose role nobody stated. Returns {mlbId: IP} for the ids found in the base pool."""
    side = 'pit'
    lo = TARGETS[0] - 10
    S = {y: pitch_season(y) for y in range(lo, base + 1)}
    L = {y: raw_lines(side, y) for y in S}
    A = {y: aaa_pt(y, 'outs') for y in S}
    S[base + 1] = {}
    cols, extra = ARMS[side]['full'], EXTRA[side]
    R = {T: rows_ext(side, S, L, A, T - 1) for T in TARGETS}
    X = np.vstack([design_ext(R[T], cols, extra) for T in TARGETS])
    Y = np.concatenate([np.array([y for _, _, y in R[T]]) for T in TARGETS])
    sh = np.concatenate([np.array([(S[T].get(pid) or {}).get('gs', np.nan) for pid, _, _ in R[T]]) for T in TARGETS])
    b = starter_fit(X, Y, sh)
    pf = logit_fit(X, (Y > 0).astype(float))
    Rb = rows_ext(side, S, L, A, base)
    Xb = design_ext(Rb, cols, extra)
    want = set(ids)
    return {pid: float(pf(Xb[i:i + 1])[0] * np.clip(Xb[i] @ b, 0, Y.max())) for i, (pid, _, _) in enumerate(Rb) if pid in want}


def main():
    out = {}
    for side in ('pit', 'hit'):
        S = {y: (pitch_season if side == 'pit' else hit_season)(y) for y in range(TARGETS[0] - 3, TARGETS[-1] + 1)}
        A = {y: aaa_pt(y, 'outs' if side == 'pit' else 'plateAppearances') for y in S}
        R = {T: rows(side, S, A, T - 1) for T in TARGETS}
        Y = {T: np.array([y for _, _, y in R[T]]) for T in TARGETS}
        cap = {T: max(Y[t].max() for t in TARGETS if t != T) for T in TARGETS}
        res = {'marcel': {T: float(((np.clip(marcel(side, R[T]), 0, cap[T]) - Y[T]) ** 2).mean()) for T in TARGETS}}
        preds = {}
        for arm, cols in ARMS[side].items():
            Xd = {T: design(R[T], cols) for T in TARGETS}
            res[arm] = {}
            preds[arm] = {}
            for T in TARGETS:
                tr = [t for t in TARGETS if t != T]
                beta, *_ = np.linalg.lstsq(np.vstack([Xd[t] for t in tr]), np.concatenate([Y[t] for t in tr]), rcond=None)
                p = np.clip(Xd[T] @ beta, 0, cap[T])
                preds[arm][T] = p
                res[arm][T] = float(((p - Y[T]) ** 2).mean())
        unit = 'IP' if side == 'pit' else 'PA'
        print(f'\n== {side}  (RMSE in {unit}; pool per season {[len(R[T]) for T in TARGETS]})')
        for arm in res:
            r = res[arm]
            wins = sum(r[T] < res['marcel'][T] for T in TARGETS)
            print(f'  {arm:7s} RMSE {np.sqrt(np.mean(list(r.values()))):6.1f}   ' +
                  ' '.join(f'{T % 100}:{np.sqrt(r[T]):5.1f}' for T in TARGETS) + (f'   beats marcel {wins}/{len(TARGETS)}' if arm != 'marcel' else ''))
        # calibration of the best arm by history playing time, pooled
        allp = np.concatenate([preds['full'][T] for T in TARGETS]); ally = np.concatenate([Y[T] for T in TARGETS])
        allm = np.concatenate([np.clip(marcel(side, R[T]), 0, cap[T]) for T in TARGETS])
        pt0 = np.array([f['pt0'] for T in TARGETS for _, f, _ in R[T]])
        bins = (0, 1, 30, 80, 150, 1e9) if side == 'pit' else (0, 1, 100, 300, 500, 1e9)
        print('  calibration by PT in B, actual - projected (full | marcel):')
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pt0 >= lo) & (pt0 < hi)
            print(f'    {unit}_B [{lo}, {hi if hi < 1e9 else "+"}) n {m.sum():5d}  actual {ally[m].mean():6.1f}  '
                  f'full {(ally[m] - allp[m]).mean():+6.1f}  marcel {(ally[m] - allm[m]).mean():+6.1f}')
        out[side] = {arm: {str(T): v for T, v in r.items()} for arm, r in res.items()}
    with open(os.path.join(P, '_pt_backtest.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()

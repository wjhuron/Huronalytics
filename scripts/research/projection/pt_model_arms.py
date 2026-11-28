"""pt_model_arms.py: can our own playing-time model close the gap to Steamer? (2026-11-28, research only)

pt_backtest.py's `full` arm is one OLS on a handful of columns. The assembled hpWAR backtest put the whole hitter gap
to Steamer on playing time (PA r .808 against .859, IP r .675 against .757). Steamer's file is preseason, so part of
that gap is roster news we cannot have in November. This asks how much of it is model form and missing columns.

Same pool, truth and scoring as pt_backtest.py: every player with MLB history in B-2..B, truth = MLB IP or PA in
T = B + 1 with absent players at 0, unweighted per-player error, fit leaving the target season out.

Arms (each adds to `full`):
  +games    games and PT per game in B (a bench bat and a hurt regular can share a PA total), starts and saves+holds
  +career   MLB PT in B-3..B-9 summed (established players keep jobs)
  +shape    sqrt(pt0), pt0 x age, pt0 x pt1 (the OLS is linear in a quantity with a floor at zero)
  +all      the three together
  gbm       xgboost on the +all columns. Settings are chosen inside each training set (leave-one-season-out again)
            from a small grid, so the held-out score never sees a setting chosen on it.
  twopart   P(plays in T) by logistic x E(PT | plays) by OLS, both on the +all columns

Reads: RMSE and r by season, wins against `full`, the paired gap with its SE over seasons, and r on the Steamer-matched
pool (T 2018, 2019, 2021-2025) next to Steamer's own r.

Usage: .venv/bin/python scripts/research/projection/pt_model_arms.py [hit pit] [--fast]
Output: console + data/_proj/_pt_model_arms.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pt_backtest as PT

P = PT.P
TARGETS = PT.TARGETS
FAST = '--fast' in sys.argv     # skip the xgboost arm (about 10 minutes)
GRID = [(2, 150, 0.05), (2, 400, 0.05), (3, 150, 0.05), (3, 400, 0.05), (4, 150, 0.05), (4, 400, 0.05), (6, 400, 0.05)]


def build(side):
    lo = TARGETS[0] - 10
    S = {y: (PT.pitch_season if side == 'pit' else PT.hit_season)(y) for y in range(lo, TARGETS[-1] + 1)}
    L = {y: PT.raw_lines(side, y) for y in S}
    A = {y: PT.aaa_pt(y, 'outs' if side == 'pit' else 'plateAppearances') for y in S}
    return {T: PT.rows_ext(side, S, L, A, T - 1) for T in TARGETS}


EXTRA = {
    'pit': {'+games': ['g0', 'ptg0', 'gs0', 'svh0'], '+career': ['career'], '+shape': ['sq0', 'pt0_age', 'pt0_pt1']},
    'hit': {'+games': ['g0', 'ptg0'], '+career': ['career'], '+shape': ['sq0', 'pt0_age', 'pt0_pt1']},
}
design = PT.design_ext
L2S = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def ols(Xtr, Ytr, Xte):
    b, *_ = np.linalg.lstsq(Xtr, Ytr, rcond=None)
    return Xte @ b


def gbm_pred(Xtr, Ytr, Xte, cfg):
    import xgboost as xgb
    d, n, lr = cfg
    m = xgb.XGBRegressor(max_depth=d, n_estimators=n, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=20, random_state=0, n_jobs=2, tree_method='hist')
    m.fit(Xtr, Ytr)
    return m.predict(Xte)


def run(side):
    R = build(side)
    Y = {T: np.array([y for _, _, y in R[T]]) for T in TARGETS}
    cap = {T: max(Y[t].max() for t in TARGETS if t != T) for T in TARGETS}
    cols = PT.ARMS[side]['full']
    ex = EXTRA[side]
    allx = ex['+games'] + ex['+career'] + ex['+shape']
    arms = {'full': [], '+games': ex['+games'], '+career': ex['+career'], '+shape': ex['+shape'], '+all': allx}
    pred = {a: {} for a in list(arms) + ['gbm', 'twopart']}
    chosen = {}
    for a, extra in arms.items():
        X = {T: design(R[T], cols, extra) for T in TARGETS}
        for T in TARGETS:
            tr = [t for t in TARGETS if t != T]
            pred[a][T] = np.clip(ols(np.vstack([X[t] for t in tr]), np.concatenate([Y[t] for t in tr]), X[T]), 0, cap[T])
    X = {T: design(R[T], cols, allx) for T in TARGETS}
    for T in TARGETS:
        tr = [t for t in TARGETS if t != T]
        Xtr = np.vstack([X[t] for t in tr]); Ytr = np.concatenate([Y[t] for t in tr])
        pred['twopart'][T] = PT.twopart_predict(Xtr, Ytr, X[T], cap[T])
        if FAST:
            continue
        # settings chosen inside the training seasons only
        inner = np.zeros(len(GRID))
        for v in tr:
            tr2 = [t for t in tr if t != v]
            X2 = np.vstack([X[t][:, 1:] for t in tr2]); Y2 = np.concatenate([Y[t] for t in tr2])
            for i, cfg in enumerate(GRID):
                inner[i] += ((np.clip(gbm_pred(X2, Y2, X[v][:, 1:], cfg), 0, cap[T]) - Y[v]) ** 2).mean()
        ci = int(np.argmin(inner)); chosen[T] = {'cfg': GRID[ci], 'inner_rmse': [float(np.sqrt(x / len(tr))) for x in inner]}
        pred['gbm'][T] = np.clip(gbm_pred(Xtr[:, 1:], Ytr, X[T][:, 1:], GRID[ci]), 0, cap[T])
        print(f'  {side} T {T}: gbm setting {GRID[ci]} (inner RMSE ' + ' '.join(f'{x:.1f}' for x in chosen[T]['inner_rmse']) + ')', flush=True)
    if FAST:
        del pred['gbm']
    else:
        pred['gbm+full'] = {T: (pred['gbm'][T] + pred['full'][T]) / 2 for T in TARGETS}
    # the two-part model's one constant (ridge on the logistic) and its column set
    X0 = {T: design(R[T], cols, []) for T in TARGETS}
    base_mse = np.array([((pred['full'][T] - Y[T]) ** 2).mean() for T in TARGETS])
    print(f'  {side}: two-part, held-out MSE against full, % (SE, seasons better) by logistic ridge l2; shipped {PT.LOGIT_L2}')
    for l2 in L2S:
        d = []
        for T in TARGETS:
            tr = [t for t in TARGETS if t != T]
            p = PT.twopart_predict(np.vstack([X[t] for t in tr]), np.concatenate([Y[t] for t in tr]), X[T], cap[T], l2)
            d.append(((p - Y[T]) ** 2).mean())
        d = 100 * (np.array(d) / base_mse - 1)
        print(f'     l2 {l2:g}: {d.mean():+.3f} ({d.std(ddof=1)/np.sqrt(len(d)):.2f}, {int((d < 0).sum())}/{len(d)})')
    d = []
    for T in TARGETS:
        tr = [t for t in TARGETS if t != T]
        p = PT.twopart_predict(np.vstack([X0[t] for t in tr]), np.concatenate([Y[t] for t in tr]), X0[T], cap[T])
        d.append(((p - Y[T]) ** 2).mean())
    d = 100 * (np.array(d) / base_mse - 1)
    print(f'     two-part on the full columns only (no games, career, shape): {d.mean():+.3f} ({d.std(ddof=1)/np.sqrt(len(d)):.2f}, {int((d < 0).sum())}/{len(d)})')

    unit = 'IP' if side == 'pit' else 'PA'
    mse = {a: np.array([((pred[a][T] - Y[T]) ** 2).mean() for T in TARGETS]) for a in pred}
    rr = {a: np.array([np.corrcoef(pred[a][T], Y[T])[0, 1] for T in TARGETS]) for a in pred}
    print(f'\n== {side}: LOSO over {len(TARGETS)} target seasons, pool {[len(R[T]) for T in TARGETS]}')
    res = {}
    for a in pred:
        d = (mse[a] - mse['full']) / mse['full']
        dr = rr[a] - rr['full']
        print(f'  {a:9s} RMSE {np.sqrt(mse[a].mean()):6.2f} {unit}  r {rr[a].mean():.4f}  MSE vs full {100*d.mean():+6.2f}% (SE {100*d.std(ddof=1)/np.sqrt(len(d)):.2f}) '
              f'better {int((d < 0).sum())}/{len(d)}  r gap {dr.mean():+.4f} (SE {dr.std(ddof=1)/np.sqrt(len(d)):.4f})')
        res[a] = {'rmse': float(np.sqrt(mse[a].mean())), 'r': float(rr[a].mean()), 'dmse_pct': (100 * d).tolist(), 'dr': dr.tolist()}
    # Steamer-matched pool
    print(f'  Steamer-matched pool, r with actual {unit} (absent = 0):')
    key = 'IP' if side == 'pit' else 'PA'
    rows = {a: [] for a in list(pred) + ['steamer']}
    for T in (2018, 2019, 2021, 2022, 2023, 2024, 2025):
        fn = os.path.join(P, 'fg', f"steamer_{T}_{'pit' if side == 'pit' else 'bat'}.json")
        st = {int(r['xMLBAMID']): float(r.get(key) or 0.0) for r in json.load(open(fn)) if r.get('xMLBAMID')}
        idx = [i for i, (pid, _, _) in enumerate(R[T]) if pid in st]
        sv = np.array([st[R[T][i][0]] for i in idx])
        for a in pred:
            rows[a].append(np.corrcoef(pred[a][T][idx], Y[T][idx])[0, 1])
        rows['steamer'].append(np.corrcoef(sv, Y[T][idx])[0, 1])
    for a in rows:
        v = np.array(rows[a]); g = v - np.array(rows['full']); gs = v - np.array(rows['steamer'])
        print(f'    {a:9s} r {v.mean():.4f}  vs full {g.mean():+.4f} (SE {g.std(ddof=1)/np.sqrt(len(g)):.4f}, {int((g > 0).sum())}/7)  '
              f'vs steamer {gs.mean():+.4f} (SE {gs.std(ddof=1)/np.sqrt(len(gs)):.4f}, {int((gs > 0).sum())}/7)')
        res.setdefault(a, {})['steamer_pool_r'] = v.tolist()
    # calibration of the candidates by PT in B
    pt0 = np.concatenate([[f['pt0'] for _, f, _ in R[T]] for T in TARGETS]); ally = np.concatenate([Y[T] for T in TARGETS])
    bins = (0, 1, 30, 80, 150, 1e9) if side == 'pit' else (0, 1, 100, 300, 500, 1e9)
    print('  calibration by PT in B, actual minus projected:')
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pt0 >= lo) & (pt0 < hi)
        print(f'    [{lo}, {hi if hi < 1e9 else "+"}) n {m.sum():5d} actual {ally[m].mean():6.1f} | ' +
              '  '.join(f"{a} {(ally[m] - np.concatenate([pred[a][T] for T in TARGETS])[m]).mean():+5.1f}" for a in [a for a in ('full', '+all', 'gbm', 'twopart') if a in pred]))
    if not FAST:
        res['gbm_chosen'] = {str(T): v for T, v in chosen.items()}
    return res


def main():
    sides = [a for a in sys.argv[1:] if a in ('hit', 'pit')] or ['hit', 'pit']
    out = {}
    for side in sides:
        out[side] = run(side)
    fn = os.path.join(P, '_pt_model_arms.json')
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(out)
    with open(fn + '.tmp', 'w') as f:
        json.dump(old, f, indent=1)
    os.replace(fn + '.tmp', fn)


if __name__ == '__main__':
    main()

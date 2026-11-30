#!/usr/bin/env python3
"""aaa_to_mlb_era.py: two MLB numbers for a Triple-A pitcher's next season (2026-11-30, per Wally).

Wally's third angle for a Triple-A pitcher: how will he pitch in MLB next season? (The first two: how he pitched in
Triple-A, hdERA+; how he will pitch in Triple-A, Pitcher+ on the Triple-A weights.) The raw hpERA from minor-league
pitches left the cards on 2026-11-17 because it was a weak, optimistic MLB forecast. This builds the forecast directly,
as two numbers:

  P(MLB)    the chance that he throws an MLB pitch next season
  MLB ERA   the ERA to expect next season IF he pitches in MLB

Data: a pitcher's Triple-A season Y (2023, 2024, 2025: data/_aaa_battery.json, the Hawk-Eye seasons; Stuff+ from
data/_milb_fa/_aaa_stuff_shipped.json) and the MLB lines of Y and Y + 1 (data/_proj/lines_pitching_*.json).
Every Triple-A rate is shrunk toward the Triple-A mean by pitches, n / (n + k), and read as a z against that season's
Triple-A pitchers with 300+ pitches. Only rates defined alike in the battery and in the 2026 pool are used (read()
prints both means). Loc+ changed design on 2026-11-18 and is not a candidate.

THE ERA, in parts (model COMPONENT). A first version fit MLB ERA straight on Triple-A rates (model DIRECT: K%, Stuff+,
ln pitches; 14 candidate sets were compared, commit 2d75eae9a). ERA over a median of 31 MLB innings is so noisy that the
fit could not see walks: the BB% coefficient read -.29, +.05 and -.03 in the three folds, so it was left out, and a
pitcher with a 25% Triple-A walk rate (Andrew Moore) read 3.79. Wally: that reads wrong. A walk costs runs in MLB
whoever issues it; what the Triple-A season can tell is how many walks he will issue. So the parts are forecast one at a
time, each against its own MLB rate, which a short MLB stint measures far better than ERA:
    MLB K%  next season  <-  Triple-A K%, Stuff+, whiff%          (weighted by MLB batters faced)
    MLB BB% next season  <-  Triple-A BB%
and the two are priced with the cost of a strikeout and of a walk measured on EVERY MLB pitcher-season 2023-2026
(ERA on K% and BB%, outs-weighted): that price does not depend on who the pitcher is. What is left of ERA after K and
BB (contact, home runs, and who gets the chance) is fit on Triple-A Stuff+ and ln(Triple-A pitches).
A model is scored on held-out target seasons (3 folds) by outs-weighted error against the league-mean guess and by its
calibration slope (1 = a forecast run is a real run). The printed table compares COMPONENT with DIRECT.

THE CHANCE: a ridge logistic on every Triple-A pitcher-season with 100+ pitches, target = an MLB pitch in Y + 1.
Inputs: Triple-A K%, BB%, Stuff+, ln(pitches), age, start share, and whether he pitched in MLB in Y. Scored held out by
season on log loss against the base rate, and by calibration in fifths.

Limits. The ERA is the ERA of the pitchers who reached MLB. A club promotes its better arms, so for an arm nobody would
promote it is optimistic; P(MLB) is the number that says how likely that is. Three target seasons; no replicate beyond
them. The chance does not know roster status (40-man, free agent, Rule 5), only what the season shows.

  read    the tables
  apply   the 2026 Triple-A pool -> data/_milb2026/aaa_mlb_era_2027.json   (read by build_aaa_free_agents.py)

  .venv/bin/python scripts/research/projection/aaa_to_mlb_era.py read
  .venv/bin/python scripts/research/projection/aaa_to_mlb_era.py apply
"""
import json
import os
import sys
from datetime import date

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data')
OUT = os.path.join(D, '_proj', '_aaa_to_mlb_era.json')
APPLIED = os.path.join(D, '_milb2026', 'aaa_mlb_era_2027.json')
BASE_SEASONS = (2023, 2024, 2025)
POOL_MIN = 300                      # pitches: the Triple-A pool that sets each season's mean and SD
BASE_MIN = 100                      # pitches: the smallest Triple-A season that gets a number (a convention)
# feature -> (battery key, 2026 pool key, sign so that higher = better, shrink k in pitches).
# k for K%, BB% and Stuff+ is the TRIPLE-A stabilization point, measured on the 2026 Triple-A halves
# (data/_milb2026/_aaa_pp_halves.json, 667 pitchers with 150+ pitches in each half, k = n (1 - r) / r): BB% 451, K% 432,
# Stuff+ 17. The MLB values (900, 398, 42) shrink a Triple-A walk rate too hard: walk rates spread wider in Triple-A,
# so they are real sooner. The other rows keep the MLB values of pitcherplus_full_audit.py (not measured in Triple-A).
FEATS = {
    'k':     ('k_pct', 'kPct', 1, 432.0),
    'bb':    ('bb_pct', 'bbPct', -1, 451.0),
    'whiff': ('whiff_pct', 'swStrPct', 1, 277.0),
    'gb':    ('gb_pct', 'gbPct', 1, 333.0),
    'velo':  ('ff_velo', 'fbVelo', 1, 20.0),
    'xwcon': ('xwobacon', 'xwOBAcon', -1, 3899.0),
    'stuff': ('stuff_plus', 'stuffScoreMLB', 1, 17.0),
}
DIRECT = ['k', 'stuff', 'lnn']
K_COLS = ['k', 'stuff', 'whiff']            # MLB K%
BB_COLS = ['bb']                            # MLB BB%
REST_COLS = ['stuff', 'lnn']                # ERA left after the K and BB price
P_COLS = ['k', 'bb', 'stuff', 'lnn', 'age', 'start', 'mlbY']
LOGIT_L2 = 1.0


def lines(kind, y):
    with open(os.path.join(D, '_proj', f'{kind}_{y}.json')) as f:
        return {int(r['id']): r for r in json.load(f)}


def mlb_league(mlb):
    o = sum(int(r.get('outs') or 0) for r in mlb.values())
    tbf = sum(int(r.get('battersFaced') or 0) for r in mlb.values())
    return {'era': 27.0 * sum(int(r.get('earnedRuns') or 0) for r in mlb.values()) / o,
            'k': sum(int(r.get('strikeOuts') or 0) for r in mlb.values()) / tbf,
            'bb': sum(int(r.get('baseOnBalls') or 0) for r in mlb.values()) / tbf}


def zfeatures(rows, key_of, count_of):
    """({pid: {feat: shrunk z}}, {feat: (mean, sd)}) for one Triple-A season. rows: {pid: record}."""
    stats = {}
    for f in FEATS:
        ok = [r for r in rows.values() if count_of(r) >= POOL_MIN and key_of(r, f) is not None]
        v = np.array([key_of(r, f) for r in ok], float)
        stats[f] = (float(np.average(v, weights=[count_of(r) for r in ok])), float(v.std()))
    out = {}
    for pid, r in rows.items():
        n = count_of(r)
        out[pid] = {f: (0.0 if key_of(r, f) is None else sgn * (key_of(r, f) - stats[f][0]) / stats[f][1] * n / (n + k))
                    for f, (_bk, _pk, sgn, k) in FEATS.items()}
    return out, stats


def base_rows():
    """Every Triple-A pitcher-season 2023-2025 with BASE_MIN pitches: features, and the next MLB season when there is one."""
    bat = json.load(open(os.path.join(D, '_aaa_battery.json')))
    stuff = json.load(open(os.path.join(D, '_milb_fa', '_aaa_stuff_shipped.json')))['AAA']
    rows, raw_means = [], {}
    for y in BASE_SEASONS:
        recs = {int(p): dict(v['battery']) for p, v in bat[str(y)].items()}
        for p, v in stuff[str(y)].items():          # the battery's own stuff_plus column is empty
            if int(p) in recs:
                recs[int(p)]['stuff_plus'] = v.get('v')
        z, st = zfeatures(recs, lambda r, f: r.get(FEATS[f][0]), lambda r: r.get('pitches') or 0)
        raw_means[y] = {f: st[f][0] for f in FEATS}
        aaa, mlb0, mlb1 = lines('aaa_lines_pitching', y), lines('lines_pitching', y), lines('lines_pitching', y + 1)
        lg = mlb_league(mlb1)
        for pid, r in recs.items():
            if (r.get('pitches') or 0) < BASE_MIN:
                continue
            a, m = aaa.get(pid) or {}, mlb1.get(pid) or {}
            g, outs, tbf = int(a.get('gamesPitched') or 0), int(m.get('outs') or 0), int(m.get('battersFaced') or 0)
            rows.append(dict(z[pid], lnn=float(np.log(r['pitches'])), pid=pid, Y=y, n=r['pitches'], bbraw=r.get('bb_pct'),
                             age=(float(a['age']) if a.get('age') is not None else np.nan),
                             start=(int(a.get('gamesStarted') or 0) / g if g else np.nan),
                             mlbY=float(int((mlb0.get(pid) or {}).get('outs') or 0) > 0),
                             reached=float(tbf > 0), outs=outs, tbf=tbf,
                             era=(27.0 * int(m.get('earnedRuns') or 0) / outs - lg['era']) if outs else np.nan,
                             kT=(int(m.get('strikeOuts') or 0) / tbf - lg['k']) if tbf else np.nan,
                             bbT=(int(m.get('baseOnBalls') or 0) / tbf - lg['bb']) if tbf else np.nan))
    return rows, raw_means


def mlb_price():
    """Runs of ERA per unit of K% and of BB% (a unit is 1.00 = 100 points), from every MLB pitcher-season 2023-2026 with
    an out (outs-weighted, each season's league means removed). This is what a strikeout and a walk are worth in MLB,
    measured where the sample is."""
    X, y, w = [], [], []
    for s in (2023, 2024, 2025, 2026):
        mlb = lines('lines_pitching', s)
        lg = mlb_league(mlb)
        for r in mlb.values():
            o, t = int(r.get('outs') or 0), int(r.get('battersFaced') or 0)
            if o and t:
                X.append([int(r.get('strikeOuts') or 0) / t - lg['k'], int(r.get('baseOnBalls') or 0) / t - lg['bb']])
                y.append(27.0 * int(r.get('earnedRuns') or 0) / o - lg['era'])
                w.append(o)
    b = fit(np.array(X), np.array(y), np.array(w, float))
    return float(b[1]), float(b[2]), len(y)


def fit(X, y, w):
    A = np.column_stack([np.ones(len(X)), X]) * np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return beta


def mat(rows, cols, fill=None):
    X = np.array([[r[c] for c in cols] for r in rows], float)
    fill = np.nanmean(X, axis=0) if fill is None else fill
    return np.where(np.isfinite(X), X, fill), fill


def component_fit(rows, price):
    """Coefficients of the three stages on `rows` (pitchers who reached MLB)."""
    w_t = np.array([r['tbf'] for r in rows], float)
    w_o = np.array([r['outs'] for r in rows], float)
    Xk, fk = mat(rows, K_COLS)
    Xb, fb = mat(rows, BB_COLS)
    bk = fit(Xk, np.array([r['kT'] for r in rows]), w_t)
    bb = fit(Xb, np.array([r['bbT'] for r in rows]), w_t)
    khat, bhat = bk[0] + Xk @ bk[1:], bb[0] + Xb @ bb[1:]
    ok = w_o > 0
    Xr, fr = mat(rows, REST_COLS)
    # Stage 3: ERA on the priced K and BB forecast (ONE scale on the pair, so a walk keeps its MLB price against a
    # strikeout) and on the rest columns. At the full price the held-out calibration slope read .77: a forecast point of
    # K% or BB% is worth less than a realized one, because the forecast is itself uncertain. The scale is that discount.
    priced = price[0] * khat + price[1] * bhat
    br = fit(np.column_stack([priced, Xr])[ok], np.array([r['era'] for r in rows], float)[ok], w_o[ok])
    return {'k': bk, 'bb': bb, 'scale': float(br[1]), 'rest': np.concatenate([br[:1], br[2:]]), 'fill': {'k': fk, 'bb': fb, 'rest': fr}}


def component_predict(m, rows, price, parts=False):
    Xk, _ = mat(rows, K_COLS, m['fill']['k'])
    Xb, _ = mat(rows, BB_COLS, m['fill']['bb'])
    Xr, _ = mat(rows, REST_COLS, m['fill']['rest'])
    khat, bhat = m['k'][0] + Xk @ m['k'][1:], m['bb'][0] + Xb @ m['bb'][1:]
    era = m['scale'] * (price[0] * khat + price[1] * bhat) + m['rest'][0] + Xr @ m['rest'][1:]
    return (era, khat, bhat) if parts else era


def direct_predict(tr, te):
    Xtr, f = mat(tr, DIRECT)
    b = fit(Xtr, np.array([r['era'] for r in tr]), np.array([r['outs'] for r in tr], float))
    Xte, _ = mat(te, DIRECT, f)
    return b[0] + Xte @ b[1:]


def logit_fit(X, y, l2=LOGIT_L2, it=80):
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    b = np.zeros(Z.shape[1])
    pen = np.eye(Z.shape[1]) * l2
    pen[0, 0] = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ b))
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + pen
        b = b + np.linalg.solve(H, Z.T @ (y - p) - pen @ b)
    return b, mu, sd


def logit_lp(model, X):
    b, mu, sd = model
    return np.column_stack([np.ones(len(X)), (X - mu) / sd]) @ b


def wr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def score(name, pred, y, w, Y, ref=None, pid=None, rng=None):
    mse0 = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    mse = np.average((y - pred) ** 2, weights=w)
    pm, ym = np.average(pred, weights=w), np.average(y, weights=w)
    slope = float(np.average((pred - pm) * (y - ym), weights=w) / np.average((pred - pm) ** 2, weights=w))
    line = (f'   {name:34s} r {wr(pred, y, w):.3f}  MSE against the league-mean guess {100 * (mse / mse0 - 1):+6.2f}%  slope {slope:4.2f}  '
            f'forecast SD {np.sqrt(np.average((pred - pm) ** 2, weights=w)):.2f}  r by target season ' + ' '.join(f'{wr(pred[Y == s], y[Y == s], w[Y == s]):.2f}' for s in np.unique(Y)))
    out = {'r': wr(pred, y, w), 'dmse_pct': float(100 * (mse / mse0 - 1)), 'slope': slope}
    if ref is not None:
        up, inv = np.unique(pid, return_inverse=True)
        idx = [np.flatnonzero(inv == j) for j in range(len(up))]
        d = []
        for _ in range(500):
            ii = np.concatenate([idx[j] for j in rng.integers(0, len(up), len(up))])
            d.append(np.average((y[ii] - pred[ii]) ** 2, weights=w[ii]) / np.average((y[ii] - ref[ii]) ** 2, weights=w[ii]) - 1)
        out['vs_direct'] = [float(100 * (mse / np.average((y - ref) ** 2, weights=w) - 1)), float(100 * np.std(d))]
        line += f'   MSE against DIRECT {out["vs_direct"][0]:+.2f}% (SE {out["vs_direct"][1]:.2f})'
    print(line)
    return out


def read():
    rows, raw_means = base_rows()
    res = {}
    price = mlb_price()
    print(f'MLB price, {price[2]} MLB pitcher-seasons 2023-2026: one point of K% is {price[0] / 100:+.3f} runs of ERA, one point of BB% is {price[1] / 100:+.3f}')
    res['price'] = price[:2]
    R = [r for r in rows if r['tbf'] > 0]
    print(f'{len(rows)} Triple-A pitcher-seasons with {BASE_MIN}+ pitches; {len(R)} threw an MLB pitch the next season ({100 * len(R) / len(rows):.0f}%)')
    pool = json.load(open(os.path.join(D, '_milb2026', 'pitcher_pool_AAA.json')))['pitchers']
    print('   pitch-weighted Triple-A means, battery 2023 / 2024 / 2025 against the 2026 pool:')
    for f, (_bk, pk, _s, _k) in FEATS.items():
        v = [(r[pk], r['count']) for r in pool.values() if r.get(pk) is not None and (r.get('count') or 0) >= POOL_MIN]
        print(f'      {f:6s} ' + ' / '.join(f'{raw_means[s][f]:.3f}' for s in BASE_SEASONS) + f'   |  {sum(a * b for a, b in v) / sum(b for _a, b in v):.3f}')

    # ---- the ERA: held out by target season
    Y = np.array([r['Y'] for r in R])
    pid = np.array([r['pid'] for r in R])
    y = np.array([r['era'] for r in R], float)
    w = np.array([r['outs'] for r in R], float)
    ok = w > 0
    p_dir, p_cmp = np.zeros(len(R)), np.zeros(len(R))
    khat, bhat = np.zeros(len(R)), np.zeros(len(R))
    for s in BASE_SEASONS:
        tr = [r for r in R if r['Y'] != s and r['outs'] > 0]
        te_i = np.flatnonzero(Y == s)
        te = [R[i] for i in te_i]
        p_dir[te_i] = direct_predict(tr, te)
        m = component_fit([r for r in R if r['Y'] != s], price)
        p_cmp[te_i], khat[te_i], bhat[te_i] = component_predict(m, te, price, parts=True)
    rng = np.random.default_rng(0)
    print('\n   THE ERA, held out by target season (pitchers with an MLB out)')
    res['direct'] = score('DIRECT (K%, Stuff+, ln pitches)', p_dir[ok], y[ok], w[ok], Y[ok])
    res['component'] = score('COMPONENT (K and BB priced)', p_cmp[ok], y[ok], w[ok], Y[ok], p_dir[ok], pid[ok], rng)
    wt = np.array([r['tbf'] for r in R], float)
    kT, bT = np.array([r['kT'] for r in R]), np.array([r['bbT'] for r in R])
    print(f'   the parts, held out: MLB K% forecast r {wr(khat, kT, wt):.3f} (forecast SD {100 * khat.std():.1f} points); '
          f'MLB BB% forecast r {wr(bhat, bT, wt):.3f} (forecast SD {100 * bhat.std():.1f} points)')
    res['parts'] = {'k_r': wr(khat, kT, wt), 'bb_r': wr(bhat, bT, wt)}
    braw = np.array([r['bbraw'] for r in R], float)
    print('   held-out miss (actual - forecast, outs-weighted) by Triple-A walk rate')
    res['walk'] = {}
    for lo, hi in ((0, .07), (.07, .10), (.10, .13), (.13, .16), (.16, .20), (.20, 1)):
        k = (braw >= lo) & (braw < hi) & ok
        e1, e2 = (y - p_dir)[k], (y - p_cmp)[k]
        se = lambda e: float(np.sqrt(np.sum((w[k] * (e - np.average(e, weights=w[k]))) ** 2)) / w[k].sum())
        res['walk'][f'{lo}-{hi}'] = [int(k.sum()), float(np.average(e1, weights=w[k])), float(np.average(e2, weights=w[k]))]
        print(f'      BB {100 * lo:2.0f}-{100 * hi:<3.0f}% n {int(k.sum()):4d}  DIRECT miss {np.average(e1, weights=w[k]):+.2f} (SE {se(e1):.2f})  COMPONENT miss {np.average(e2, weights=w[k]):+.2f} (SE {se(e2):.2f})  '
              f'mean forecast against the league: DIRECT {np.average(p_dir[k], weights=w[k]):+.2f}  COMPONENT {np.average(p_cmp[k], weights=w[k]):+.2f}')
    n = np.array([r['n'] for r in R], float)
    print('   COMPONENT by Triple-A sample: ' + '  '.join(f'{lab} miss {np.average((y - p_cmp)[m & ok], weights=w[m & ok]):+.2f}' for lab, m in
                                                        (('100-299', n < 300), ('300-799', (n >= 300) & (n < 800)), ('800+', n >= 800))))
    big = w >= 120
    q = np.percentile((y - p_cmp)[big], [10, 25, 50, 75, 90])
    print(f'   outcome minus COMPONENT forecast, {int(big.sum())} pitchers with 40+ MLB innings: p10 {q[0]:+.2f}  p25 {q[1]:+.2f}  p50 {q[2]:+.2f}  p75 {q[3]:+.2f}  p90 {q[4]:+.2f}')
    res['band_40ip'] = q.tolist()
    m = component_fit(R, price)
    print('   coefficients on every row: MLB K% ' + ' '.join(f'{c} {v:+.4f}' for c, v in zip(['const'] + K_COLS, m['k']))
          + ' | MLB BB% ' + ' '.join(f'{c} {v:+.4f}' for c, v in zip(['const'] + BB_COLS, m['bb']))
          + f' | scale on the priced pair {m["scale"]:.3f}' + ' | rest ' + ' '.join(f'{c} {v:+.3f}' for c, v in zip(['const'] + REST_COLS, m['rest'])))
    for s in BASE_SEASONS:
        mm = component_fit([r for r in R if r['Y'] != s], price)
        print(f'      without target {s + 1}: K% on k {mm["k"][1]:+.4f} stuff {mm["k"][2]:+.4f} whiff {mm["k"][3]:+.4f} | BB% on bb {mm["bb"][1]:+.4f} | scale {mm["scale"]:.3f} | rest stuff {mm["rest"][1]:+.3f} lnn {mm["rest"][2]:+.3f}')

    # ---- the chance
    Ya = np.array([r['Y'] for r in rows])
    ya = np.array([r['reached'] for r in rows])
    Xa, _fa = mat(rows, P_COLS)
    ll = lambda p: float(-np.mean(ya * np.log(np.clip(p, 1e-6, 1)) + (1 - ya) * np.log(np.clip(1 - p, 1e-6, 1))))

    def held(X, l2=LOGIT_L2):
        p = np.zeros(len(rows))
        for s in BASE_SEASONS:
            tr, te = Ya != s, Ya == s
            p[te] = 1 / (1 + np.exp(-logit_lp(logit_fit(X[tr], ya[tr], l2), X[te])))
        return p
    ph = held(Xa)
    base = np.array([ya[Ya != s].mean() for s in Ya])
    print(f'\n   THE CHANCE to pitch in MLB the next season, held out by season: base rate {ya.mean():.3f}; log loss {ll(ph):.4f} against {ll(base):.4f} for the base rate '
          f'({100 * (ll(ph) / ll(base) - 1):+.1f}%); r of the forecast with the outcome {np.corrcoef(ph, ya)[0, 1]:.3f}')
    res['chance'] = {'logloss': ll(ph), 'logloss_base': ll(base), 'by_fifth': []}
    for i, idx in enumerate(np.array_split(np.argsort(ph), 5)):
        res['chance']['by_fifth'].append([float(ph[idx].mean()), float(ya[idx].mean()), len(idx)])
        print(f'      fifth {i + 1}: forecast {ph[idx].mean():.2f}  reached MLB {ya[idx].mean():.2f}  (n {len(idx)})')
    for lab, cols in (('without the MLB-this-season flag', [c for c in P_COLS if c != 'mlbY']), ('rates only (K%, BB%, Stuff+)', ['k', 'bb', 'stuff']),
                      ('without BB%', [c for c in P_COLS if c != 'bb']), ('without age and start share', [c for c in P_COLS if c not in ('age', 'start')])):
        print(f'      {lab}: log loss {ll(held(mat(rows, cols)[0])):.4f}')
    b, _mu, _sd = logit_fit(Xa, ya)
    print('   logistic coefficients (per SD of the input): ' + '  '.join(f'{c} {v:+.2f}' for c, v in zip(['const'] + P_COLS, b)))
    print('   ridge sweep (held-out log loss): ' + '  '.join(f'{l2:g}: {ll(held(Xa, l2)):.4f}' for l2 in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)))
    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(OUT + '.tmp', OUT)
    print(f'wrote {os.path.relpath(OUT, ROOT)}')


def apply():
    rows, _rm = base_rows()
    price = mlb_price()
    R = [r for r in rows if r['tbf'] > 0]
    m = component_fit(R, price)
    Xa, fa = mat(rows, P_COLS)
    lg_model = logit_fit(Xa, np.array([r['reached'] for r in rows]))
    pool = json.load(open(os.path.join(D, '_milb2026', 'pitcher_pool_AAA.json')))
    z, st = zfeatures(dict(pool['pitchers']), lambda r, f: r.get(FEATS[f][1]), lambda r: r.get('count') or 0)
    aaa, mlb = lines('aaa_lines_pitching', 2026), lines('lines_pitching', 2026)
    lg = mlb_league(mlb)
    new = []
    for pid, r in pool['pitchers'].items():
        if (r.get('count') or 0) < BASE_MIN:
            continue
        a = aaa.get(int(pid)) or {}
        g = int(a.get('gamesPitched') or 0)
        new.append(dict(z[pid], lnn=float(np.log(r['count'])), pid=pid, n=r['count'],
                        age=(float(a['age']) if a.get('age') is not None else np.nan),
                        start=(int(a.get('gamesStarted') or 0) / g if g else np.nan),
                        mlbY=float(int((mlb.get(int(pid)) or {}).get('outs') or 0) > 0)))
    era, khat, bhat = component_predict(m, new, price, parts=True)
    Xn, _ = mat(new, P_COLS, fa)
    lp = logit_lp(lg_model, Xn)
    # what one shrunk SD of Stuff+ is worth in each number, so the builder can move a re-tagged pitcher
    b, _mu, sd = lg_model
    j = P_COLS.index('stuff')
    d_era = m['scale'] * price[0] * m['k'][1 + K_COLS.index('stuff')] + m['rest'][1 + REST_COLS.index('stuff')]
    out = {'built': date.today().isoformat(), 'lgERA': lg['era'], 'lgK': lg['k'], 'lgBB': lg['bb'], 'price': list(price[:2]), 'rows': len(R),
           'stuff': {'mean': st['stuff'][0], 'sd': st['stuff'][1], 'k': FEATS['stuff'][3], 'dEraPerZ': float(d_era), 'dLogitPerZ': float(b[1 + j] / sd[j])},
           'pitchers': {r['pid']: {'era': float(lg['era'] + e), 'k': float(lg['k'] + kk), 'bb': float(lg['bb'] + bbv), 'logit': float(l), 'n': r['n']}
                        for r, e, kk, bbv, l in zip(new, era, khat, bhat, lp)}}
    v = np.array([x['era'] for x in out['pitchers'].values()])
    p = 1 / (1 + np.exp(-lp))
    print(f'2027 numbers for {len(v)} Triple-A pitchers with {BASE_MIN}+ pitches. MLB ERA if he pitches: league {lg["era"]:.2f}, mean {v.mean():.2f}, SD {v.std():.2f}, '
          f'5th-95th {np.percentile(v, 5):.2f} to {np.percentile(v, 95):.2f}. Chance: mean {p.mean():.2f}, 5th-95th {np.percentile(p, 5):.2f} to {np.percentile(p, 95):.2f}')
    print(f'   one Stuff+ point moves the ERA by {d_era / st["stuff"][1]:+.3f} and the logit by {b[1 + j] / sd[j] / st["stuff"][1]:+.3f} (before the sample shrink)')
    with open(APPLIED + '.tmp', 'w') as f:
        json.dump(out, f)
    os.replace(APPLIED + '.tmp', APPLIED)
    print(f'wrote {os.path.relpath(APPLIED, ROOT)}')


if __name__ == '__main__':
    {'read': read, 'apply': apply}[sys.argv[1]]()

#!/usr/bin/env python3
"""aaa_to_mlb_era.py: a calibrated MLB ERA expectation from a Triple-A season (2026-11-30, per Wally).

Wally's third angle for a Triple-A pitcher: how will he pitch in MLB next season? (The first two: how he pitched in
Triple-A, hdERA+; how he will pitch in Triple-A, Pitcher+ on the Triple-A weights.) The raw hpERA from minor-league
pitches left the cards on 2026-11-17 because it was a weak, optimistic MLB forecast. This fits the forecast directly.

Rows: a pitcher's Triple-A season Y (2023, 2024, 2025: data/_aaa_battery.json, Hawk-Eye seasons) and his MLB line in
Y + 1 (data/_proj/lines_pitching_*.json). Target: MLB ERA less the MLB league ERA of that season, weighted by his MLB
outs; EVERY pitcher with an MLB out counts (no gate on the target). It is the ERA of the pitchers who reached MLB:
"if he pitches in MLB". A club promotes its better arms, so the expectation for an arm nobody would promote is
optimistic; nothing here can measure that.
Inputs: Triple-A rates, each shrunk toward the Triple-A mean by pitches (n / (n + k), the stabilization constants of
pitcherplus_full_audit.py) and expressed as a z against that season's Triple-A pitchers with 300+ pitches. Only rates
whose definition is the same in the 2023-2025 battery and in the 2026 pool are candidates (the script prints both
means). Loc+ changed design on 2026-11-18 and is not a candidate.
Fit: weighted least squares, held out by TARGET season (3 folds). A model is scored by its outs-weighted error against
the league-mean guess and by its calibration slope (1 = a predicted run is a real run).

  read    the candidate table and the chosen model
  apply   the 2026 Triple-A pool -> data/_milb2026/aaa_mlb_era_2027.json   (read by build_aaa_free_agents.py)

  .venv/bin/python scripts/research/projection/aaa_to_mlb_era.py read
  .venv/bin/python scripts/research/projection/aaa_to_mlb_era.py apply
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data')
OUT = os.path.join(D, '_proj', '_aaa_to_mlb_era.json')
APPLIED = os.path.join(D, '_milb2026', 'aaa_mlb_era_2027.json')
BASE_SEASONS = (2023, 2024, 2025)
POOL_MIN = 300                      # pitches: the Triple-A pool that sets each season's mean and SD
BASE_MIN = 100                      # pitches: the smallest Triple-A season that enters the fit
# feature -> (battery key, 2026 pool key, sign so that higher = better, shrink k in pitches)
FEATS = {
    'k':     ('k_pct', 'kPct', 1, 398.0),
    'bb':    ('bb_pct', 'bbPct', -1, 900.0),
    'whiff': ('whiff_pct', 'swStrPct', 1, 277.0),
    'gb':    ('gb_pct', 'gbPct', 1, 333.0),
    'velo':  ('ff_velo', 'fbVelo', 1, 20.0),
    'xwcon': ('xwobacon', 'xwOBAcon', -1, 3899.0),
    'xw':    ('xwoba', 'xwOBA', -1, 1500.0),
    'stuff': ('stuff_plus', 'stuffScoreMLB', 1, 42.0),
}
MODELS = {
    'K%': ['k'], 'K% + BB%': ['k', 'bb'], 'K% + whiff': ['k', 'whiff'], 'K% + Stuff+': ['k', 'stuff'], 'K% + velo': ['k', 'velo'],
    'K% + BB% + Stuff+': ['k', 'bb', 'stuff'], 'K% + BB% + velo': ['k', 'bb', 'velo'], 'K% + BB% + GB%': ['k', 'bb', 'gb'],
    'K% + BB% + Stuff+ + GB%': ['k', 'bb', 'stuff', 'gb'], 'K% + BB% + Stuff+ + velo': ['k', 'bb', 'stuff', 'velo'],
    'xwOBA': ['xw'], 'xwOBA + Stuff+': ['xw', 'stuff'], 'K% + BB% + xwOBAcon + Stuff+': ['k', 'bb', 'xwcon', 'stuff'],
    'all eight': list(FEATS),
}
EXTRA = {'age': 'age', 'start': 'start share'}      # added to the chosen rate set as a second step
# Chosen 2026-11-30 from the candidate table of read(): K% + Stuff+. It is the smallest set that no larger set beats by
# one SE (all eight: -0.55% MSE, SE .50), its calibration slope is .98, and its two coefficients hold in all three folds
# (K% -.25 to -.27, Stuff+ -.21 to -.24 runs per shrunk SD). BB% does not belong: its coefficient reads -.29, +.05 and
# -.03 across the folds, and K% + BB% is worse than K% alone. "Best of 14 sets on three target seasons" is the honest
# label; the gain over the league-mean guess is 2.3% of MSE (r .15), so the forecast is weak and its spread is small.
# Third term, added the same day: the log of his Triple-A pitches. With K% + Stuff+ alone the held-out forecast was .19
# runs too harsh on pitchers with under 300 Triple-A pitches and .23 too kind to pitchers with 800+: a pitcher who spends
# the whole season in Triple-A is, on average, further from an MLB job than one who passes through. ln(pitches) removes
# that (misses +.00 / -.03 / +.03), gains .96% of MSE (SE .50) with r .18 in all three target seasons, and its
# coefficient is .197, .205 and .202 in the three folds. Age and start share add nothing on top.
CHOSEN = ['k', 'stuff', 'lnn']


def lines(kind, y):
    with open(os.path.join(D, '_proj', f'{kind}_{y}.json')) as f:
        return {int(r['id']): r for r in json.load(f)}


def zfeatures(rows, key_of, count_of):
    """{pid: {feat: shrunk z}} for one Triple-A season. rows: {pid: record}."""
    stats = {}
    for f, (_bk, _pk, _sgn, _k) in FEATS.items():
        v = np.array([key_of(r, f) for r in rows.values() if count_of(r) >= POOL_MIN and key_of(r, f) is not None], float)
        w = np.array([count_of(r) for r in rows.values() if count_of(r) >= POOL_MIN and key_of(r, f) is not None], float)
        stats[f] = (float(np.average(v, weights=w)), float(v.std()))
    out = {}
    for pid, r in rows.items():
        n = count_of(r)
        z = {}
        for f, (_bk, _pk, sgn, k) in FEATS.items():
            v = key_of(r, f)
            z[f] = 0.0 if v is None else sgn * (v - stats[f][0]) / stats[f][1] * n / (n + k)
        out[pid] = z
    return out, stats


def training():
    bat = json.load(open(os.path.join(D, '_aaa_battery.json')))
    stuff = json.load(open(os.path.join(D, '_milb_fa', '_aaa_stuff_shipped.json')))['AAA']
    rows = []
    raw_means = {}
    for y in BASE_SEASONS:
        recs = {int(p): dict(v['battery']) for p, v in bat[str(y)].items()}
        # Stuff+ of the Triple-A season: the shipped bundle's grade (scripts/research/milb_fa, data/_milb_fa/_aaa_stuff_shipped.json);
        # the battery's own stuff_plus column is empty. It enters as a z inside its season, so its scale does not matter.
        for p, v in stuff[str(y)].items():
            if int(p) in recs:
                recs[int(p)]['stuff_plus'] = v.get('v')
        z, st = zfeatures(recs, lambda r, f: r.get(FEATS[f][0]), lambda r: r.get('pitches') or 0)
        raw_means[y] = {f: st[f][0] for f in FEATS}
        aaa = lines('aaa_lines_pitching', y)
        mlb = lines('lines_pitching', y + 1)
        lg = 27.0 * sum(int(r.get('earnedRuns') or 0) for r in mlb.values()) / sum(int(r.get('outs') or 0) for r in mlb.values())
        for pid, r in recs.items():
            m = mlb.get(pid)
            outs = int((m or {}).get('outs') or 0)
            if (r.get('pitches') or 0) < BASE_MIN or outs < 1:
                continue
            a = aaa.get(pid) or {}
            g = int(a.get('gamesPitched') or 0)
            rows.append(dict(z[pid], lnn=float(np.log(r['pitches'])), pid=pid, Y=y, n=r['pitches'], outs=outs, y=27.0 * int(m.get('earnedRuns') or 0) / outs - lg,
                             age=(float(a['age']) if a.get('age') is not None else np.nan), start=(int(a.get('gamesStarted') or 0) / g if g else np.nan)))
    return rows, raw_means


def fit(X, y, w):
    A = np.column_stack([np.ones(len(X)), X]) * np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return beta


def oof(rows, cols):
    Y = np.array([r['Y'] for r in rows])
    y = np.array([r['y'] for r in rows], float)
    w = np.array([r['outs'] for r in rows], float)
    X = np.array([[r[c] for c in cols] for r in rows], float)
    X = np.where(np.isfinite(X), X, np.nanmean(X, axis=0))
    pred = np.zeros(len(rows))
    for s in np.unique(Y):
        tr, te = Y != s, Y == s
        b = fit(X[tr], y[tr], w[tr])
        pred[te] = b[0] + X[te] @ b[1:]
    return pred, y, w, Y


def wr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def report(rows, name, cols, ref=None, rng=None):
    pred, y, w, Y = oof(rows, cols)
    mse0 = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    mse = np.average((y - pred) ** 2, weights=w)
    slope = float(np.average((pred - np.average(pred, weights=w)) * (y - np.average(y, weights=w)), weights=w) / np.average((pred - np.average(pred, weights=w)) ** 2, weights=w))
    by = [wr(pred[Y == s], y[Y == s], w[Y == s]) for s in np.unique(Y)]
    line = (f'   {name:32s} r {wr(pred, y, w):.3f}  MSE against the league-mean guess {100 * (mse / mse0 - 1):+6.2f}%  slope {slope:4.2f}  '
            f'SD of the forecast {np.sqrt(np.average((pred - np.average(pred, weights=w)) ** 2, weights=w)):.2f}  r by target season ' + ' '.join(f'{v:.2f}' for v in by))
    out = {'r': wr(pred, y, w), 'dmse_pct': float(100 * (mse / mse0 - 1)), 'slope': slope, 'by': by}
    if ref is not None:
        pid = np.array([r['pid'] for r in rows])
        up, inv = np.unique(pid, return_inverse=True)
        idx = [np.flatnonzero(inv == j) for j in range(len(up))]
        d = []
        for _ in range(500):
            ii = np.concatenate([idx[j] for j in rng.integers(0, len(up), len(up))])
            d.append(np.average((y[ii] - pred[ii]) ** 2, weights=w[ii]) / np.average((y[ii] - ref[ii]) ** 2, weights=w[ii]) - 1)
        out['vs_chosen'] = [float(100 * (mse / np.average((y - ref) ** 2, weights=w) - 1)), float(100 * np.std(d))]
        line += f'   MSE against the chosen set {out["vs_chosen"][0]:+.2f}% (SE {out["vs_chosen"][1]:.2f})'
    print(line)
    return out, pred


def read():
    rows, raw_means = training()
    res = {'rows': len(rows)}
    y = np.array([r['y'] for r in rows], float)
    w = np.array([r['outs'] for r in rows], float)
    print(f'{len(rows)} pitcher pairs (Triple-A {BASE_SEASONS[0]}-{BASE_SEASONS[-1]}, {BASE_MIN}+ pitches -> MLB the next season, every pitcher with an out); '
          f'by base season ' + ', '.join(f'{s} {sum(r["Y"] == s for r in rows)}' for s in BASE_SEASONS))
    print(f'   MLB ERA of these pitchers against the league: {np.average(y, weights=w):+.2f} (outs-weighted); SD across pitchers {np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w)):.2f}; '
          f'median MLB outs {int(np.median(w))}')
    # the 2026 pool against the battery: are the rates the same quantity?
    pool = json.load(open(os.path.join(D, '_milb2026', 'pitcher_pool_AAA.json')))['pitchers']
    print('   pitch-weighted Triple-A means, battery 2023 / 2024 / 2025 against the 2026 pool:')
    for f, (bk, pk, _s, _k) in FEATS.items():
        v = [(r[pk], r['count']) for r in pool.values() if r.get(pk) is not None and (r.get('count') or 0) >= POOL_MIN]
        print(f'      {f:6s} ' + ' / '.join(f'{raw_means[s][f]:.3f}' for s in BASE_SEASONS) + f'   |  {sum(a * b for a, b in v) / sum(b for _a, b in v):.3f}')
    rng = np.random.default_rng(0)
    print('\n   CANDIDATE SETS (held out by target season)')
    _c, ref = report(rows, '(chosen) ' + ' + '.join(CHOSEN), CHOSEN)
    res['models'] = {}
    for name, cols in MODELS.items():
        res['models'][name], _p = report(rows, name, cols, ref, rng)
    print('\n   SECOND STEP, on the chosen set')
    for k, lab in EXTRA.items():
        res['models']['chosen + ' + lab], _p = report(rows, 'chosen + ' + lab, CHOSEN + [k], ref, rng)
    res['models']['chosen + age + start share'], _p = report(rows, 'chosen + age + start share', CHOSEN + ['age', 'start'], ref, rng)
    # the chosen model on every row, and by Triple-A sample
    pred, y, w, Y = oof(rows, CHOSEN)
    n = np.array([r['n'] for r in rows], float)
    print('\n   THE CHOSEN SET BY TRIPLE-A SAMPLE (held-out forecasts)')
    for lab, m in (('100-299 pitches', n < 300), ('300-799', (n >= 300) & (n < 800)), ('800+', n >= 800)):
        e = y[m] - pred[m]
        print(f'      {lab:16s} n {int(m.sum()):4d}  r {wr(pred[m], y[m], w[m]):.3f}  mean miss {np.average(e, weights=w[m]):+.2f}  forecast SD {pred[m].std():.2f}')
    # the spread of outcomes around a forecast, for pitchers with a real MLB sample (120+ outs = 40 IP): descriptive
    big = w >= 120
    e = y[big] - pred[big]
    q = np.percentile(e, [10, 25, 50, 75, 90])
    print(f'   outcome minus forecast for the {int(big.sum())} pitchers with 40+ MLB innings: p10 {q[0]:+.2f}  p25 {q[1]:+.2f}  p50 {q[2]:+.2f}  p75 {q[3]:+.2f}  p90 {q[4]:+.2f}')
    res['band_40ip'] = q.tolist()
    X = np.array([[r[c] for c in CHOSEN] for r in rows], float)
    b = fit(X, y, w)
    res['coef'] = dict(zip(['const'] + CHOSEN, [float(v) for v in b]))
    print('   coefficients on every row (runs of ERA against the league per shrunk SD): ' + '  '.join(f'{k} {v:+.3f}' for k, v in res['coef'].items()))
    for s in BASE_SEASONS:
        m = Y != s
        bb = fit(X[m], y[m], w[m])
        print(f'      without target season {s + 1}: ' + '  '.join(f'{k} {v:+.3f}' for k, v in zip(['const'] + CHOSEN, bb)))
    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + '.tmp', OUT)
    print(f'wrote {os.path.relpath(OUT, ROOT)}')
    return res


def apply():
    rows, _rm = training()
    y = np.array([r['y'] for r in rows], float)
    w = np.array([r['outs'] for r in rows], float)
    X = np.array([[r[c] for c in CHOSEN] for r in rows], float)
    b = fit(X, y, w)
    pool = json.load(open(os.path.join(D, '_milb2026', 'pitcher_pool_AAA.json')))
    z, _st = zfeatures({p: r for p, r in pool['pitchers'].items()}, lambda r, f: r.get(FEATS[f][1]), lambda r: r.get('count') or 0)
    mlb = lines('lines_pitching', 2026)
    lg = 27.0 * sum(int(r.get('earnedRuns') or 0) for r in mlb.values()) / sum(int(r.get('outs') or 0) for r in mlb.values())
    pred, yy, ww, _Y = oof(rows, CHOSEN)
    big = ww >= 120
    q = np.percentile((yy - pred)[big], [10, 90])
    out = {'built': __import__('datetime').date.today().isoformat(), 'model': CHOSEN, 'coef': dict(zip(['const'] + CHOSEN, [float(v) for v in b])),
           'lgERA': lg, 'band_10_90': [float(q[0]), float(q[1])], 'rows': len(rows), 'pitchers': {}}
    for pid, r in pool['pitchers'].items():
        if (r.get('count') or 0) < BASE_MIN:
            continue
        zz = dict(z[pid], lnn=float(np.log(r['count'])))
        out['pitchers'][pid] = float(lg + b[0] + sum(b[1 + j] * zz[c] for j, c in enumerate(CHOSEN)))
    v = np.array(list(out['pitchers'].values()))
    print(f'2027 MLB ERA expectation for {len(v)} Triple-A pitchers with {BASE_MIN}+ pitches: league {lg:.2f}, mean {v.mean():.2f}, SD {v.std():.2f}, '
          f'min {v.min():.2f}, max {v.max():.2f}; 10th-90th miss around a forecast {q[0]:+.2f} to {q[1]:+.2f}')
    with open(APPLIED + '.tmp', 'w') as f:
        json.dump(out, f)
    os.replace(APPLIED + '.tmp', APPLIED)
    print(f'wrote {os.path.relpath(APPLIED, ROOT)}')


if __name__ == '__main__':
    {'read': read, 'apply': apply}[sys.argv[1]]()

#!/usr/bin/env python3
"""pitcherplus_full_audit.py: every part of season Pitcher+ on pools that do not gate the target (2026-11-30, per Wally).

Why: the shipped weights (pipeline/pitcherplus.py) were fit 2026-07-24 on panels that gate BOTH periods (800 pitches each
season of a year pair, 300 each half). A gate on the target period selects on the outcome (CLAUDE.md, 2026-10-07), and it
also means the formula was never fit or scored where it is read most loosely: a 300-pitch reliever or a Triple-A stint.
Wally's case: Andrew Moore, 315 Triple-A pitches, 25% walks, Pitcher+ 111.

Inputs (2021-2025, built by pitcherplus_search.py --build; every pitcher, no gate in the table):
  data/_pplus_tables.pkl               pitcher x season x (full, A, B) rates and xRV/100
  data/_pplus_stuff_v18.csv            Stuff+ series, leave-one-season-out, v18 design (v20 changed the inputs to
                                       neutral-air values, a gate tie; the v20 series is not built)
  data/_pplus_locplus_far_1119.csv     Loc+ series on the shipped Loc+ (location value, shape classes, far-miss rule)
2026 is not in the tables. For the 2025 -> 2026 YEAR PAIR only the target is needed, and it comes from the shipped
leaderboard (data/pitcher_leaderboard_rs.json: xRv100 and count on a pitcher's combined row, or his only row). Checked
2026-11-30 against the table's definition: SD .654 among 800+ pitch pitchers (.628 to .677 in 2023-2025), pitch-weighted
mean .084 (.059 to .089), year-to-year r .509 (.507 and .541 for the two pairs before). The July weights never saw 2026,
so that pair is the unseen replicate; test 12 reports it alone. There is no 2026 split-half panel.

Panels (target = future xRV/100, pitcher-positive):
  Y  year pair    full season N -> full season N+1                4 pairs
  S  split half   odd games -> even games and back                5 seasons
Pools:
  gated   the July rule (800 / 800 and 300 / 300). Used ONCE, to reproduce the stored frozen score.
  honest  base period >= BASE_MIN pitches; EVERY target row counts, weighted by its pitches. A pitcher with no pitch in
          the target period has no target and cannot be scored; that loss is in every forecast test.
Scores are pitch-weighted correlations and pitch-weighted MSE, held out by season; a paired difference gets a standard
error from a bootstrap that resamples PITCHERS (500 draws).

  PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/pitcherplus_full_audit.py
Output: the printed tables and data/_pplus_full_audit.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'research', 'misc'))

import pitcherplus_search as ps  # noqa: E402
import pitcherplus_v14_audit as AU  # noqa: E402
from pipeline import pitcherplus as PP  # noqa: E402

DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(DATA, '_pplus_full_audit.json')
STUFF_CSV = os.path.join(DATA, '_pplus_stuff_v18.csv')
LOC_CSV = os.path.join(DATA, '_pplus_locplus_far_1119.csv')
BASE_MIN = 100                      # smallest base period scored on the honest pools (a convention; buckets are reported)
Q_FULL, Q_HALF = 300, 150           # the pool that sets each season's mean and SD (production: QUAL_N 300 on season rows)
SIX = [f for f, _w, _k in AU.SHIPPED]
W6 = {f: w for f, w, _k in AU.SHIPPED}
K6 = {f: k for f, _w, k in AU.SHIPPED}
# candidates beyond the six: the July survivors plus the walk and strike-throwing family
EXTRA = ['bbPct', 'kbbPct', 'strikePct', 'izPct', 'fpsPct', 'zoneBehindPct', 'heartPct', 'cswPct', 'whiffPct', 'chasePct', 'putawayPct',
         'xwobacon', 'barrelPct', 'hardHitPct', 'fipCore', 'fbVelo', 'xrvoe', 'weakSideXrv100', 'bestPitchXrv100', 'usageEntropy']
LOW_GOOD = {'bbPct', 'xwobacon', 'barrelPct', 'hardHitPct', 'fipCore', 'heartPct'}     # flipped so that higher = better
RNG = np.random.default_rng(0)
NBOOT = 500


def load():
    ps.LOC_CSV = LOC_CSV
    t = AU.load_tables(STUFF_CSV)
    for f in LOW_GOOD:
        t[f] = -t[f]
    t['starter'] = (t['pitchesPerG'] >= 50).astype(float)       # a convention: 50 pitches a game
    # 2026 targets (full season only): one row per pitcher from the shipped leaderboard
    d = json.load(open(os.path.join(DATA, 'pitcher_leaderboard_rs.json')))
    by = {}
    for r in (d['data'] if isinstance(d, dict) else d):
        if r.get('team') in ('ROC', 'AAA') or r.get('mlbId') is None:
            continue
        by.setdefault(int(r['mlbId']), []).append(r)
    add = []
    for mid, v in by.items():
        c = [r for r in v if str(r.get('team', '')).endswith('TM')]
        r = c[0] if c else max(v, key=lambda x: x.get('count') or 0)
        if r.get('xRv100') is not None and (r.get('count') or 0) > 0:
            add.append({'pid': mid, 'season': 2026, 'half': 'full', 'n': r['count'], 'xrv100': r['xRv100']})
    print(f'2026 targets from the leaderboard: {len(add)} pitchers')
    return pd.concat([t, pd.DataFrame(add)], ignore_index=True)


def stab_k(t, feats):
    """Pitches at which a rate is half signal: n (1 - r) / r from the odd / even halves (both >= 300 pitches)."""
    A = t[(t.half == 'A') & (t.n >= 300)]
    B = t[(t.half == 'B') & (t.n >= 300)]
    ab = A.merge(B, on=['pid', 'season'], suffixes=('_a', '_b'))
    out = {}
    for f in feats:
        ok = ab[f + '_a'].notna() & ab[f + '_b'].notna()
        r = float(np.corrcoef(ab.loc[ok, f + '_a'], ab.loc[ok, f + '_b'])[0, 1])
        hn = float(np.minimum(ab.loc[ok, 'n_a'], ab.loc[ok, 'n_b']).mean())
        out[f] = hn * (1 - r) / r if r > 0 else 5000.0
    return out


def zs(rows, feats, qmin):
    """Unshrunk z of each feature against the season pool (pitch-weighted mean, plain SD), NaN -> 0 with a flag column."""
    rows = rows.copy()
    for f in feats:
        rows[f + '_z'] = np.nan
    for _s, g in rows.groupby('season'):
        q = g[g.n >= qmin]
        for f in feats:
            v = q[f].dropna()
            if len(v) < 30 or not v.std():
                continue
            mu = float(np.average(v, weights=q.loc[v.index, 'n']))
            rows.loc[g.index, f + '_z'] = (g[f] - mu) / float(v.std())
    return rows


def panels(t, feats, gated=False):
    """One row per (base period, target period). Columns: <f>_z (base), n (base pitches), y, wy (target pitches), season,
    pid, panel, plus the base starter flag and base bbPct z."""
    keep = ['pid', 'season', 'n', 'xrv100', 'starter'] + [f + '_z' for f in feats]
    full = zs(t[t.half == 'full'], feats, Q_FULL if not gated else AU.Q_FULL)
    half = zs(t[t.half.isin(['A', 'B'])], feats, Q_HALF if not gated else AU.Q_HALF)
    bmin_y, bmin_s = (AU.MIN_FULL, AU.MIN_HALF) if gated else (BASE_MIN, BASE_MIN)
    tmin_y, tmin_s = (AU.MIN_FULL, AU.MIN_HALF) if gated else (1, 1)
    nxt = full[['pid', 'season', 'n', 'xrv100']].rename(columns={'n': 'wy', 'xrv100': 'y'})
    nxt = nxt.assign(season=nxt.season - 1)
    Y = full.loc[full.n >= bmin_y, keep].merge(nxt[nxt.wy >= tmin_y], on=['pid', 'season']).assign(panel='Y')
    out = [Y]
    for a, b in (('A', 'B'), ('B', 'A')):
        base = half.loc[(half.half == a) & (half.n >= bmin_s), keep]
        tgt = half.loc[(half.half == b) & (half.n >= tmin_s), ['pid', 'season', 'n', 'xrv100']].rename(columns={'n': 'wy', 'xrv100': 'y'})
        out.append(base.merge(tgt, on=['pid', 'season']).assign(panel='S'))
    p = pd.concat(out, ignore_index=True)
    p = p[p.y.notna()].reset_index(drop=True)
    # the target's own season mean out, so a league-level change between seasons is not scored
    for (_pn, _s), g in p.groupby(['panel', 'season']):
        p.loc[g.index, 'y'] = g.y - np.average(g.y, weights=g.wy)
    return p


def sz(p, f, k):
    z = p[f + '_z'].to_numpy(float)
    return np.where(np.isfinite(z), z, 0.0) * (p.n.to_numpy(float) / (p.n.to_numpy(float) + k))


def composite(p, weights, kmap):
    return sum(w * sz(p, f, kmap[f]) for f, w in weights.items())


def wr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    c = np.average((x - mx) * (y - my), weights=w)
    return float(c / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def oof(p, X, weighted=True):
    """Held-out-season prediction of y from the columns of X (weighted least squares, weight = target pitches),
    fit apart on each panel."""
    pred = np.full(len(p), np.nan)
    y, w = p.y.to_numpy(float), (p.wy.to_numpy(float) if weighted else np.ones(len(p)))
    for pn in ('Y', 'S'):
        pm = (p.panel == pn).to_numpy()
        for s in np.unique(p.season[pm]):
            te = pm & (p.season == s).to_numpy()
            tr = pm & ~te
            A = np.column_stack([np.ones(tr.sum()), X[tr]]) * np.sqrt(w[tr])[:, None]
            beta, *_ = np.linalg.lstsq(A, y[tr] * np.sqrt(w[tr]), rcond=None)
            pred[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ beta
    return pred


def score(p, pred, mask=None):
    """(pitch-weighted r on Y, on S, their mean) for a prediction; each panel scored inside its seasons' pooled rows."""
    out = []
    for pn in ('Y', 'S'):
        m = (p.panel == pn).to_numpy() if mask is None else ((p.panel == pn).to_numpy() & mask)
        out.append(wr(pred[m], p.y.to_numpy(float)[m], p.wy.to_numpy(float)[m]) if m.sum() > 30 else np.nan)
    return out[0], out[1], float(np.nanmean(out))


def paired(p, pa, pb, mask=None):
    """Mean of (r_Y, r_S) of prediction b minus prediction a, with a pitcher-bootstrap SE and the share of held-out
    season x panel groups that b wins."""
    base = score(p, pb, mask)[2] - score(p, pa, mask)[2]
    wins = tot = 0
    for (pn, _s), g in p.groupby(['panel', 'season']):
        i = g.index.to_numpy() if mask is None else g.index.to_numpy()[mask[g.index.to_numpy()]]
        if len(i) < 30:
            continue
        y, w = p.y.to_numpy(float)[i], p.wy.to_numpy(float)[i]
        tot += 1
        wins += wr(pb[i], y, w) > wr(pa[i], y, w)
    pids = p.pid.to_numpy()
    upid, inv = np.unique(pids, return_inverse=True)
    rows_of = [np.flatnonzero(inv == j) for j in range(len(upid))]
    d = []
    for _ in range(NBOOT):
        idx = np.concatenate([rows_of[j] for j in RNG.integers(0, len(upid), len(upid))])
        if mask is not None:
            idx = idx[mask[idx]]
        q = p.iloc[idx]
        d.append(score(q, pb[idx])[2] - score(q, pa[idx])[2])
    return base, float(np.std(d)), f'{wins}/{tot}'


def main():
    res = {}
    t = load()
    feats = SIX + [f for f in EXTRA if f in t.columns]
    kall = stab_k(t, feats)
    print('stabilization (pitches, r = .5 on the odd / even halves): ' + ', '.join(f'{f} {kall[f]:.0f}' for f in feats))
    res['stab'] = kall

    # ---- 1. reproduce the stored frozen score on the July (gated) pools
    g = panels(t, SIX, gated=True)
    g = g[~((g.panel == 'Y') & (g.season == 2025))].reset_index(drop=True)      # the stored run has no 2026 pair
    cg = composite(g, W6, K6)
    ry = float(np.corrcoef(cg[g.panel == 'Y'], g.y[g.panel == 'Y'])[0, 1])
    rs = float(np.corrcoef(cg[g.panel == 'S'], g.y[g.panel == 'S'])[0, 1])
    print(f'\n1. REPRODUCE (gated pools, unweighted, frozen formula): r_S {rs:.4f}  r_Y {ry:.4f}   stored .5210 / .6103 '
          f'(the stored run does not remove the season mean of the target)')
    res['reproduce'] = {'r_S': rs, 'r_Y': ry, 'n_S': int((g.panel == 'S').sum()), 'n_Y': int((g.panel == 'Y').sum())}

    # ---- honest pools from here on
    p = panels(t, feats)
    n = p.n.to_numpy(float)
    kmap = dict(kall, **K6)                     # the shipped k for the six, the measured crossing for a candidate
    frozen = composite(p, W6, K6)
    print(f'\nhonest pools: Y {int((p.panel == "Y").sum())} rows, S {int((p.panel == "S").sum())} rows; base >= {BASE_MIN} pitches, every target row, '
          f'pitch-weighted')

    # ---- 2. the frozen formula and plain benchmarks, by base sample
    buckets = [('all', n >= BASE_MIN), ('100-299', (n >= 100) & (n < 300)), ('300-799', (n >= 300) & (n < 800)),
               ('800-1499', (n >= 800) & (n < 1500)), ('1500+', n >= 1500)]
    bench = {'Pitcher+ (frozen)': frozen,
             'Stuff+ alone': sz(p, 'stuffRaw', K6['stuffRaw']),
             'xRV/100 alone': sz(p, 'xrv100', K6['xrv100']),
             'K-BB% alone': sz(p, 'kbbPct', kall['kbbPct']),
             'K% alone': sz(p, 'kPct', K6['kPct'])}
    print('\n2. FROZEN FORMULA AND BENCHMARKS, mean of r_Y and r_S, by base pitches')
    print(f'   {"":20s}' + ''.join(f'{b:>10s}' for b, _m in buckets))
    res['buckets'] = {}
    for name, pr in bench.items():
        vals = [score(p, pr, m)[2] for _b, m in buckets]
        res['buckets'][name] = dict(zip([b for b, _m in buckets], vals))
        print(f'   {name:20s}' + ''.join(f'{v:10.3f}' for v in vals))
    print(f'   {"rows (Y / S)":20s}' + ''.join(f'{int((m & (p.panel == "Y")).sum()):>5d}/{int((m & (p.panel == "S")).sum()):<4d}' for _b, m in buckets))

    # ---- 3. calibration: does a Pitcher+ point mean the same runs at every sample size?
    # Pitcher+ = 100 + 10 * (composite - pool mean) / pool SD, pool = base rows with 300+ pitches of the same panel and season.
    pplus = np.full(len(p), np.nan)
    for (_pn, _s), gg in p.groupby(['panel', 'season']):
        q = gg[gg.n >= 300].index
        pplus[gg.index] = 100 + 10 * (frozen[gg.index] - frozen[q].mean()) / frozen[q].std()
    claim = PP.PRED_SLOPE * (pplus - 100)                # the runs / 100 the tooltip states
    print('\n3. CALIBRATION of the stated runs (PRED_SLOPE x (Pitcher+ - 100)) against future xRV/100. Slope 1 = as stated.')
    res['calibration'] = {}
    for b, m in buckets:
        for pn in ('Y', 'S'):
            mm = m & (p.panel == pn).to_numpy()
            x, y, w = claim[mm], p.y.to_numpy(float)[mm], p.wy.to_numpy(float)[mm]
            slope = np.average((x - np.average(x, weights=w)) * (y - np.average(y, weights=w)), weights=w) / np.average((x - np.average(x, weights=w)) ** 2, weights=w)
            res['calibration'][f'{b} {pn}'] = float(slope)
        print(f'   base {b:9s} slope Y {res["calibration"][b + " Y"]:.2f}   S {res["calibration"][b + " S"]:.2f}   SD of Pitcher+ {np.nanstd(pplus[m]):.1f}')

    # ---- 4. the walk question: is the frozen formula too kind to high-walk pitchers?
    bbz = p['bbPct_z'].to_numpy(float)                   # flipped: low = many walks
    print('\n4. HIGH-WALK PITCHERS: future xRV/100 minus the stated runs, pitch-weighted, by walk-rate group of the base period')
    res['walk_resid'] = {}
    for b, m in (('all', n >= BASE_MIN), ('under 800', n < 800), ('800+', n >= 800)):
        line = []
        for lab, mm in (('worst 10% BB', bbz <= np.nanpercentile(bbz, 10)), ('worst 10-25%', (bbz > np.nanpercentile(bbz, 10)) & (bbz <= np.nanpercentile(bbz, 25))),
                        ('middle 50%', (bbz > np.nanpercentile(bbz, 25)) & (bbz < np.nanpercentile(bbz, 75))), ('best 25% BB', bbz >= np.nanpercentile(bbz, 75))):
            k = m & mm & np.isfinite(claim)
            y, w = p.y.to_numpy(float)[k], p.wy.to_numpy(float)[k]
            resid = y - claim[k]
            mean = float(np.average(resid, weights=w))
            # SE with pitchers as clusters
            df = pd.DataFrame({'pid': p.pid.to_numpy()[k], 'r': resid * w, 'w': w}).groupby('pid').sum()
            se = float(np.sqrt(((df.r - mean * df.w) ** 2).sum()) / df.w.sum())
            res['walk_resid'][f'{b} | {lab}'] = [mean, se, int(k.sum())]
            line.append(f'{lab} {mean:+.3f} (SE {se:.3f}, {int(k.sum())})')
        print(f'   base {b:9s} ' + '   '.join(line))

    # ---- 5. weights: frozen against a refit of the same six on the honest pools
    X6 = np.column_stack([sz(p, f, K6[f]) for f in SIX])
    refit6 = oof(p, X6)
    d, se, wins = paired(p, frozen, refit6)
    print(f'\n5. WEIGHTS of the six. frozen {score(p, frozen)[2]:.4f}; refit, held out by season {score(p, refit6)[2]:.4f}; '
          f'refit - frozen {d:+.4f} (SE {se:.4f}, wins {wins})')
    res['weights'] = {'frozen': score(p, frozen), 'refit': score(p, refit6), 'delta': [d, se, wins], 'fit': {}}
    w = p.wy.to_numpy(float)
    for pn in ('Y', 'S'):
        m = (p.panel == pn).to_numpy()
        A = np.column_stack([np.ones(m.sum()), X6[m]]) * np.sqrt(w[m])[:, None]
        beta, *_ = np.linalg.lstsq(A, p.y.to_numpy(float)[m] * np.sqrt(w[m]), rcond=None)
        nw = beta[1:] / np.abs(beta[1:]).sum()
        res['weights']['fit'][pn] = dict(zip(SIX, [float(x) for x in nw]))
        print(f'   full fit on panel {pn}, normalized: ' + '  '.join(f'{f} {x:+.3f}' for f, x in zip(SIX, nw)))
    print('   shipped:                          ' + '  '.join(f'{f} {W6[f]:+.3f}' for f in SIX))

    # ---- 6. one more term: each candidate added to the six (refit of seven against the refit of six)
    print('\n6. ONE MORE TERM (held out by season): six + candidate against the six alone')
    res['add_one'] = {}
    rows6 = []
    for f in feats:
        if f in SIX:
            continue
        pr = oof(p, np.column_stack([X6, sz(p, f, kmap[f])]))
        d, se, wins = paired(p, refit6, pr)
        dsm = paired(p, refit6, pr, n < 800)
        res['add_one'][f] = {'all': [d, se, wins], 'under800': list(dsm)}
        rows6.append((d, f, se, wins, dsm))
    for d, f, se, wins, dsm in sorted(rows6, reverse=True):
        print(f'   + {f:16s} {d:+.4f} (SE {se:.4f}, wins {wins})    base under 800 pitches: {dsm[0]:+.4f} (SE {dsm[1]:.4f}, wins {dsm[2]})')

    # ---- 7. a term out: each of the six removed
    print('\n7. ONE TERM OUT: the six less one against the six (negative = the term helps)')
    res['drop_one'] = {}
    for j, f in enumerate(SIX):
        pr = oof(p, np.delete(X6, j, axis=1))
        d, se, wins = paired(p, refit6, pr)
        res['drop_one'][f] = [d, se, wins]
        print(f'   - {f:12s} {d:+.4f} (SE {se:.4f}, wins {wins})')

    # ---- 8. K% + walks in two other forms: K-BB% in place of K%
    j = SIX.index('kPct')
    Xk = X6.copy()
    Xk[:, j] = sz(p, 'kbbPct', kall['kbbPct'])
    pr = oof(p, Xk)
    d, se, wins = paired(p, refit6, pr)
    dsm = paired(p, refit6, pr, n < 800)
    print(f'\n8. K-BB% IN PLACE OF K%: {d:+.4f} (SE {se:.4f}, wins {wins}); base under 800: {dsm[0]:+.4f} (SE {dsm[1]:.4f}, wins {dsm[2]})')
    res['kbb_for_k'] = {'all': [d, se, wins], 'under800': list(dsm)}

    # ---- 9. shrinkage constants: one at a time on a grid, the other five at the shipped value, frozen weights
    print('\n9. SHRINKAGE k (frozen weights; the mean of r_Y and r_S along a grid; shipped value marked *)')
    res['k_sweep'] = {}
    grid = [0, 15, 42, 100, 215, 400, 700, 1046, 1600, 2500, 4000, 8000]
    for f in SIX:
        vals = []
        for k in sorted(set(grid + [int(K6[f])])):
            kk = dict(K6, **{f: float(k)})
            vals.append((k, score(p, composite(p, W6, kk))[2], score(p, composite(p, W6, kk), n < 800)[2]))
        res['k_sweep'][f] = vals
        best = max(vals, key=lambda v: v[1])
        bests = max(vals, key=lambda v: v[2])
        print(f'   {f:11s} ' + ' '.join(f'{k}{"*" if k == int(K6[f]) else ""}:{r:.4f}' for k, r, _r2 in vals))
        print(f'   {"":11s} best on all {best[0]} ({best[1]:.4f}); best under 800 pitches {bests[0]} ({bests[2]:.4f}); '
              f'shipped {dict((v[0], v[1]) for v in vals)[int(K6[f])]:.4f} / {dict((v[0], v[2]) for v in vals)[int(K6[f])]:.4f}')

    # ---- 10. one global scale on every k (is the whole formula shrunk too little or too much in small samples?)
    print('\n10. ALL SIX k TIMES ONE FACTOR (frozen weights)')
    res['k_scale'] = []
    for fac in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
        c = composite(p, W6, {f: K6[f] * fac for f in SIX})
        res['k_scale'].append([fac, score(p, c)[2], score(p, c, n < 800)[2], score(p, c, n < 300)[2]])
        print(f'   x{fac:<5} all {res["k_scale"][-1][1]:.4f}   under 800 {res["k_scale"][-1][2]:.4f}   under 300 {res["k_scale"][-1][3]:.4f}')

    # ---- 11. role: within starters and within relievers (base-period role, 50 pitches a game)
    st = p.starter.to_numpy(float) == 1
    print('\n11. WITHIN ROLE (frozen formula): ' + '  '.join(f'{lab} {score(p, frozen, m)[2]:.4f}' for lab, m in (('all', n > 0), ('starters', st), ('relievers', ~st))))
    res['role'] = {lab: score(p, frozen, m) for lab, m in (('all', n > 0), ('starters', st), ('relievers', ~st))}

    # ---- 12. the unseen pair: 2025 -> 2026, alone. The frozen weights were fit in July 2026 on 2021-2025; every refit
    # below is fit on the four EARLIER pairs only (the held-out-season rule), so nothing here has seen a 2026 pitch.
    u = ((p.panel == 'Y') & (p.season == 2025)).to_numpy()
    print(f'\n12. THE UNSEEN PAIR 2025 -> 2026 ({int(u.sum())} pitchers, pitch-weighted r)')
    res['pair2026'] = {'n': int(u.sum())}
    cand = {'Pitcher+ (frozen)': frozen, 'six, refit': refit6, 'Stuff+ alone': bench['Stuff+ alone'], 'K-BB% alone': bench['K-BB% alone'],
            'xRV/100 alone': bench['xRV/100 alone']}
    for f7 in ('strikePct', 'bbPct', 'chasePct', 'hardHitPct', 'fpsPct', 'kbbPct'):
        cand[f'six + {f7}, refit'] = oof(p, np.column_stack([X6, sz(p, f7, kmap[f7])]))
    cand['five (no GB%), refit'] = oof(p, np.delete(X6, SIX.index('gbPct'), axis=1))
    for name, pr in cand.items():
        r_all = score(p, pr, u)[0]
        r_small = score(p, pr, u & (n < 800))[0]
        line = f'   {name:24s} r {r_all:.4f}   base under 800 pitches {r_small:.4f}'
        res['pair2026'][name] = {'r': r_all, 'r_under800': r_small}
        if name not in ('Pitcher+ (frozen)',):
            ref = frozen if name in ('six, refit', 'Stuff+ alone', 'K-BB% alone', 'xRV/100 alone') else refit6
            d, se, _w = paired(p, ref, pr, u)
            res['pair2026'][name]['delta'] = [d, se, 'frozen' if ref is frozen else 'six, refit']
            line += f'   against {"frozen" if ref is frozen else "the refit six"}: {d:+.4f} (SE {se:.4f})'
        print(line)
    # the same deltas on each EARLIER pair, to read the 2026 number against its own history
    print('   refit - frozen by pair: ' + '  '.join(
        f'{s_}->{s_ + 1} {score(p, refit6, (p.panel == "Y").to_numpy() & (p.season == s_).to_numpy())[0] - score(p, frozen, (p.panel == "Y").to_numpy() & (p.season == s_).to_numpy())[0]:+.4f}'
        for s_ in sorted(p.season[p.panel == 'Y'].unique())))
    s7 = cand['six + strikePct, refit']
    print('   strike% term by pair:   ' + '  '.join(
        f'{s_}->{s_ + 1} {score(p, s7, (p.panel == "Y").to_numpy() & (p.season == s_).to_numpy())[0] - score(p, refit6, (p.panel == "Y").to_numpy() & (p.season == s_).to_numpy())[0]:+.4f}'
        for s_ in sorted(p.season[p.panel == 'Y'].unique())))
    # walk residual on the unseen pair
    for lab, mm in (('worst 10% BB', bbz <= np.nanpercentile(bbz, 10)), ('worst 10-25%', (bbz > np.nanpercentile(bbz, 10)) & (bbz <= np.nanpercentile(bbz, 25))),
                    ('middle 50%', (bbz > np.nanpercentile(bbz, 25)) & (bbz < np.nanpercentile(bbz, 75))), ('best 25% BB', bbz >= np.nanpercentile(bbz, 75))):
        k = u & mm & np.isfinite(claim)
        y_, w_ = p.y.to_numpy(float)[k], p.wy.to_numpy(float)[k]
        print(f'   walk group {lab:13s} future xRV/100 minus stated {np.average(y_ - claim[k], weights=w_):+.3f} ({int(k.sum())} pitchers)')
    x_, y_, w_ = claim[u], p.y.to_numpy(float)[u], p.wy.to_numpy(float)[u]
    sl = np.average((x_ - np.average(x_, weights=w_)) * (y_ - np.average(y_, weights=w_)), weights=w_) / np.average((x_ - np.average(x_, weights=w_)) ** 2, weights=w_)
    print(f'   calibration slope of the stated runs on this pair: {sl:.2f}')
    res['pair2026']['calibration'] = float(sl)

    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(OUT + '.tmp', OUT)
    print(f'\nwrote {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()

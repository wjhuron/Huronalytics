#!/usr/bin/env python3
"""aaa_pitcherplus_splithalf.py: does Pitcher+ forecast inside Triple-A? (2026-11-30, per Wally; research only)

Every test of the Pitcher+ formula used MLB pitchers. The AAA Free Agents and Rule 5 tabs read it on Triple-A pitchers,
some with a walk rate no MLB pitcher keeps (Andrew Moore, 25%). This scores it on the 2026 Triple-A regular season:
each pitcher's games alternate into two halves (his 1st, 3rd, ... game and his 2nd, 4th, ...), each half is graded by the
pool builder's own code (aaa_pitcher_pool.score_batch: the card's Stuff+ model rule, Loc+, rates, xRV/100), Pitcher+ is
scored on the pool's shipped Triple-A baseline and shift, and one half's number is read against the OTHER half's
xRV/100. No gate on the target half; weights are its pitches. One season only: there is no second Triple-A corpus.

  build   grade the halves -> data/_milb2026/_aaa_pp_halves.json   (about 10 minutes, alone on this machine)
  read    the tables

  .venv/bin/python scripts/research/cards/aaa_pitcherplus_splithalf.py build
  .venv/bin/python scripts/research/cards/aaa_pitcherplus_splithalf.py read
"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

M = os.path.join(ROOT, 'data', '_milb2026')
HALVES = os.path.join(M, '_aaa_pp_halves.json')
POOL = os.path.join(M, 'pitcher_pool_AAA.json')
OUT = os.path.join(ROOT, 'data', '_pplus_aaa_splithalf.json')
BASE_MIN = 100


def build():
    import aaa_pitcher_pool as AP
    paths, _tg = AP.split_batches()
    pool = json.load(open(POOL))
    s_shift, l_shift = pool['shift']['stuff'], pool['shift']['loc']
    out = {}
    tmpd = tempfile.mkdtemp(prefix='aaa_pp_half_')
    for bi, path in enumerate(paths):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df['_pk'] = df.PitchID.str.split('_').str[0]
        games = df[['mlbId', 'Game Date', '_pk']].drop_duplicates().sort_values(['mlbId', 'Game Date', '_pk'])
        games['_half'] = games.groupby('mlbId').cumcount() % 2
        df = df.merge(games, on=['mlbId', 'Game Date', '_pk'], validate='m:1')
        for h in (0, 1):
            fn = os.path.join(tmpd, f'b{bi}_h{h}.csv')
            df[df._half == h].drop(columns=['_pk', '_half']).to_csv(fn, index=False)
            got = AP.score_batch(fn, {})
            os.remove(fn)
            for mid, g in got.items():
                rec = g['rec']
                s = [int(round(x[1] - s_shift.get(x[0], 0.0))) for x in g['grades'] if x[0] and x[1] is not None]
                loc = [int(round(x[3] - l_shift.get(str(x[2]), l_shift.get(x[2], 0.0)))) for x in g['grades'] if x[2] is not None]
                rec['stuffScore'] = sum(s) / len(s) if s else None
                rec['locPlus'] = sum(loc) / len(loc) if loc else None
                out.setdefault(str(mid), {})[str(h)] = {k: rec.get(k) for k in (
                    'name', 'club', 'count', 'tbf', 'stuffScore', 'locPlus', 'kPct', 'bbPct', 'kbbPct', 'izWhiffPct', 'xRv100', 'gbPct',
                    'xwOBA', 'pa')}
            print(f'batch {bi} half {h}: {len(got)} pitchers', flush=True)
        del df
    for p in paths:
        os.remove(p)
    tg = os.path.join(M, '_aaa_pbatch_teamgames.json')
    if os.path.exists(tg):
        os.remove(tg)
    with open(HALVES + '.tmp', 'w') as f:
        json.dump(out, f)
    os.replace(HALVES + '.tmp', HALVES)
    print(f'wrote {os.path.relpath(HALVES, ROOT)}: {len(out)} pitchers')


def wr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def read():
    from pipeline import pitcherplus as PP
    pool = json.load(open(POOL))
    base = {k: tuple(v) for k, v in pool['pitcherPlusBase'].items()}
    H = json.load(open(HALVES))
    rows = []
    for mid, hh in H.items():
        if '0' not in hh or '1' not in hh:
            continue
        for a, b in (('0', '1'), ('1', '0')):
            A, B = hh[a], hh[b]
            if (A.get('count') or 0) < BASE_MIN or B.get('xRv100') is None or not B.get('count'):
                continue
            if A.get('stuffScore') is None or A.get('xRv100') is None:
                continue
            pp = PP.score_row(dict(A, team=A['club']), base)
            if pp is None:
                continue
            rows.append({'mid': mid, 'n': A['count'], 'pp': pp, 'stuff': A['stuffScore'], 'loc': A.get('locPlus'), 'k': A.get('kPct'),
                         'bb': A.get('bbPct'), 'kbb': A.get('kbbPct'), 'xrv': A['xRv100'], 'xw': A.get('xwOBA'),
                         'y': B['xRv100'], 'wy': B['count'], 'pp_other': PP.score_row(dict(B, team=B['club']), base) if B.get('stuffScore') is not None else None})
    d = pd.DataFrame(rows)
    d['y'] = d.y - np.average(d.y, weights=d.wy)
    n = d.n.to_numpy(float)
    res = {'rows': len(d), 'pitchers': int(d.mid.nunique())}
    print(f'Triple-A 2026 split half: {len(d)} rows from {d.mid.nunique()} pitchers (base half >= {BASE_MIN} pitches; every target half, pitch-weighted)')
    buckets = [('all', n >= BASE_MIN), ('100-299', (n >= 100) & (n < 300)), ('300-799', (n >= 300) & (n < 800)), ('800+', n >= 800)]
    # a shrunk xwOBA like hdERA reads it: toward the mean at N0 250 PA is done on PA; here pitches / 3.9 stands in
    feats = {'Pitcher+': d.pp, 'Stuff+ alone': d.stuff, 'Loc+ alone': d['loc'], 'K% alone': d.k, 'K-BB% alone': d.kbb, 'xRV/100 alone': d.xrv,
             'BB% alone (flipped)': -d.bb, 'xwOBA alone (flipped)': -d.xw}
    print(f'   {"pitch-weighted r with the other half xRV/100":46s}' + ''.join(f'{b:>10s}' for b, _m in buckets))
    res['r'] = {}
    for name, x in feats.items():
        vals = []
        for _b, m in buckets:
            k = m & x.notna().to_numpy()
            vals.append(wr(x.to_numpy(float)[k], d.y.to_numpy(float)[k], d.wy.to_numpy(float)[k]) if k.sum() > 30 else np.nan)
        res['r'][name] = vals
        print(f'   {name:46s}' + ''.join(f'{v:10.3f}' for v in vals))
    print(f'   {"rows":46s}' + ''.join(f'{int(m.sum()):>10d}' for _b, m in buckets))
    # calibration of the stated runs
    claim = PP.PRED_SLOPE * (d.pp.to_numpy(float) - 100)
    y, w = d.y.to_numpy(float), d.wy.to_numpy(float)
    print('   calibration slope of the stated runs (1 = as stated): ' + '  '.join(
        f'{b} {np.average((claim[m] - np.average(claim[m], weights=w[m])) * (y[m] - np.average(y[m], weights=w[m])), weights=w[m]) / np.average((claim[m] - np.average(claim[m], weights=w[m])) ** 2, weights=w[m]):.2f}'
        for b, m in buckets))
    # reliability and noise of Pitcher+ itself
    k = d.pp_other.notna().to_numpy() & (d.n.to_numpy() >= BASE_MIN)
    both = d[k & (d.wy.to_numpy() >= BASE_MIN)]
    rr = float(np.corrcoef(both.pp, both.pp_other)[0, 1])
    se = float(np.sqrt(((both.pp - both.pp_other) ** 2 / 2).mean()))
    print(f'   Pitcher+ half against half (both >= {BASE_MIN} pitches, {len(both) // 2} pitchers): r {rr:.3f}, noise SE {se:.1f} points, SD {both.pp.std():.1f}')
    res['reliability'] = {'r': rr, 'se': se}
    # walk groups: is Pitcher+ too kind to wild pitchers in Triple-A?
    print('   WALK GROUPS (base-half BB%): other-half xRV/100 minus the stated runs, pitch-weighted')
    res['walk'] = {}
    bb = d.bb.to_numpy(float)
    for lab, m in (('BB% 16%+', bb >= 0.16), ('13-16%', (bb >= 0.13) & (bb < 0.16)), ('10-13%', (bb >= 0.10) & (bb < 0.13)),
                   ('7-10%', (bb >= 0.07) & (bb < 0.10)), ('under 7%', bb < 0.07)):
        r = y[m] - claim[m]
        mean = float(np.average(r, weights=w[m]))
        g = pd.DataFrame({'mid': d.mid.to_numpy()[m], 'r': r * w[m], 'w': w[m]}).groupby('mid').sum()
        se_ = float(np.sqrt(((g.r - mean * g.w) ** 2).sum()) / g.w.sum())
        res['walk'][lab] = [mean, se_, int(m.sum()), float(np.average(d.pp.to_numpy(float)[m], weights=w[m]))]
        print(f'      {lab:9s} {mean:+.3f} (SE {se_:.3f}; {int(m.sum())} rows; mean Pitcher+ {res["walk"][lab][3]:.1f})')
    # does BB% add to Pitcher+ here? one free coefficient, leave-one-fold-out over 5 pitcher folds
    fold = d.mid.astype(int).to_numpy() % 5
    X0 = np.column_stack([np.ones(len(d)), d.pp.to_numpy(float)])
    for name, extra in (('BB%', d.bb), ('K-BB%', d.kbb), ('Loc+', d['loc']), ('xwOBA', d.xw)):
        ok = extra.notna().to_numpy()
        p0, p1 = np.full(len(d), np.nan), np.full(len(d), np.nan)
        for f in range(5):
            tr, te = ok & (fold != f), ok & (fold == f)
            for X, pr in ((X0, p0), (np.column_stack([X0, extra.fillna(0).to_numpy(float)]), p1)):
                A = X[tr] * np.sqrt(w[tr])[:, None]
                beta, *_ = np.linalg.lstsq(A, y[tr] * np.sqrt(w[tr]), rcond=None)
                pr[te] = X[te] @ beta
        r0, r1 = wr(p0[ok], y[ok], w[ok]), wr(p1[ok], y[ok], w[ok])
        # bootstrap over pitchers
        rng = np.random.default_rng(0)
        mids = d.mid.to_numpy()[ok]
        um, inv = np.unique(mids, return_inverse=True)
        idxs = [np.flatnonzero(inv == j) for j in range(len(um))]
        bs = []
        for _ in range(400):
            ii = np.concatenate([idxs[j] for j in rng.integers(0, len(um), len(um))])
            bs.append(wr(p1[ok][ii], y[ok][ii], w[ok][ii]) - wr(p0[ok][ii], y[ok][ii], w[ok][ii]))
        res.setdefault('add', {})[name] = [r0, r1, float(np.std(bs))]
        print(f'   Pitcher+ and {name:6s} against Pitcher+ alone (held-out pitchers): {r1:.4f} against {r0:.4f}, {r1 - r0:+.4f} (SE {np.std(bs):.4f})')
    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(OUT + '.tmp', OUT)
    print(f'wrote {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    {'build': build, 'read': read}[sys.argv[1]]()

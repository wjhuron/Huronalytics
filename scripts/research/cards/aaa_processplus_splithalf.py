#!/usr/bin/env python3
"""aaa_processplus_splithalf.py: do the hitter grades forecast inside Triple-A? (2026-11-30, per Wally; research only)

Process+ and its three parts (BB+, SD+, CT+) carry weights fit on MLB hitters (52 / 17 / 31). The AAA Hitters tab, the
Rule 5 Hitters tab and the AAA hitter cards read them on Triple-A hitters. The pitcher twin of this test
(aaa_pitcherplus_splithalf.py) found the MLB pitcher weights wrong for Triple-A. This is the same test for hitters, on
the 2026 Triple-A regular season: each hitter's games alternate into two halves, each half is graded by the hitter pool
builder's own code (aaa_relative_grades.py: the card's row builder, BB+ with and without bat speed, SD+ and CT+ from the
season's MLB cell tables), and one half's grade is read against the OTHER half's wOBA and xwOBA. No gate on the target
half; weights are its plate appearances. One season only.

  build   grade the halves -> data/_milb2026/_aaa_proc_halves.json   (about 25 minutes, alone on this machine)
  read    the tables

  PYTHONHASHSEED=0 .venv/bin/python scripts/research/cards/aaa_processplus_splithalf.py build
  .venv/bin/python scripts/research/cards/aaa_processplus_splithalf.py read
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

M = os.path.join(ROOT, 'data', '_milb2026')
HALVES = os.path.join(M, '_aaa_proc_halves.json')
OUT = os.path.join(ROOT, 'data', '_proc_aaa_splithalf.json')
BASE_MIN = 60                      # plate appearances in the base half (a convention; buckets are reported)
KEEP = ('pa', 'count', 'nSwings', 'nBip', 'wOBA', 'xwOBA', 'xwOBAcon', 'bbPct', 'kPct', 'iso', 'processPlus', 'bbPlus', 'sdPlus', 'ctPlus',
        'chasePct', 'whiffPct', 'izContactPct', 'ev95', 'ev95Air', 'hardHitPct', 'barrelPct', 'batSpeed')


def build():
    import aaa_relative_grades as AR
    from cards import milb_corpus as mc
    from cards.hitter import load_metadata, load_pitch_data
    from pipeline.contact import compute_ct_plus
    from pipeline.sdplus import compute_sd_plus
    from pipeline.utils import ALL_TEAMS
    from pipeline.window_pool import bb_plus_chain, build_window_hitter_row, plus_post_chain, process_plus_from_atoms
    paths = AR.split_batches()
    all_pitches = load_pitch_data()
    metadata = load_metadata()
    G = metadata.get('gutsConstants') or {}
    ep = {(p.get('Pitcher'), p.get('PTeam')) for p in all_pitches if p.get('Pitch Type') == 'EP'}
    all_pitches = [p for p in all_pitches if (p.get('Pitcher'), p.get('PTeam')) not in ep]
    by = defaultdict(list)
    for p in all_pitches:
        if not p.get('_roc_pitcher_pitch') and p.get('Batter') and p.get('BTeam') in ALL_TEAMS:
            by[(p['Batter'], p['BTeam'])].append(p)
    by = dict(by)
    out = {}
    for i, path in enumerate(paths):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df['_level'], df['_gameType'] = 'AAA', 'R'
        df['_pk'] = df.PitchID.str.split('_').str[0]
        games = df[['mlbId', 'Game Date', '_pk']].drop_duplicates().sort_values(['mlbId', 'Game Date', '_pk'])
        games['_half'] = games.groupby('mlbId').cumcount() % 2
        df = df.merge(games, on=['mlbId', 'Game Date', '_pk'], validate='m:1')
        groups = {}
        for (mid, h), g in df.groupby(['mlbId', '_half']):
            rows = g.drop(columns=['mlbId', '_pk', '_half']).to_dict('records')
            mc._to_mlb_currency(rows)
            mc._swap_neutral_metrics(rows, f'{mid}|{h}')
            rows.sort(key=lambda r: (r['Game Date'], r['PitchID']))
            groups[f'{mid}|{h}'] = [q for q in mc.as_pickle_rows(rows, all_pitches) if (q.get('Pitcher'), q.get('PTeam')) not in ep]
        del df
        recs = {}
        for key, pl in groups.items():
            if not pl:
                continue
            name, club = pl[-1].get('Batter'), pl[-1].get('BTeam')
            row = build_window_hitter_row(pl, metadata, {'hitter': name, 'team': club, '_isROC': club == 'ROC'})
            free = dict(row, batSpeed=None)
            bb_plus_chain(row, metadata)
            bb_plus_chain(free, metadata)
            row['_bbPlusNoBat'] = free.get('bbPlus')
            row['_procBbNoBat'] = free.get('_procBb')
            recs[key] = (name, club, row)
        _, _, sd = compute_sd_plus(all_pitches, by, lg_woba=G.get('lgWOBA'), woba_scale=G.get('wOBAScale'), extra_groups=groups)
        _, _, ct = compute_ct_plus(all_pitches, by, lg_woba=G.get('lgWOBA'), woba_scale=G.get('wOBAScale'), extra_groups=groups)
        for key, (name, club, row) in recs.items():
            s, c = sd.get(key), ct.get(key)
            row['sdPlus'] = s['sdPlus'] if s else None
            row['_procSd'] = s['raw_sd'] if s else None
            row['ctPlus'] = c['ctPlus'] if c else None
            row['_procCt'] = c['raw_ct'] if c else None
            plus_post_chain(row, metadata)
            process_plus_from_atoms(row, metadata)
            mid, h = key.split('|')
            out.setdefault(mid, {})[h] = dict({k: row.get(k) for k in KEEP}, name=name, club=club, bbPlusNoBat=row.get('_bbPlusNoBat'),
                                              procBb=row.get('_procBb'), procBbNoBat=row.get('_procBbNoBat'), procSd=row.get('_procSd'),
                                              procCt=row.get('_procCt'))
        print(f'batch {i + 1}/{len(paths)}: {len(recs)} hitter halves, {len(out)} hitters so far', flush=True)
        del groups, recs
    for p in paths:
        os.remove(p)
    with open(HALVES + '.tmp', 'w') as f:
        json.dump(out, f)
    os.replace(HALVES + '.tmp', HALVES)
    print(f'wrote {os.path.relpath(HALVES, ROOT)}: {len(out)} hitters')


def wr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def read():
    H = json.load(open(HALVES))
    meta = json.load(open(os.path.join(ROOT, 'data', 'metadata_rs.json')))
    std = meta.get('processPlusStandardization') or {}
    rows = []
    for mid, hh in H.items():
        if '0' not in hh or '1' not in hh:
            continue
        for a, b in (('0', '1'), ('1', '0')):
            A, B = hh[a], hh[b]
            if (A.get('pa') or 0) < BASE_MIN or not B.get('pa') or B.get('wOBA') is None:
                continue
            r = {'mid': int(mid), 'n': A['pa'], 'wy': B['pa'], 'y_woba': B['wOBA'], 'y_xw': B.get('xwOBA')}
            r.update({k: A.get(k) for k in ('processPlus', 'bbPlus', 'bbPlusNoBat', 'sdPlus', 'ctPlus', 'wOBA', 'xwOBA', 'xwOBAcon', 'bbPct', 'kPct',
                                           'iso', 'chasePct', 'whiffPct', 'ev95', 'hardHitPct', 'barrelPct', 'procBb', 'procBbNoBat', 'procSd', 'procCt')})
            rows.append(r)
    d = pd.DataFrame(rows)
    res = {'rows': len(d), 'hitters': int(d.mid.nunique())}
    n, w = d.n.to_numpy(float), d.wy.to_numpy(float)
    print(f'Triple-A 2026 hitters, split half: {len(d)} rows from {d.mid.nunique()} hitters (base half >= {BASE_MIN} PA; every target half, PA-weighted)')
    buckets = [('all', n >= BASE_MIN), ('60-119', (n >= 60) & (n < 120)), ('120-199', (n >= 120) & (n < 200)), ('200+', n >= 200)]
    for tgt, lab in (('y_woba', 'wOBA'), ('y_xw', 'xwOBA')):
        y = d[tgt].to_numpy(float)
        print(f'\n   PA-weighted r with the other half {lab:6s}' + ' ' * 14 + ''.join(f'{b:>10s}' for b, _m in buckets))
        res[lab] = {}
        for name, col, sign in (('Process+', 'processPlus', 1), ('BB+', 'bbPlus', 1), ('BB+ without bat speed', 'bbPlusNoBat', 1), ('SD+', 'sdPlus', 1),
                                ('CT+', 'ctPlus', 1), ('wOBA', 'wOBA', 1), ('xwOBA', 'xwOBA', 1), ('xwOBAcon', 'xwOBAcon', 1), ('BB%', 'bbPct', 1),
                                ('K% (flipped)', 'kPct', -1), ('ISO', 'iso', 1), ('EV95', 'ev95', 1), ('Chase% (flipped)', 'chasePct', -1),
                                ('Whiff% (flipped)', 'whiffPct', -1)):
            x = sign * pd.to_numeric(d[col], errors='coerce').to_numpy(float)
            vals = []
            for _b, m in buckets:
                k = m & np.isfinite(x) & np.isfinite(y)
                vals.append(wr(x[k], y[k], w[k]) if k.sum() > 30 else np.nan)
            res[lab][name] = vals
            print(f'   {name:46s}' + ''.join(f'{v:10.3f}' for v in vals))
        print(f'   {"rows":46s}' + ''.join(f'{int(m.sum()):>10d}' for _b, m in buckets))
    # the weights: the three unshrunk atoms, standardized as the site does, fit on Triple-A (held out by hitter fold)
    ok = d[['procBbNoBat', 'procSd', 'procCt']].notna().all(axis=1).to_numpy() & np.isfinite(d.y_woba.to_numpy(float))
    Z = np.column_stack([(d[c].to_numpy(float) - std[k]['mean']) / std[k]['sd'] for c, k in (('procBbNoBat', 'bbRaw'), ('procSd', 'sdRaw'), ('procCt', 'ctRaw'))])
    fold = d.mid.to_numpy() % 5
    rng = np.random.default_rng(0)
    for tgt, lab in (('y_woba', 'wOBA'), ('y_xw', 'xwOBA')):
        y = d[tgt].to_numpy(float)
        k = ok & np.isfinite(y)
        ship = Z @ np.array([0.52, 0.17, 0.31])
        pred = np.full(len(d), np.nan)
        for f in range(5):
            tr, te = k & (fold != f), k & (fold == f)
            A = np.column_stack([np.ones(tr.sum()), Z[tr]]) * np.sqrt(w[tr])[:, None]
            beta, *_ = np.linalg.lstsq(A, y[tr] * np.sqrt(w[tr]), rcond=None)
            pred[te] = np.column_stack([np.ones(te.sum()), Z[te]]) @ beta
        A = np.column_stack([np.ones(k.sum()), Z[k]]) * np.sqrt(w[k])[:, None]
        beta, *_ = np.linalg.lstsq(A, y[k] * np.sqrt(w[k]), rcond=None)
        nw = beta[1:] / np.abs(beta[1:]).sum()
        r_ship, r_fit = wr(ship[k], y[k], w[k]), wr(pred[k], y[k], w[k])
        mids = d.mid.to_numpy()[k]
        um, inv = np.unique(mids, return_inverse=True)
        idxs = [np.flatnonzero(inv == j) for j in range(len(um))]
        bs = []
        for _ in range(400):
            ii = np.concatenate([idxs[j] for j in rng.integers(0, len(um), len(um))])
            bs.append(wr(pred[k][ii], y[k][ii], w[k][ii]) - wr(ship[k][ii], y[k][ii], w[k][ii]))
        res[f'weights_{lab}'] = {'ship_r': r_ship, 'fit_r': r_fit, 'se': float(np.std(bs)), 'fit': [float(x) for x in nw]}
        print(f'\n   WEIGHTS against the other half {lab}: shipped 52 / 17 / 31 on the three atoms r {r_ship:.4f}; Triple-A fit (held-out hitters) {r_fit:.4f}, '
              f'{r_fit - r_ship:+.4f} (SE {np.std(bs):.4f}); fitted weights BB {nw[0]:.2f} / SD {nw[1]:.2f} / CT {nw[2]:.2f}')
    with open(OUT + '.tmp', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(OUT + '.tmp', OUT)
    print(f'wrote {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    {'build': build, 'read': read}[sys.argv[1]]()

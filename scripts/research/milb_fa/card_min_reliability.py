"""Split-half reliability of the card's headline stats by sample size, to set the
per-level card minimums for the MiLB FA card run (per Wally 2026-11-09).

For each sample size N (batters faced or PA) and each player with >= N, draw N of his
plate appearances at random, split them odd / even into two halves, correlate the
halves across players and step up to N with Spearman-Brown. Repeated over seeds.
Pitch-level stats (Stuff+, CSW%) use the pitches inside the sampled PAs.
Reads the 2026 MLB pitch pickle. MLB, not AAA: AAA is the same game at a
similar spread, and the pickle is the one full-season pitch file here.

    python3 scripts/research/milb_fa/card_min_reliability.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline.utils import CSW_DESCRIPTIONS  # noqa: E402

rows = pd.read_pickle(os.path.join(ROOT, 'data', 'all_pitches_rs_cache.pkl'))
df = pd.DataFrame([r for r in rows if r.get('_source') == 'MLB'],
                  columns=['Pitcher', 'Batter', 'PitchID', 'Description', 'Event', 'xwOBA', 'Stuff+'])
pid = df.PitchID.str.split('_')
df['pa'] = pid.str[0] + '_' + pid.str[1]
df['stuff'] = pd.to_numeric(df['Stuff+'], errors='coerce')
df['csw'] = df.Description.isin(CSW_DESCRIPTIONS).astype(float)
ev = df[df.Event.notna() & (df.Event != '')].drop_duplicates('pa', keep='last').copy()
ev['k'] = ev.Event.str.startswith('Strikeout').astype(float)
ev['bb'] = ev.Event.isin(['Walk']).astype(float)
ev['kbb'] = ev.k - ev.bb
ev['xw'] = pd.to_numeric(ev.xwOBA, errors='coerce')
pitch_pa = df.groupby(['pa']).agg(stuff=('stuff', 'mean'), stuffn=('stuff', 'count'),
                                  csw=('csw', 'sum'), n=('csw', 'size'))
ev = ev.join(pitch_pa[['stuff', 'stuffn', 'csw', 'n']].rename(columns=lambda c: 'p_' + c), on='pa')


def half_stat(g, stat):
    if stat == 'stuff':
        w = g.p_stuffn.to_numpy(); v = g.p_stuff.to_numpy()
        ok = w > 0
        return np.average(v[ok], weights=w[ok]) if ok.any() else np.nan
    if stat == 'csw':
        return g.p_csw.sum() / g.p_n.sum()
    return np.nanmean(g[stat].to_numpy())


def rel(side, stat, N, seeds=20):
    key = 'Pitcher' if side == 'pit' else 'Batter'
    out = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        a, b = [], []
        for _, g in ev.groupby(key):
            if len(g) < N:
                continue
            take = g.iloc[rng.permutation(len(g))[:N]]
            a.append(half_stat(take.iloc[0::2], stat)); b.append(half_stat(take.iloc[1::2], stat))
        a, b = np.array(a), np.array(b)
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.sum() < 30:
            return np.nan, int(ok.sum())
        r = np.corrcoef(a[ok], b[ok])[0, 1]
        out.append(2 * r / (1 + r))
    return float(np.mean(out)), int(ok.sum())


GRID = [20, 30, 40, 60, 80, 100, 125, 150, 200]
for side, stats in (('pit', ['stuff', 'csw', 'kbb', 'k', 'bb', 'xw']), ('bat', ['k', 'bb', 'kbb', 'xw'])):
    print(f'\n{side}: N = batters faced' if side == 'pit' else f'\n{side}: N = PA')
    print('N    ' + ''.join(f'{s:>8}' for s in stats) + '   players')
    for N in GRID:
        vals = [rel(side, s, N) for s in stats]
        print(f'{N:<5}' + ''.join(f'{v[0]:8.2f}' for v in vals) + f'   {vals[0][1]}')

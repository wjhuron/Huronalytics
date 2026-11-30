"""Break-even sample for a card's raw stat (MiLB FA card run, per Wally 2026-11-09).

Question: from what sample does a card's raw number tell you more about the player
than assuming league average? Objective, per stat and sample size N:

    D(N) = mean_players (raw_N - target)^2  -  mean_players (poolmean_N - target)^2

raw_N is the stat over N randomly drawn PAs (batters faced for pitchers); target is
the same stat over the player's OTHER PAs that season (independent of the draw, so
target noise adds the same constant to both terms and cancels). D < 0 means the raw
number beats league average. The break-even N* is where D crosses zero (linear
interpolation on the grid). This is a crossover on a measured objective, not an
interior optimum: a gate that trades coverage against noise has none without a cost
for a misleading card.

Replicates: MLB regular seasons 2021-2025 (data/_statcast{yr}_cache.pkl) and 2026
(data/all_pitches_rs_cache.pkl, MLB rows), each self-contained. A player enters at N
with >= N + MIN_TARGET PAs. Players weighted equally. SEEDS random draws per season.

Per-PA stats: K%, BB% (unintentional), K-BB%, wOBA (2026 FanGraphs weights on the
event), xwOBA (Savant estimate on balls in play; K 0, BB .69, HBP .72; IBB dropped).

    python3 scripts/research/milb_fa/card_min_breakeven.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
GRID = [10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300]
MIN_TARGET = 50
SEEDS = 10
W = {'single': .884, 'double': 1.256, 'triple': 1.591, 'home_run': 2.048, 'walk': .69, 'hit_by_pitch': .72}
STATS = ['k', 'bb', 'kbb', 'woba', 'xwoba']


def pa_frame_cache(yr):
    d = pd.read_pickle(os.path.join(ROOT, 'data', f'_statcast{yr}_cache.pkl'))
    d = d[(d.game_type == 'R') & d.events.notna()]
    d = d[~d.events.isin(['intent_walk', 'truncated_pa'])]
    ev = d.events.astype(str)
    out = pd.DataFrame({'pitcher': d.pitcher.to_numpy(), 'batter': d.batter.to_numpy()})
    out['k'] = ev.str.startswith('strikeout').to_numpy().astype(float)
    out['bb'] = (ev == 'walk').to_numpy().astype(float)
    out['woba'] = ev.map(W).fillna(0.0).to_numpy()   # every other event is an out-valued PA: 0
    est = pd.to_numeric(d.estimated_woba_using_speedangle, errors='coerce').to_numpy(dtype='float64', na_value=np.nan)
    bip = d.bb_type.notna().to_numpy()
    xw = np.where(bip, est, np.where(out.k == 1, 0.0, np.where(ev == 'walk', .69,
                  np.where(ev == 'hit_by_pitch', .72, np.nan))))
    out['xwoba'] = xw
    return out


def pa_frame_2026():
    rows = pd.read_pickle(os.path.join(ROOT, 'data', 'all_pitches_rs_cache.pkl'))
    d = pd.DataFrame([r for r in rows if r.get('_source') == 'MLB' and r.get('Event')],
                     columns=['Pitcher', 'Batter', 'PitchID', 'Event', 'BBType', 'xwOBA'])
    pid = d.PitchID.str.split('_')
    d['pa'] = pid.str[0] + '_' + pid.str[1]
    d = d.drop_duplicates('pa', keep='last')          # one outcome per PA
    d = d[~d.Event.isin(['Intent Walk'])]
    ev = d.Event.astype(str)
    out = pd.DataFrame({'pitcher': d.Pitcher.to_numpy(), 'batter': d.Batter.to_numpy()})
    out['k'] = ev.str.startswith('Strikeout').to_numpy().astype(float)
    out['bb'] = (ev == 'Walk').to_numpy().astype(float)
    w26 = {'Single': .884, 'Double': 1.256, 'Triple': 1.591, 'Home Run': 2.048, 'Walk': .69, 'Hit By Pitch': .72}
    out['woba'] = ev.map(w26).fillna(0.0).to_numpy()
    est = pd.to_numeric(d.xwOBA, errors='coerce').to_numpy(dtype='float64', na_value=np.nan)
    bip = d.BBType.notna().to_numpy() & (d.BBType.astype(str) != '').to_numpy()
    out['xwoba'] = np.where(bip, est, np.where(out.k == 1, 0.0, np.where(ev == 'Walk', .69,
                            np.where(ev == 'Hit By Pitch', .72, np.nan))))
    return out


def pa_frame_aaa():
    """2026 AAA regular season from the MiLB corpus, ids through players.csv.gz."""
    root = os.path.join(ROOT, 'data', '_milb2026')
    man = pd.read_csv(os.path.join(root, 'manifest.csv'), usecols=['game_pk', 'level', 'gameType'])
    keep = set(man[(man.level == 'AAA') & (man.gameType == 'R')].game_pk)
    pl = pd.read_csv(os.path.join(root, 'players.csv.gz'))
    pid = {(g, t, n): i for g, t, n, i in zip(pl.game_pk, pl.team, pl.name, pl.mlbId)}
    parts = []
    for ch in pd.read_csv(os.path.join(root, 'milb2026_pitches.csv.gz'), chunksize=200_000,
                          usecols=['PTeam', 'Pitcher', 'BTeam', 'Batter', 'Event', 'BBType', 'xwOBA', 'PitchID']):
        ch = ch[ch.Event.notna()]
        ch['_pk'] = ch.PitchID.str.split('_').str[0].astype(int)
        parts.append(ch[ch._pk.isin(keep)])
    d = pd.concat(parts, ignore_index=True)
    d['pa'] = d.PitchID.str.rsplit('_', n=1).str[0]
    d = d.drop_duplicates('pa', keep='last')
    d = d[d.Event != 'Intent Walk']
    ev = d.Event.astype(str)
    out = pd.DataFrame({'pitcher': [pid.get(k) for k in zip(d._pk, d.PTeam, d.Pitcher)],
                        'batter': [pid.get(k) for k in zip(d._pk, d.BTeam, d.Batter)]})
    miss = out.isna().mean()
    print(f'AAA corpus: {len(d)} PAs; unmatched id share pitcher {miss.pitcher:.3f} batter {miss.batter:.3f}')
    out['k'] = ev.str.startswith('Strikeout').to_numpy().astype(float)
    out['bb'] = (ev == 'Walk').to_numpy().astype(float)
    w26 = {'Single': .884, 'Double': 1.256, 'Triple': 1.591, 'Home Run': 2.048, 'Walk': .69, 'Hit By Pitch': .72}
    out['woba'] = ev.map(w26).fillna(0.0).to_numpy()
    est = pd.to_numeric(d.xwOBA, errors='coerce').to_numpy(dtype='float64', na_value=np.nan)
    bip = d.BBType.notna().to_numpy()
    out['xwoba'] = np.where(bip, est, np.where(out.k == 1, 0.0, np.where(ev == 'Walk', .69,
                            np.where(ev == 'Hit By Pitch', .72, np.nan))))
    return out


def breakeven(pa, key):
    pa = pa[pa[key].notna()]
    pa = pa.assign(kbb=pa.k - pa.bb)
    groups = [g[STATS].to_numpy() for _, g in pa.groupby(key)]
    res = {}
    for N in GRID:
        elig = [g for g in groups if len(g) >= N + MIN_TARGET]
        if len(elig) < 40:
            continue
        D = np.zeros(len(STATS))
        for s in range(SEEDS):
            rng = np.random.default_rng(s)
            raw, tgt = [], []
            for g in elig:
                p = rng.permutation(len(g))
                raw.append(np.nanmean(g[p[:N]], axis=0)); tgt.append(np.nanmean(g[p[N:]], axis=0))
            raw, tgt = np.array(raw), np.array(tgt)
            mu = np.nanmean(raw, axis=0)
            D += np.nanmean((raw - tgt) ** 2, axis=0) - np.nanmean((mu - tgt) ** 2, axis=0)
        res[N] = (D / SEEDS, len(elig))
    return res


def cross(res, j):
    Ns = sorted(res)
    for a, b in zip(Ns, Ns[1:]):
        da, db = res[a][0][j], res[b][0][j]
        if da > 0 >= db:
            return a + (b - a) * da / (da - db)
    return None if res[Ns[-1]][0][j] > 0 else f'<{Ns[0]}'


def main():
    seasons = [a if a == 'AAA' else int(a) for a in sys.argv[1:]] or [2021, 2022, 2023, 2024, 2025, 2026, 'AAA']
    table = []
    for yr in seasons:
        pa = pa_frame_aaa() if yr == 'AAA' else (pa_frame_2026() if yr == 2026 else pa_frame_cache(yr))
        for side, key in (('pit', 'pitcher'), ('bat', 'batter')):
            res = breakeven(pa, key)
            row = {'season': yr, 'side': side}
            for j, s in enumerate(STATS):
                c = cross(res, j)
                row[s] = c if isinstance(c, str) or c is None else round(c)
            table.append(row)
            print(yr, side, {s: row[s] for s in STATS}, flush=True)
            if yr == 'AAA':
                for N in sorted(res):
                    print(f'   N {N:>3} ({res[N][1]} players) D x1000:',
                          ' '.join(f'{s} {1000 * v:+.2f}' for s, v in zip(STATS, res[N][0])))
    t = pd.DataFrame(table)
    print('\nBreak-even N (PA / batters faced) by season; None = never crosses on the grid')
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()

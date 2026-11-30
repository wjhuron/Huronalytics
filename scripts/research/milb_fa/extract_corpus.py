"""Cut the 2026 MiLB corpus down to the FA-list players' tracked regular-season rows.

AAA and Single-A only (the corpus levels with Hawk-Eye; AA and A+ have none),
game type R, the games FanGraphs counts. Pitchers are taken as the pitcher and
everyone else as the batter, keyed by mlbId through players.csv.gz (19 corpus
names are two players). Read in chunks: this machine has 8 GB.

    python3 scripts/research/milb_fa/extract_corpus.py
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
C = os.path.join(ROOT, 'data', '_milb2026')
D = os.path.join(ROOT, 'data', '_milb_fa')

pit = pd.read_csv(os.path.expanduser('~/Downloads/milb_fa_2026_pitchers.csv'), usecols=['mlbId'])
bat = pd.read_csv(os.path.expanduser('~/Downloads/milb_fa_2026_hitters.csv'), usecols=['mlbId'])
pit_ids, bat_ids = set(pit.mlbId), set(bat.mlbId)
man = pd.read_csv(os.path.join(C, 'manifest.csv'), usecols=['game_pk', 'level', 'gameType'])
man = man[man.level.isin(['AAA', 'Single-A']) & (man.gameType == 'R')]
level = dict(zip(man.game_pk, man.level))
players = pd.read_csv(os.path.join(C, 'players.csv.gz'))
players = players[players.game_pk.isin(level)]
key = {(r.game_pk, r.team, r.name): r.mlbId for r in players.itertuples()}

out = {'pit': [], 'bat': []}
for chunk in pd.read_csv(os.path.join(C, 'milb2026_pitches.csv.gz'), dtype=str,
                         keep_default_na=False, chunksize=100_000):
    pk = chunk.PitchID.str.split('_').str[0].astype(int)
    chunk = chunk[pk.isin(level)]
    pk = pk[chunk.index]
    for side, tcol, ncol, ids in (('pit', 'PTeam', 'Pitcher', pit_ids), ('bat', 'BTeam', 'Batter', bat_ids)):
        mid = pd.Series([key.get(k) for k in zip(pk, chunk[tcol], chunk[ncol])], index=chunk.index)
        sel = mid.isin(ids)
        if sel.any():
            part = chunk[sel].copy()
            part['mlbId'] = mid[sel].astype(int)
            part['_level'] = pk[sel].map(level)
            out[side].append(part)
for side, parts in out.items():
    df = pd.concat(parts, ignore_index=True)
    path = os.path.join(D, f'_corpus_{side}.csv.gz')
    df.to_csv(path + '.tmp', index=False, compression='gzip')
    os.replace(path + '.tmp', path)
    print(side, len(df), 'rows', df.mlbId.nunique(), 'players', df.groupby('_level').size().to_dict())

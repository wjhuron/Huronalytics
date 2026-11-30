"""AAA Command+ and arm angle for the PitcherTargets pitchers, from the 2026 MiLB corpus.

Command+ is pipeline/commandplus.py run unchanged on each pitcher's AAA regular-season pitches
(his own cells, the production cascade), then put on the MLB ruler with the MLB league miss
read back from the shipped leaderboard (lg = 100 * raw / (200 - Command+), constant to 0.01 in
across every MLB row). Corpus pitch tags, not Wally's NEW-tab re-tags. Playoff games are out
(split_aaa_postseason rule), and so are spring, AFL and Single-A.

Arm angle is the mean of the corpus ArmAngle column on those pitches.

    python3 scripts/research/milb_fa/targets_corpus.py
Writes data/_milb_fa/_targets_corpus.json.
"""
import json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline.commandplus import score_misses, is_eligible  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
M = os.path.join(ROOT, 'data', '_milb2026')
COLS = ['PitchID', 'PTeam', 'Pitcher', 'Throws', 'Pitch Type', 'PlateX', 'PlateZ', 'Bats', 'Count',
        'Description', 'Event', 'ArmAngle', 'Extension']


def main():
    ids = set(pd.read_csv(os.path.join(D, '_targets_ids.csv')).mlbId.astype(int))
    pl = pd.read_csv(os.path.join(M, 'players.csv.gz'))
    pl = pl[pl.mlbId.isin(ids)]
    keyset = set(zip(pl.game_pk, pl.team, pl.name))
    idof = {(g, t, n): i for g, t, n, i in zip(pl.game_pk, pl.team, pl.name, pl.mlbId)}
    man = pd.read_csv(os.path.join(M, 'manifest.csv'), usecols=['game_pk', 'level', 'gameType'])
    keep_pk = set(man.game_pk[(man.level == 'AAA') & (man.gameType == 'R')])
    names = set(pl.name)
    parts = []
    for ch in pd.read_csv(os.path.join(M, 'milb2026_pitches.csv.gz'), dtype=str, keep_default_na=False,
                          usecols=COLS, chunksize=100_000):
        ch = ch[ch.Pitcher.isin(names)]
        if not len(ch):
            continue
        pk = ch.PitchID.str.split('_').str[0].astype(int)
        k = list(zip(pk, ch.PTeam, ch.Pitcher))
        m = np.array([(x in keyset) and (x[0] in keep_pk) for x in k])
        ch = ch[m].copy()
        ch['mlbId'] = [idof[x] for x, mm in zip(k, m) if mm]
        parts.append(ch)
    df = pd.concat(parts, ignore_index=True)
    print(f'{len(df)} AAA regular-season pitches for {df.mlbId.nunique()} of {len(ids)} pitchers')

    lb = pd.DataFrame(json.load(open(os.path.join(ROOT, 'data', 'pitcher_leaderboard_rs.json'))))
    c = lb.dropna(subset=['commandPlus', 'commandPlusRaw'])
    lg = (100 * c.commandPlusRaw / (200 - c.commandPlus)).to_numpy()
    if lg.std() > 0.01:
        sys.exit(f'MLB league miss is not one constant (sd {lg.std():.4f}); recheck the leaderboard')
    lg = float(lg.mean())

    recs = df.to_dict('records')
    by = {}
    for r in recs:
        by.setdefault(int(r['mlbId']), []).append(r)
    sc = score_misses({k: [p for p in v if is_eligible(p)] for k, v in by.items()})
    out = {'lgMiss': lg, 'pitchers': {}}
    for mid, v in by.items():
        aa = pd.to_numeric(pd.Series([p['ArmAngle'] for p in v]), errors='coerce')
        ex = pd.to_numeric(pd.Series([p['Extension'] for p in v]), errors='coerce')
        s = sc.get(mid)
        out['pitchers'][str(mid)] = {
            'pitches': len(v), 'cmdN': s['n_pitches'] if s else 0,
            'rawMiss': s['raw_miss'] if s else None,
            'commandPlus': 200 - 100 * s['raw_miss'] / lg if s else None,
            'armAngle': float(aa.mean()) if aa.notna().any() else None, 'armAngleN': int(aa.notna().sum()),
            'extension': float(ex.mean()) if ex.notna().any() else None}
    tmp = os.path.join(D, '_targets_corpus.json.tmp')
    json.dump(out, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(D, '_targets_corpus.json'))
    print(f'lg miss {lg:.3f} in; wrote {len(out["pitchers"])} pitchers')


if __name__ == '__main__':
    main()

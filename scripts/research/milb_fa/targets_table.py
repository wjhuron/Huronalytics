"""One row per PitcherTargets pitcher: 2026 official lines at MLB/AAA/AA (MLB Stats API), and
Stuff+ / Loc+ / Command+ / arm angle / velo on ONE MLB ruler, pitch-weighted across MLB and AAA.

  MLB grades: data/pitcher_leaderboard_rs.json, the combined 2TM.. row when he had one, else his
              single MLB stint (ROC rows are AAA and come from the pool instead).
  AAA grades: data/_milb2026/pitcher_pool_AAA.json, stuffScoreMLB / locPlusMLB (the MLB-ruler
              twins), and data/_milb_fa/_targets_corpus.json for Command+ and arm angle.
  AA:         official box line only; the corpus tracks no AA games.

    python3 scripts/research/milb_fa/targets_table.py
Writes data/_milb_fa/_targets_table.csv.
"""
import json, os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline.utils import AAA_TEAMS, is_combined_team  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
AGE_DATE = pd.Timestamp('2027-07-01')   # baseball age for the 2027 season


def tot(lines):
    """The official line for a level: the API's total row when he played for two clubs."""
    if not lines:
        return None
    t = [x for x in lines if x['team'] is None]
    return t[0] if t else lines[0]


def wavg(vals, wts):
    v = [(a, w) for a, w in zip(vals, wts) if a is not None and not pd.isna(a) and w]
    if not v:
        return np.nan
    return sum(a * w for a, w in v) / sum(w for _, w in v)


def main():
    ids = pd.read_csv(os.path.join(D, '_targets_ids.csv'))
    files = ids.groupby('mlbId').file.apply(lambda s: '; '.join(sorted(s)))
    org = ids.groupby('mlbId').org.first()
    api = json.load(open(os.path.join(D, '_targets_mlbapi.json')))
    pool = json.load(open(os.path.join(ROOT, 'data', '_milb2026', 'pitcher_pool_AAA.json')))['pitchers']
    corp = json.load(open(os.path.join(D, '_targets_corpus.json')))['pitchers']
    lb = pd.DataFrame(json.load(open(os.path.join(ROOT, 'data', 'pitcher_leaderboard_rs.json'))))
    rows = []
    for mid in sorted(ids.mlbId.unique()):
        a = api[str(mid)]
        r = {'mlbId': mid, 'name': a['fullName'], 'org': org[mid], 'hand': a['hand'],
             'age2027': (AGE_DATE - pd.Timestamp(a['birthDate'])).days / 365.25, 'cards': files[mid]}
        G = GS = 0
        for lvl in ('MLB', 'AAA', 'AA'):
            t = tot(a['lines'].get(lvl))
            if t:
                ubb = (t['BB'] or 0) - (t['IBB'] or 0)
                r.update({f'{lvl}_BF': t['BF'], f'{lvl}_IP': t['IP'], f'{lvl}_K': t['K'], f'{lvl}_uBB': ubb,
                          f'{lvl}_ER': t['ER'], f'{lvl}_outs': t['outs'], f'{lvl}_G': t['G'], f'{lvl}_GS': t['GS']})
                G += t['G'] or 0
                GS += t['GS'] or 0
            else:
                r[f'{lvl}_BF'] = 0
        r['G'], r['GS'] = G, GS
        # MLB tracked grades
        mine = lb[(lb.mlbId == mid) & ~lb.team.isin(AAA_TEAMS)]
        comb = mine[mine.team.map(is_combined_team)]
        m = comb.iloc[0] if len(comb) else (mine.iloc[0] if len(mine) == 1 else None)
        if len(mine) > 1 and not len(comb):
            sys.exit(f'{mid}: two MLB stints and no combined row')
        p = pool.get(str(mid))
        c = corp.get(str(mid))
        mp = int(m['count']) if m is not None else 0
        ap = int(p['count']) if p else 0
        r['MLB_pitches'], r['AAA_pitches'] = mp, ap
        r['MLB_Stuff'] = m['stuffScore'] if m is not None else np.nan
        r['MLB_Loc'] = m['locPlus'] if m is not None else np.nan
        r['MLB_Cmd'] = m['commandPlus'] if m is not None else np.nan
        r['MLB_CmdN'] = (m['commandPlusN'] or 0) if m is not None else 0
        r['AAA_Stuff'] = p['stuffScoreMLB'] if p else np.nan
        r['AAA_Loc'] = p['locPlusMLB'] if p else np.nan
        r['AAA_StuffAAA'] = p['stuffScore'] if p else np.nan   # the card's ruler, for reference
        r['AAA_LocAAA'] = p['locPlus'] if p else np.nan
        r['AAA_Cmd'] = c['commandPlus'] if c else np.nan
        r['AAA_CmdN'] = c['cmdN'] if c else 0
        r['Stuff'] = wavg([r['MLB_Stuff'], r['AAA_Stuff']], [mp, ap])
        r['Loc'] = wavg([r['MLB_Loc'], r['AAA_Loc']], [mp, ap])
        r['Cmd'] = wavg([r['MLB_Cmd'], r['AAA_Cmd']], [r['MLB_CmdN'], r['AAA_CmdN']])
        r['armAngle'] = wavg([m['armAngle'] if m is not None else None, c['armAngle'] if c else None], [mp, ap])
        r['extension'] = wavg([m['extension'] if m is not None else None, p['extension'] if p else None], [mp, ap])
        r['fbVelo'] = wavg([m['fbVelo'] if m is not None else None, p['fbVelo'] if p else None], [mp, ap])
        r['swStr'] = wavg([m['swStrPct'] if m is not None else None, p['swStrPct'] if p else None], [mp, ap])
        rows.append(r)
    df = pd.DataFrame(rows)
    for lvl in ('MLB', 'AAA', 'AA'):
        bf = df[f'{lvl}_BF'].replace(0, np.nan)
        df[f'{lvl}_K%'] = df[f'{lvl}_K'] / bf
        df[f'{lvl}_BB%'] = df[f'{lvl}_uBB'] / bf
    bf = sum(df[f'{l}_BF'] for l in ('MLB', 'AAA', 'AA'))
    k = sum(df[f'{l}_K'].fillna(0) for l in ('MLB', 'AAA', 'AA') if f'{l}_K' in df)
    bb = sum(df[f'{l}_uBB'].fillna(0) for l in ('MLB', 'AAA', 'AA') if f'{l}_uBB' in df)
    df['BF'] = bf
    df['K%'], df['BB%'] = k / bf, bb / bf
    df['K-BB%'] = df['K%'] - df['BB%']
    df['pitches'] = df.MLB_pitches + df.AAA_pitches
    df.to_csv(os.path.join(D, '_targets_table.csv'), index=False)
    print(df[['name', 'age2027', 'BF', 'pitches', 'Stuff', 'Loc', 'Cmd', 'K-BB%', 'armAngle', 'fbVelo', 'G', 'GS']]
          .round(3).to_string())


if __name__ == '__main__':
    main()

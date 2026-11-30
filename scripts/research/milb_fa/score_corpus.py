"""Tracked-data atoms for the FA-list players, from data/_milb_fa/_corpus_*.csv.gz.

Pitchers: Stuff+ (the card's scratch scorer, so the local bundle's version and
freshness guards apply; MLB league scales, so the value reads on the MLB
ruler), primary fastball velocity and type, pitch count. Scored in batches of
pitchers, which is exact: build_df's fastball reference is per pitcher.

Hitters: xwOBA per PA (Savant's per-PA value on the PA-ending pitch), EV90 (the
90th percentile exit velocity on balls in play, bunts out), Chase% and
Z-Contact% (bunts are not swings), and the PA count those rest on.

Both are written per player per level, AAA and Single-A separately.

    .venv/bin/python scripts/research/milb_fa/score_corpus.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'cards'))
from cards.milb_corpus import as_sheet_rows  # noqa: E402
from cards import pitcher as CP  # noqa: E402
from pipeline.utils import compute_in_zone, BUNT_BB_TYPES  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
FB = ('FF', 'SI')
SWING = {'Swinging Strike', 'Foul', 'In Play', 'Foul Tip', 'Swinging Strike (Blocked)'}
CONTACT = {'Foul', 'In Play', 'Foul Tip'}


def pitchers():
    df = pd.read_csv(os.path.join(D, '_corpus_pit.csv.gz'), dtype=str, keep_default_na=False)
    # one name per id: a name shared by two listed pitchers gets the id appended
    names = df.groupby('Pitcher').mlbId.nunique()
    dup = set(names[names > 1].index)
    if dup:
        print('shared names, suffixed with the id:', sorted(dup))
        m = df.Pitcher.isin(dup)
        df.loc[m, 'Pitcher'] = df.loc[m, 'Pitcher'] + ' #' + df.loc[m, 'mlbId']
    out = []
    # one level per scoring call, so the name stays the plain sheet name and the
    # bundle's height table (keyed by name) still finds MLB arms
    groups = [(lvl, list(gl.groupby('mlbId'))) for lvl, gl in df.groupby('_level')]
    for lvl, gs in groups:
        for i in range(0, len(gs), 40):
            batch = gs[i:i + 40]
            norm = {}
            for mid, g in batch:
                rows = g.drop(columns=['mlbId', '_level']).to_dict('records')
                norm[g.Pitcher.iloc[0]] = [CP._normalize_scratch_pitch(r) for r in as_sheet_rows(rows)]
            overall, _, _ = CP._scratch_stuff_scores(norm)
            for mid, g in batch:
                v = pd.to_numeric(g['Velocity'], errors='coerce')
                pt = g['Pitch Type']
                fbm = pt.isin(FB)
                prim = pt[fbm].value_counts().idxmax() if fbm.any() else ''
                out.append({'mlbId': int(mid), 'level': lvl, 'pitches': len(g),
                            'stuff': overall.get(g.Pitcher.iloc[0]),
                            'fbType': prim, 'fbVelo': v[pt == prim].mean() if prim else np.nan,
                            'fbMax': v[pt == prim].max() if prim else np.nan})
            print(f'  {lvl} pitchers {min(i + 40, len(gs))}/{len(gs)}')
    return pd.DataFrame(out)


def hitters():
    df = pd.read_csv(os.path.join(D, '_corpus_bat.csv.gz'), dtype=str, keep_default_na=False)
    rows = []
    for (mid, lvl), g in df.groupby(['mlbId', '_level']):
        bunt = g.BBType.isin(BUNT_BB_TYPES) | g.Description.str.contains('Bunt')
        swing = g.Description.isin(SWING) & ~bunt
        inz = pd.Series([compute_in_zone(r) for r in g[['PlateX', 'PlateZ', 'SzTop', 'SzBot']]
                         .replace('', None).to_dict('records')], index=g.index)
        known = inz.notna()
        ooz, iz = known & (inz == 'No'), known & (inz == 'Yes')
        contact = g.Description.isin(CONTACT) & swing
        pa = g.Event != ''
        xw = pd.to_numeric(g.loc[pa, 'xwOBA'], errors='coerce')
        bip = (g.Description == 'In Play') & ~bunt
        ev = pd.to_numeric(g.loc[bip, 'ExitVelo'], errors='coerce').dropna()
        rows.append({'mlbId': int(mid), 'level': lvl, 'trackedPA': int(pa.sum()),
                     'xwOBA': xw.mean() if xw.notna().sum() else np.nan,
                     'xwOBA_n': int(xw.notna().sum()),
                     'EV90': ev.quantile(.9) if len(ev) >= 20 else np.nan, 'BIP': len(ev),
                     'Chase%': (swing & ooz).sum() / ooz.sum() if ooz.sum() else np.nan,
                     'ZContact%': (contact & iz).sum() / (swing & iz).sum() if (swing & iz).sum() else np.nan})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    which = sys.argv[1:] or ['hitters', 'pitchers']
    for name, fn in (('hitters', hitters), ('pitchers', pitchers)):
        if name not in which:
            continue
        res = fn()
        path = os.path.join(D, f'tracked_{name}.csv')
        res.to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
        print(name, len(res), res.describe().round(3).to_string())

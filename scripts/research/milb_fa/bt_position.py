"""Positional test for the MiLB FA screen, on the bt_run replicate frames.

Position shares per player-season: games by position (C 1B 2B 3B SS LF CF RF DH)
over every level, MLB included (bt_fielding_pull.py). Positional value is hWAR's
own: fWAR's table compressed to HWAR_POS_SPREAD (pipeline/hwar.py), per 162 games.

  A. Does position predict the FUTURE BAT beyond the C5 stats? C5 + position
     shares, leave-one-pair-out, horizons 1 and 2.
  B. Does the position STICK? Target = games-weighted positional runs at Y+H.
     Candidates: 'stays' (Y value as is), fitted slope, fitted slope + age.
Same gates as bt_run: base-period gates only, Y+H weight = Y+H games.

    python3 scripts/research/milb_fa/bt_position.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import bt_run as BT  # noqa: E402
from pipeline.hwar import HWAR_POS_ADJ, HWAR_POS_SPREAD  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa', 'backtest')
POS = ['C', '1B', '2B', '3B', 'SS', 'LF', 'CF', 'RF', 'DH']
ADJ = {p: HWAR_POS_SPREAD * v for p, v in HWAR_POS_ADJ.items()}   # the center is a constant; ranks ignore it


def shares(yr):
    rows = []
    for sport in (1, 11, 12, 13, 14):
        rows += json.load(open(os.path.join(D, f'fld_{yr}_{sport}.json')))
    f = pd.DataFrame(rows)
    f = f[f.pos.isin(POS)]
    g = f.pivot_table(index='mlbId', columns='pos', values='g', aggfunc='sum', fill_value=0).reindex(columns=POS, fill_value=0)
    tot = g.sum(axis=1)
    s = g.div(tot, axis=0)
    s['games'] = tot
    s['posRuns'] = sum(s[p] * ADJ[p] for p in POS)
    return s


SH = {y: shares(y) for y in BT.YEARS}


def attach(df, H):
    df = df.copy()
    base = pd.concat([SH[y].assign(pair=y) for y in sorted(df.pair.unique())]).reset_index()
    df = df.merge(base[['mlbId', 'pair', 'games', 'posRuns'] + POS], on=['mlbId', 'pair'], how='left')
    tgt = pd.concat([SH[y + H][['games', 'posRuns']].assign(pair=y) for y in sorted(df.pair.unique())]).reset_index()
    tgt = tgt.rename(columns={'games': 'tgames', 'posRuns': 'TposRuns'})
    df = df.merge(tgt, on=['mlbId', 'pair'], how='left')
    df['OF_corner'] = df.LF + df.RF
    df['age2'] = df.age ** 2
    return df


def lopo(df, cols, tcol, wcol):
    pairs = sorted(df.pair.unique())
    out = pd.Series(np.nan, index=df.index)
    for hp in pairs:
        tr = df[(df.pair != hp)].dropna(subset=cols + [tcol])
        tr = tr[tr[wcol] > 0]
        te = df[df.pair == hp]
        X = np.column_stack([np.ones(len(tr))] + [tr[c] for c in cols])
        sw = np.sqrt(tr[wcol].values)
        beta = np.linalg.lstsq(X * sw[:, None], tr[tcol].values * sw, rcond=None)[0]
        out[te.index] = np.column_stack([np.ones(len(te))] + [te[c] for c in cols]) @ beta
    full = df.dropna(subset=cols + [tcol])
    full = full[full[wcol] > 0]
    X = np.column_stack([np.ones(len(full))] + [full[c] for c in cols])
    sw = np.sqrt(full[wcol].values)
    beta = np.linalg.lstsq(X * sw[:, None], full[tcol].values * sw, rcond=None)[0]
    return out, dict(zip(['const'] + cols, np.round(beta, 3)))


def table(df, preds, tcol, wcol, groups):
    pairs = sorted(df.pair.unique())
    for gname, gf in groups.items():
        m = gf(df) & df[tcol].notna() & (df[wcol] > 0)
        tab = {n: [BT.wcorr(p[m & (df.pair == hp)].values, df.loc[m & (df.pair == hp), tcol].values,
                            df.loc[m & (df.pair == hp), wcol].values) for hp in pairs] for n, p in preds.items()}
        t = pd.DataFrame(tab, index=[str(p) for p in pairs]).T
        t['mean'] = t.mean(axis=1)
        first = t.iloc[0, :-1]
        t['wins_vs_first'] = [(r[:-1] > first).sum() for _, r in t.iterrows()]
        print(f'-- {gname} (n={int(m.sum())})')
        print(t.round(3).to_string())


def main():
    C5 = ['xall_wRC+', 'xall_K%', 'xall_BB%', 'xall_ISO', 'age']
    SHARES = ['C', 'SS', '2B', '3B', 'CF', 'OF_corner']          # 1B and DH are the base
    GROUPS = {'all': lambda d: d.index == d.index, 'AAA': lambda d: d.lvl == 'AAA', 'AA': lambda d: d.lvl == 'AA',
              'FA-like (AAA/AA, 25+)': lambda d: d.lvl.isin(['AAA', 'AA']) & (d.age >= 25)}
    for H in (1, 2):
        df = attach(pd.read_csv(os.path.join(D, f'_bt_bat_h{H}.csv')), H)
        df = df[df.games > 0].reset_index(drop=True)
        print(f'\n######## horizon {H}: {len(df)} hitter player-pairs with fielding games')
        print('A. future bat (T_wRC+) - does position add to C5?')
        tw = df[df.tw > 0]
        base, b0 = lopo(df, C5, 'T_wRC+', 'tw')
        withp, b1 = lopo(df, C5 + SHARES, 'T_wRC+', 'tw')
        withr, b2 = lopo(df, C5 + ['posRuns'], 'T_wRC+', 'tw')
        table(df, {'C5': base, 'C5 + position shares': withp, 'C5 + positional runs': withr}, 'T_wRC+', 'tw', GROUPS)
        print('   coefficients, C5 + shares (wRC+ points vs a 1B/DH):', {k: v for k, v in b1.items() if k in SHARES})
        print('   coefficient, C5 + positional runs:', b2.get('posRuns'))
        print('B. does the position stick? target = positional runs at Y+H (per 162 G, hWAR scale)')
        stays = df['posRuns']
        slope, s1 = lopo(df, ['posRuns'], 'TposRuns', 'tgames')
        slope_age, s2 = lopo(df, ['posRuns', 'age'], 'TposRuns', 'tgames')
        table(df, {'stays (Y value)': stays, 'fitted slope': slope, 'fitted slope + age': slope_age},
              'TposRuns', 'tgames', GROUPS)
        print('   fitted:', s1, ' with age:', s2)
        # how far each primary position drifts: mean Y+H positional runs by Y primary position
        df['prim'] = df[POS].idxmax(axis=1)
        m = df.TposRuns.notna() & (df.tgames > 0)
        drift = df[m].groupby('prim').apply(lambda g: pd.Series({
            'n': len(g), 'Y': np.average(g.posRuns, weights=g.tgames), 'Y+H': np.average(g.TposRuns, weights=g.tgames),
            'still_there': np.average(g.apply(lambda r: SH[int(r.pair) + H].loc[r.mlbId, r.prim]
                                              if r.mlbId in SH[int(r.pair) + H].index else np.nan, axis=1).fillna(0),
                                      weights=g.tgames)}))
        print('   by Y primary position (runs per 162 G; still_there = Y+H games share at that position):')
        print(drift.round(2).to_string())


if __name__ == '__main__':
    main()

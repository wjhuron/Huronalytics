"""Project every 2026 minor leaguer with the backtest winner (bt_run.py, candidate C5).

Fit on ALL replicate pairs of the backtest frames (_bt_{side}_h{1,2}.csv):
  hitters:  T(wRC+)        ~ all-level translated wRC+, K%, BB%, ISO, age; shrink k = 50
  pitchers: T(K-BB%), T(RA9) ~ all-level translated K-BB%, SwStr%, xFIP, GB%, SP flag, age; k = 25
k is the sample-size pseudo-count on the all-level PA / TBF. The k curve is flat:
0-100 for hitters, with the best value inside the grid at 25-50, and 0-50 for
pitchers, with the best value at 25 (see the bt_run logs).
h1 = next season (2027), h2 = two seasons out (2028). Each projection is on the
AAA scale and is ALSO given on the MLB scale by adding the 2026 MLB level offset.
Each projection is ALSO on the scale of the highest minor league level he reached (_LVL, the depth view).
Position players also get positional runs two seasons out (bt_position.py) and a
bat + position value in runs per 650 PA on that scale.
The gates match the backtest: a primary level with 100+ PA / 75+ TBF, and a 2026
season that is mostly minor league.

Writes data/_milb_fa/projections_{bat,pit}.csv for build_targets.py.

    python3 scripts/research/milb_fa/project_2027.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bt_run as BT  # noqa: E402

# bt_position.py, horizon 2, four replicate pairs pooled: Y+2 positional runs on Y's (fit on all pairs)
POS_SLOPE_H2, POS_CONST_H2 = 0.834, -0.546
D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'data', '_milb_fa')
import bt_features as BF  # noqa: E402

# C5 plus the additions that won the bt_history.py replicates (2026-11-06): hitters take the
# prior season (k = 100, flat 50-200), pitchers take age vs level. Hitter training starts at
# the 2022 pair, the first with a prior season in the cache.
# Hitters also take SwStr% and IFFB% (bt_columns.py: 18/20 and 19/20 pairs next season, still ahead
# with the prior in, 2026-11-06).
SPEC = {'bat': (['xall_wRC+', 'xall_K%', 'xall_BB%', 'xall_ISO', 'xall_SwStr%', 'xall_IFFB%', 'age',
                 'ps_wRC+', 'has_wRC+'], ['wRC+'], 50),
        'pit': (['xall_K-BB%', 'xall_SwStr%', 'xall_xFIP', 'xall_GB%', 'isSP', 'age', 'agerel'], ['K-BB%', 'nRA9'], 25)}

for side, (cols, tgts, k) in SPEC.items():
    stats = [c[5:] for c in cols if c.startswith('xall_')]
    data = BT.load(2026, side)
    offs = {s: BT.offsets(data, s)[0] for s in set(stats + tgts)}
    mi = data[data.lvl != 'MLB'].copy()
    mi['_r'] = mi.lvl.map(BT.RANK)
    mlb_w = data[data.lvl == 'MLB'].set_index('mlbId').w
    rows = []
    for mid, g in mi.groupby('mlbId'):
        ok = g[g.w >= BT.MIN[side]]
        mlb_primary = mlb_w.get(mid, 0) > g.w.sum()
        if ok.empty or mlb_primary:
            rows.append({'mlbId': mid, 'projNote': 'MLB-primary 2026, not projected' if mlb_primary
                         else f'under {BT.MIN[side]} {"PA" if side == "bat" else "TBF"} at every level, not projected'})
            continue
        p = ok.sort_values('_r').iloc[0]
        # cohort level: the HIGHEST minor league level he reached (per Wally 2026-11-06:
        # a 26-year-old with a good A line and AAA time is an AAA-depth question, not an A one)
        top = g[g.w > 0].sort_values('_r').iloc[0].lvl
        rec = {'mlbId': mid, 'primLvl': p.lvl, 'maxLvl': top, 'age': p.Age, 'nAll': g.w.sum(), 'projNote': ''}
        if side == 'pit':
            tot = g[['G', 'GS']].sum()
            rec['isSP'] = float(bool(tot.G) and tot.GS / tot.G >= BT.SP_GS_SHARE)
        for s in stats:
            gg = g[g[s].notna()]
            rec['xall_' + s] = np.average(gg[s] - gg.lvl.map(offs[s]), weights=gg.w) if len(gg) else np.nan
        rows.append(rec)
    feat = pd.DataFrame(rows)
    proj = feat[feat.projNote == ''].copy()
    if side == 'pit':
        proj['isSP'] = proj['isSP'].astype(float)
    proj['pair'] = 2026
    proj['lvl'] = proj['primLvl']
    if side == 'pit':
        proj = BF.add_agerel(proj, {2026: data})
    stats_all = [c[5:] for c in cols if c.startswith('xall_')]
    proj = BF.add_xallm(proj, stats_all, {2026: data})
    base_proj = proj.copy()
    for h in (1, 2):
        fr = pd.read_csv(os.path.join(D, 'backtest', f'_bt_{side}_h{h}.csv'))
        fr['age2'] = fr.age ** 2
        if side == 'pit':
            fr['isSP'] = (fr.role == 'SP').astype(float)
            fr = BF.add_agerel(fr, {y: BT.load(y, side) for y in sorted(fr.pair.unique())})
        else:
            fr = fr[fr.pair >= 2022]
            fr, mu = BF.add_prev(fr, {y: BT.load(y - 1, side) for y in sorted(fr.pair.unique())})
            # the 2026 rows fill a missing prior with the TRAINING mean, so has_ means the same thing
            new, _ = BF.add_prev(base_proj, {2026: BT.load(2025, side)}, mu=mu)
            for c in ('prev_wRC+', 'prevN_wRC+', 'ps_wRC+', 'has_wRC+'):
                proj[c] = new[c].values
        fr = BF.add_xallm(fr, stats_all, {y: BT.load(y, side) for y in sorted(fr.pair.unique())})
        mcols = [c.replace('xall_', 'xallm_') for c in cols]
        for t in tgts:
            tr = fr[(fr.tw > 0) & fr['T_' + t].notna()].dropna(subset=cols + mcols)
            good = proj.dropna(subset=cols)
            pred, beta = BT.fit_predict(tr, good, cols, t, k=k, nkey='nAll')
            # players with 2026 MLB time: the model whose inputs include the MLB line
            gm = good[(good.mlbN > 0)].dropna(subset=mcols)
            if len(gm):
                pm, _ = BT.fit_predict(tr, gm, mcols, t, k=k, nkey='nAll')
                pred = pd.Series(pred, index=good.index)
                pred[gm.index] = pm
                pred = pred.values
            name = {'wRC+': 'wRC+', 'K-BB%': 'K-BB%', 'nRA9': 'RA9'}[t]
            sign = -1 if t == 'nRA9' else 1
            proj.loc[good.index, f'proj{h}_{name}_AAA'] = sign * pred
            proj.loc[good.index, f'proj{h}_{name}_MLB'] = sign * (pred + offs[t]['MLB'])
            # on his OWN primary level's scale (depth view): AAA-scale value plus that level's offset
            proj.loc[good.index, f'proj{h}_{name}_LVL'] = sign * (pred + good.maxLvl.map(offs[t]).values)
            print(side, f'h{h}', name, 'n train', len(tr), 'beta', dict(zip(['const'] + cols, np.round(beta, 4))))
            if side == 'bat':
                # 2026-only twin (the same model without the prior season), so a breakout stays visible beside
                # the blend; fit on every pair, as shipped before the prior was added
                c5 = [c for c in cols if not c.startswith(('ps_', 'has_'))]
                fr0 = pd.read_csv(os.path.join(D, 'backtest', f'_bt_{side}_h{h}.csv'))
                tr0 = fr0[(fr0.tw > 0) & fr0['T_' + t].notna()].dropna(subset=c5)
                g0 = proj.dropna(subset=c5)
                p0, _ = BT.fit_predict(tr0, g0, c5, t, k=k, nkey='nAll')
                proj.loc[g0.index, f'proj{h}_{name}_LVL_2026only'] = p0 + g0.maxLvl.map(offs[t]).values
    if side == 'bat':
        # positional value two seasons out (bt_position.py): hWAR's compressed fWAR table on 2026
        # games by position, carried forward with the measured persistence slope; bat runs from
        # the level-scale wRC+ at the 2026 MLB runs per PA, over a 650-PA season
        import bt_position as BP
        sh = BP.SH[2026]
        proj['posRuns26'] = proj.mlbId.map(sh['posRuns'])
        proj['posPrimary'] = proj.mlbId.map(sh[BP.POS].idxmax(axis=1))
        proj['proj2_posRuns'] = POS_SLOPE_H2 * proj['posRuns26'] + POS_CONST_H2
        mlb = data[data.lvl == 'MLB']
        r_pa = pd.to_numeric(mlb['R'], errors='coerce').sum() / mlb.w.sum()
        proj['proj2_batRuns_LVL'] = (proj['proj2_wRC+_LVL'] - 100) / 100 * r_pa * 650
        proj['proj2_value_LVL'] = proj['proj2_batRuns_LVL'] + proj['proj2_posRuns'].fillna(POS_CONST_H2)
        print(f'MLB 2026 runs per PA {r_pa:.4f}: one wRC+ point = {r_pa * 6.5:.2f} runs per 650 PA')
    out = pd.concat([proj, feat[feat.projNote != '']], ignore_index=True)
    out.to_csv(os.path.join(D, f'projections_{side}.csv'), index=False)
    print(side, len(proj), 'projected,', (feat.projNote != '').sum(), 'not; MLB offsets',
          {t: round(offs[t]['MLB'], 3) for t in tgts})

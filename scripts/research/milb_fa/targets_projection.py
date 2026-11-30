"""2027 projection for the PitcherTargets pitchers (per Wally 2026-11-17: "Add MLB flag + hpERA (RP)").

Model = the shipped FA projection (rank_backtest SHIP inputs, bt_run.fit_predict, K = 25) plus the
two additions the screens supported (proj_feature_screen.py, rank_hpera.py):
  * anyMLB (MLB time in the base season), for every pitcher: +.004 within-role r, SE .0016, 5/5
    pairs; it also removes most of the measured over-projection of arms with no MLB time.
  * AAA hpERA, for RELIEVERS only: +.023 r, 3/3 pairs (starters gained nothing).
Starters: SHIP + anyMLB, fit on all five pairs 2021-2025. Relievers: SHIP + anyMLB + hpERA, fit on the
three Hawk-Eye pairs 2023-2025; a reliever with no AAA hpERA gets the starter-style model, flagged.
Fits use every pair (nothing held out: this is the live forecast).

Output: projected 2027 RA9 on the AAA scale (the target's scale), lower is better, and an
MLB-equivalent column = AAA RA9 minus the 2026 MLB level offset of nRA9 (a level shift only).

2026 AAA hpERA comes from the full-season AAA pitcher pool (data/_milb2026/pitcher_pool_AAA.json,
corpus regular season), NOT the battery: the 2026 AAA Statcast cache stops 2026-08-19. Same
production formula and shrinks as hpera_aaa_build.py, z-scored in the 2026 AAA pool (125+ BF);
Stuff+ = target-clean s_r 2026, loc = -Loc+ (MLB ruler, affine in raw loc within a season),
xRV = -xRv100 (the pool's is pitcher-positive), izWhiff% and GB% as stored.

MLB-primary arms (more 2026 MLB BF than minor league BF) sit outside the fit's training shape
(minor-league-primary seasons); they are projected on their MLB-inclusive inputs and flagged.
    python3 -W ignore scripts/research/milb_fa/targets_projection.py
Writes data/_milb_fa/_targets_projection.csv.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bt_run as BT  # noqa: E402
import rank_backtest as RB  # noqa: E402
import proj_feature_screen as S  # noqa: E402
import hpera_aaa_build as H  # noqa: E402

D = os.path.join(BT.ROOT, 'data', '_milb_fa')
Y = 2026


def hpera_2026():
    p = json.load(open(os.path.join(BT.ROOT, 'data', '_milb2026', 'pitcher_pool_AAA.json')))['pitchers']
    clean = json.load(open(os.path.join(D, '_rank_stuff_clean.json')))[str(Y)]
    f = pd.DataFrame([{'pid': k, 'stuff': clean.get(k, {}).get('s_r'), 'loc_': -float(v['locPlusMLB'])
                       if v.get('locPlusMLB') is not None else np.nan,
                       'k': v.get('kPct'), 'pa': v.get('pa') or 0, 'izwh': v.get('izWhiffPct'),
                       'n': v.get('count') or 0, 'gb': v.get('gbPct'), 'bip': v.get('nBip') or 0,
                       'xrv': -v['xRv100'] if v.get('xRv100') is not None else np.nan, 'xn': v.get('count') or 0,
                       'lhp': {'L': 1.0, 'R': 0.0}.get(v.get('throws'))} for k, v in p.items()])
    f = f.astype({c: float for c in ('stuff', 'loc_', 'k', 'izwh', 'gb', 'xrv', 'lhp')})
    pool = (f.pa >= 125) & f[['stuff', 'loc_', 'k', 'izwh', 'gb', 'xrv', 'lhp']].notna().all(axis=1)
    tot, _ = H.score(f, pool, H.CH)
    hp = 4.0 + tot
    print(f'2026 AAA hpERA: {hp.notna().sum()} of {len(f)} scored, pool {pool.sum()}, sd on pool {hp[pool].std():.3f}')
    return dict(zip(f.pid.astype(int), -hp))      # higher is better, as the backtest read it


def base_rows(ids):
    """2026 base rows shaped like bt_run.build's, for these ids only (no target)."""
    stats = RB.STATS + ['nRA9']
    data = {y: BT.load(y, 'pit') for y in (Y,)}
    base = data[Y]
    offs = {s: BT.offsets(base, s)[0] for s in stats}
    mi = base[base.lvl != 'MLB'].copy()
    mi['_r'] = mi.lvl.map(BT.RANK)
    mlb = base[base.lvl == 'MLB'].groupby('mlbId').w.sum()
    rows = []
    for mid in ids:
        g = mi[mi.mlbId == mid]
        rec = {'pair': Y, 'mlbId': mid}
        ok = g[g.w >= BT.MIN['pit']]
        p = ok.sort_values('_r').iloc[0] if len(ok) else (g.sort_values('_r').iloc[0] if len(g) else None)
        allg = base[base.mlbId == mid]
        tot = allg[['G', 'GS']].sum()
        rec['role'] = 'SP' if tot.G and tot.GS / tot.G >= BT.SP_GS_SHARE else 'RP'
        rec['nAll'] = float(g.w.sum())
        rec['mlbPrimary'] = bool(mlb.get(mid, 0) > g.w.sum())
        rec['lvl'] = p.lvl if p is not None else 'MLB'
        rec['age'] = float(allg.Age.dropna().iloc[0]) if allg.Age.notna().any() else np.nan
        rec['n'] = float(p.w) if p is not None else 0.0
        for s in stats:
            gg = g[g[s].notna()]
            rec['xall_' + s] = (np.average(gg[s] - gg.lvl.map(offs[s]), weights=gg.w) if len(gg) else np.nan)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df = S.BF.add_xallm(df, stats, data)
    df = S.BF.add_agerel(df, data)
    # MLB-only arms: no minor-league inputs and no level age; use the MLB-inclusive line, AAA age.
    aaa_age = base[(base.lvl == 'AAA') & base.Age.notna()]
    aaa_mean = np.average(aaa_age.Age, weights=aaa_age.w)
    for s in stats:
        m = df['xall_' + s].isna()
        df.loc[m, 'xall_' + s] = df.loc[m, 'xallm_' + s]
    df.loc[df.agerel.isna(), 'agerel'] = df.age - aaa_mean
    df['isSP'] = (df.role == 'SP').astype(float)
    df['anyMLB'] = (df.mlbN > 0).astype(float)
    return df, -offs['nRA9']['MLB']


def main():
    ids = sorted(pd.read_csv(os.path.join(D, '_targets_ids.csv')).mlbId.unique())
    te, mlb_off = base_rows(ids)
    hp = hpera_2026()
    te['t_hpERA'] = te.mlbId.map(hp)
    fr = S.frame()
    train = fr[fr.tw > 0]
    cols_a = RB.SHIP + ['anyMLB']
    cols_r = cols_a + ['t_hpERA']
    te['projA'] = RB.predict(train, te, cols_a, 'nRA9')
    tr3 = train[train.pair.isin([2023, 2024, 2025])].dropna(subset=['t_hpERA'])
    rp = te[(te.role == 'RP') & te.t_hpERA.notna()]
    te['projR'] = np.nan
    if len(rp):
        te.loc[rp.index, 'projR'] = RB.predict(tr3, rp, cols_r, 'nRA9')
    te['model'] = np.where(te.projR.notna(), 'RP: SHIP + MLB flag + hpERA',
                           np.where(te.role == 'SP', 'SP: SHIP + MLB flag', 'RP, no AAA hpERA: SHIP + MLB flag'))
    te['projRA9_AAA'] = -te.projR.fillna(te.projA)
    te['projRA9_MLBeq'] = te.projRA9_AAA + mlb_off
    te['hpERA_AAA2026'] = -te.t_hpERA           # back to ERA direction, AAA-pool anchor 4.0
    # Confidence flags (rank_sample_check.py measured MLB-time projections about twice too spread,
    # slope .47-.49; this fit never trained on MLB-primary seasons). Small = under 100 AA+ BF, the
    # archetype sample line (K-BB% break-even).
    aaplus = te.nAll.where(te.lvl != 'AA', te.nAll)  # minors BF here include AA
    tb = te.nAll + te.mlbN
    te['confidence'] = np.where(te.mlbPrimary, 'Low: MLB-primary, outside the fit range (read gaps at about half size)',
                        np.where(tb < 100, 'Low: under 100 BF', 'Normal'))
    out = te[['mlbId', 'role', 'lvl', 'mlbPrimary', 'anyMLB', 'nAll', 'mlbN', 'hpERA_AAA2026', 'model',
              'projRA9_AAA', 'projRA9_MLBeq', 'confidence']].sort_values('projRA9_AAA')
    out.to_csv(os.path.join(D, '_targets_projection.csv'), index=False)
    names = json.load(open(os.path.join(D, '_targets_mlbapi.json')))
    out['name'] = out.mlbId.map(lambda m: names[str(m)]['fullName'])
    print(f'MLB-equivalent offset +{mlb_off:.2f} runs/9')
    print(out[['name', 'role', 'lvl', 'mlbPrimary', 'nAll', 'mlbN', 'hpERA_AAA2026', 'projRA9_AAA', 'projRA9_MLBeq', 'model']]
          .round(2).to_string(index=False))


if __name__ == '__main__':
    main()

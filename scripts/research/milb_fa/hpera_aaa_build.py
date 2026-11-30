"""AAA hpERA by pitcher-season, 2023-2025 bases, for the FA-ranking backtest (2026-11-17, per
Wally: "is hpERA not an option?" -> "backtest first").

The formula is pipeline/eraplus.py's hpERA, unchanged: W_PH weights, W_LHP, the measured shrink
constants (N0_K, N0_IZWH, N0_GB, N0_XRV, IZSW_PER_PITCH), each channel z-scored against a pool of
30+ IP arms. Differences from production, all forced by the level, the same framing as the AAA
Pitcher+ test (pplus_aaa_build.py):
  * The pool is the AAA season itself. Production scores ROC rows against the MLB pool; the
    backtest ranks pitchers within a pair, where the anchor only moves a constant (the channel
    SDs do differ by level, so a second variant z-scores against the 2026 MLB pool SDs).
  * No park channel: no minor-league park factors exist (ROC scores neutral in production).
  * No gs channel: W_PH['gs'] is -0.022 and the objective demeans by role anyway.
  * Stuff+ is the target-clean AAA grade (_rank_stuff_clean.json 's_r'). Loc+ raw and xRV/100
    come from data/_aaa_battery.json (aaa_battery_build.py); xRV there is batter-positive, as
    production's xrv channel is. izWhiff% = 1 - in-zone contact%. Hand from the AAA Statcast cache.
  * The pool is 125+ batters faced (about 30 IP; the battery carries PA, not outs).

`--validate` runs the same scoring code on the 2026 MLB leaderboard against the MLB pool and
compares with the shipped hpERA, so the replication is checked before the backtest reads it.

Writes data/_milb_fa/_hpera/aaa_hpera{,_mlbsd}.json in the aaa_stuff_pass format
{'AAA': {season: {pid: {v, n}}}}, v = -hpERA (higher is better, the backtest's direction).
    python3 scripts/research/milb_fa/hpera_aaa_build.py --validate
    python3 scripts/research/milb_fa/hpera_aaa_build.py
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
from pipeline import eraplus as E  # noqa: E402
from pipeline.utils import AAA_TEAMS, is_combined_team  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
OUTD = os.path.join(D, '_hpera')
SEASONS = ('2023', '2024', '2025')
CH = ('stuff', 'loc', 'k', 'izwh', 'xrv', 'gb')


def channels(f, lg):
    """f columns: stuff, loc, k, pa, izwh, n, gb, bip, xrv, xn. ERA direction, production shrinks."""
    c = pd.DataFrame(index=f.index)
    c['stuff'] = -f.stuff
    c['loc'] = f.loc_
    c['k'] = -((f.k * f.pa + E.N0_K * lg['k']) / (f.pa + E.N0_K))
    izsw = f.n * E.IZSW_PER_PITCH
    c['izwh'] = -((f.izwh * izsw + E.N0_IZWH * lg['izwh']) / (izsw + E.N0_IZWH))
    c['gb'] = -((f.gb * f.bip + E.N0_GB * lg['gb']) / (f.bip + E.N0_GB))
    c['xrv'] = (f.xrv * f.xn + E.N0_XRV * lg['xrv']) / (f.xn + E.N0_XRV)
    c['park'] = f.park if 'park' in f else np.nan
    return c


def league(p):
    w = lambda col, wt: np.nansum(p[col] * p[wt]) / p.loc[p[col].notna(), wt].sum()
    return {'k': w('k', 'pa'), 'izwh': w('izwh', 'n'), 'gb': w('gb', 'bip'), 'xrv': w('xrv', 'xn')}


def score(f, pool_mask, chans=CH, sd_from=None):
    lg = league(f[pool_mask])
    c = channels(f, lg)
    ref = c[pool_mask] if sd_from is None else sd_from
    tot = pd.Series(0.0, index=f.index)
    for ch in chans:
        m, sd = ref[ch].mean(), ref[ch].std(ddof=0)
        tot += E.W_PH[ch] * (c[ch] - m) / sd
    lh = f.lhp[pool_mask].mean()
    tot += E.W_LHP * (f.lhp - lh)
    return tot, c


def validate():
    lb = pd.DataFrame(json.load(open(os.path.join(ROOT, 'data', 'pitcher_leaderboard_rs.json'))))
    lb = lb[~lb.team.isin(AAA_TEAMS)].copy()
    park = E._load_park(2026)
    f = pd.DataFrame({'stuff': lb.stuffScore, 'loc_': lb.locPlusRaw, 'k': lb.kPct, 'pa': lb.pa,
                      'izwh': lb.izWhiffPct, 'n': lb['count'], 'gb': lb.gbPct, 'bip': lb.nBip,
                      'xrv': lb.xRv100, 'xn': lb['count'], 'lhp': (lb.throws == 'L').astype(float),
                      'park': lb.team.map(lambda t: park.get(t, 100.0) / 100.0),
                      'gs': lb.gs / lb.g}, index=lb.index)
    outs = lb.ip.map(E._ip_outs)
    pool = (~lb.team.map(is_combined_team)) & (outs >= E.POOL_MIN_OUTS) & lb.era.notna()
    anchor = lb.era[pool].mean()
    for sign in (1, -1):
        g = f.assign(xrv=sign * f.xrv)
        tot, c = score(g, pool, CH)
        for ch in ('park', 'gs'):
            cc = c['park'] if ch == 'park' else g.gs
            tot += E.W_PH[ch] * (cc - cc[pool].mean()) / cc[pool].std(ddof=0)
        hp = anchor + tot
        ok = hp.notna() & lb.hpERA.notna() & ~lb.team.map(is_combined_team)
        d = (hp - lb.hpERA)[ok]
        print(f'xrv sign {sign:+d}: n {ok.sum()}, r {hp[ok].corr(lb.hpERA[ok]):.4f}, '
              f'mean diff {d.mean():+.3f}, |diff| median {d.abs().median():.3f}, 95th {d.abs().quantile(.95):.3f}')
        tot6, _ = score(g, pool, CH)
        print(f'   without park and gs: r with shipped {(anchor + tot6)[ok].corr(lb.hpERA[ok]):.4f}')


def build():
    bat = json.load(open(os.path.join(ROOT, 'data', '_aaa_battery.json')))
    stuff = json.load(open(os.path.join(D, '_rank_stuff_clean.json')))
    # 2026 MLB pool channel SDs, for the second variant
    lb = pd.DataFrame(json.load(open(os.path.join(ROOT, 'data', 'pitcher_leaderboard_rs.json'))))
    lb = lb[~lb.team.isin(AAA_TEAMS) & ~lb.team.map(is_combined_team)]
    lb = lb[(lb.ip.map(E._ip_outs) >= E.POOL_MIN_OUTS) & lb.era.notna()]
    fm = pd.DataFrame({'stuff': lb.stuffScore, 'loc_': lb.locPlusRaw, 'k': lb.kPct, 'pa': lb.pa,
                       'izwh': lb.izWhiffPct, 'n': lb['count'], 'gb': lb.gbPct, 'bip': lb.nBip,
                       'xrv': -lb.xRv100, 'xn': lb['count']})   # leaderboard xRv100 is pitcher-positive
    mlb_c = channels(fm, league(fm.assign()))
    os.makedirs(OUTD, exist_ok=True)
    outs = {'aaa_hpera.json': {'AAA': {}}, 'aaa_hpera_mlbsd.json': {'AAA': {}}}
    for y in SEASONS:
        hand = pd.read_pickle(os.path.join(ROOT, 'data', f'_aaa_statcast{y}_cache.pkl'))[['pitcher', 'p_throws']]
        hand = hand.dropna().drop_duplicates('pitcher')
        hand = dict(zip(pd.to_numeric(hand.pitcher).astype(int).astype(str), hand.p_throws))
        rows = []
        for pid, e in bat[y].items():
            b = e['battery']
            zc = b.get('zcon_pct')
            rows.append({'pid': pid, 'stuff': stuff.get(y, {}).get(pid, {}).get('s_r'),
                         'loc_': e.get('loc', {}).get('v'), 'k': b.get('k_pct'), 'pa': b.get('pa') or 0,
                         'izwh': None if zc is None else 1 - zc, 'n': b.get('pitches') or 0,
                         'gb': b.get('gb_pct'), 'bip': b.get('bip') or 0,
                         'xrv': e.get('xrv', {}).get('v'), 'xn': e.get('xrv', {}).get('n') or 0,
                         'lhp': {'L': 1.0, 'R': 0.0}.get(hand.get(pid))})
        f = pd.DataFrame(rows).astype({c: float for c in ('stuff', 'loc_', 'k', 'izwh', 'gb', 'xrv', 'lhp')})
        pool = (f.pa >= 125) & f[['stuff', 'loc_', 'k', 'izwh', 'gb', 'xrv', 'lhp']].notna().all(axis=1)
        for name, sd in (('aaa_hpera.json', None), ('aaa_hpera_mlbsd.json', mlb_c)):
            tot, c = score(f, pool, CH, sd_from=sd)
            hp = 4.0 + tot                      # anchor is a constant within a pair
            ok = hp.notna()
            q = f[pool & ok]
            print(f'{y} {name}: {len(f)} pitchers, {ok.sum()} scored, pool {pool.sum()}; '
                  f'sd of hpERA on pool {hp[pool].std():.3f}; r with K% {(-hp[pool]).corr(q.k):+.2f}, '
                  f'with Stuff+ {(-hp[pool]).corr(q.stuff):+.2f}')
            outs[name]['AAA'][y] = {p: {'v': float(-v), 'n': int(n)} for p, v, n in zip(f.pid[ok], hp[ok], f.n[ok])}
    for name, o in outs.items():
        tmp = os.path.join(OUTD, name + '.tmp')
        json.dump(o, open(tmp, 'w'))
        os.replace(tmp, os.path.join(OUTD, name))
        print('wrote', os.path.join(OUTD, name))


if __name__ == '__main__':
    validate() if '--validate' in sys.argv else build()

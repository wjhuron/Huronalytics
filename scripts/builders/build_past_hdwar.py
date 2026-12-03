"""build_past_hdwar.py: write data/past_pitcher_hdwar_rs.json, hdWAR of MLB pitchers for past seasons.

The site and the leaderboard hold the live season only. The pitcher card reads this file for an MLB card that
covers a pitcher's whole regular season of an earlier year (cards/pitcher.py, _past_hdwar).

Method: the hdWAR of pipeline/eraplus.py (its docstring), on each season's OWN league: hdERA anchor, pool mean and
SD of shrunk xwOBA against, shrink target, RA9, runs per win, replacement pin and the recentering shift. The
constants of that method (DH_B, N0_XW, WAR_*) are imported, never copied.
  xwOBA against  Savant's batted-ball values (data/_statcast{Y}_cache.pkl, bunts and unpriced balls out, as
                 pipeline/compute.py does) plus strikeouts (0), unintentional walks and HBP at the FanGraphs
                 season weights below
  line           MLB Stats API season line (data/_proj/lines_pitching_{Y}.json, pull_season_lines.py)
  park           Savant runs factor of the LAST club (data/park_factors.json), as a combined row does
One row per pitcher-season, so a traded pitcher reads his season total. Percentile: 1.25 batters faced per team game,
starters against starters and relievers against relievers (GS/G rule of the site).

--check scores 2026 by the same code from the pitch pickle and compares it with the shipped hWAR.
Usage: .venv/bin/python scripts/builders/build_past_hdwar.py [--check]      (the caches need the .venv pandas)
"""
import argparse
import gc
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pipeline import eraplus as E
from pipeline.utils import (AAA_TEAMS, BUNT_BB_TYPES, MLB_TEAMS, PCTL_BF_PER_GAME_MLB, SP_GS_RATIO,
                            is_combined_team, safe_float)

OUT = os.path.join(ROOT, 'data', 'past_pitcher_hdwar_rs.json')
SEASONS = (2021, 2022, 2023, 2024, 2025)
# FanGraphs Guts (wBB, wHBP), the export of 2026-12-03.
GUTS = {2021: (.691717, .721932), 2022: (.688744, .720213), 2023: (.695903, .726005),
        2024: (.689131, .720192), 2025: (.691497, .722289), 2026: (.698223, .729169)}
TEAM_GAMES = 162


def bip_from_cache(y):
    d = pd.read_pickle(os.path.join(ROOT, 'data', f'_statcast{y}_cache.pkl'))
    d = d[(d['game_type'] == 'R') & d['bb_type'].notna()]
    ev = d['events'].astype(str); bb = d['bb_type'].astype(str)
    est = pd.to_numeric(d['estimated_woba_using_speedangle'], errors='coerce').to_numpy(dtype='float64', na_value=np.nan)
    ok = np.isfinite(est) & ~bb.isin(BUNT_BB_TYPES).to_numpy() & ~ev.str.contains('sac_bunt|catcher_interf').to_numpy()
    pid = pd.to_numeric(d['pitcher']).to_numpy(dtype='int64')
    return pd.DataFrame({'p': pid[ok], 'v': est[ok]}).groupby('p')['v'].agg(['sum', 'size'])


def bip_from_pickle(ids):
    """2026 only (--check): the pitch pickle, keyed by the leaderboard's (pitcher, team) -> mlbId."""
    s = {}
    for p in pickle.load(open(os.path.join(ROOT, 'data', 'all_pitches_rs_cache.pkl'), 'rb')):
        pid = ids.get((p.get('Pitcher'), p.get('PTeam')))
        if pid is None or not p.get('BBType') or not p.get('Event') or p['BBType'] in BUNT_BB_TYPES:
            continue
        v = safe_float(p.get('xwOBA'))
        if v is not None and 'Sac Bunt' not in str(p['Event']):
            a = s.setdefault(pid, [0.0, 0]); a[0] += v; a[1] += 1
    return pd.DataFrame.from_dict(s, orient='index', columns=['sum', 'size'])


def score(y, bip):
    lines = [r for r in json.load(open(os.path.join(ROOT, 'data', '_proj', f'lines_pitching_{y}.json')))
             if r.get('outs') and r.get('battersFaced')]
    from pipeline.utils import TEAM_ABBREV_TO_ID
    byid = {str(TEAM_ABBREV_TO_ID[t]): pf for t, pf in E._load_park(y).items()}
    wbb, whbp = GUTS[y]
    rows = []
    for r in lines:
        bs, bn = (bip.loc[r['id']] if r['id'] in bip.index else (0.0, 0))
        ubb = r['baseOnBalls'] - r['intentionalWalks']
        n = bn + r['strikeOuts'] + ubb + r['hitBatsmen']
        if n <= 0:
            continue
        if str(r['team']) not in byid:
            raise SystemExit(f"{y}: no park factor for club {r['team']} ({r['name']}); run scripts/builders/park_factors_pull.py")
        rows.append(dict(id=r['id'], name=r['name'], outs=r['outs'], g=r['gamesPitched'], gs=r['gamesStarted'],
                         pa=r['battersFaced'], era=27.0 * r['earnedRuns'] / r['outs'],
                         xw=(bs + wbb * ubb + whbp * r['hitBatsmen']) / n, park=byid[str(r['team'])] / 100.0))
    q = pd.DataFrame(rows)
    ip9_all = sum(r['outs'] for r in lines) / 27.0
    ra9 = sum(r['runs'] for r in lines) / ip9_all
    era = sum(r['earnedRuns'] for r in lines) / ip9_all
    pool = q['outs'] >= E.POOL_MIN_OUTS
    lg = np.average(q.xw[pool], weights=q.pa[pool])
    sh = (q.xw * q.pa + E.N0_XW * lg) / (q.pa + E.N0_XW)
    m, sd, anchor = sh[pool].mean(), sh[pool].std(ddof=0), q.era[pool].mean()
    q['hdERA'] = anchor + E.DH_B * (sh - m) / sd
    rate = q.hdERA + (ra9 - era) - E.WAR_PARK_PASS * ((q.park + 1) / 2 - 1) * ra9
    shift = ra9 - np.average(rate, weights=q.outs)
    rate = rate + shift
    rpw = 4 * ra9 / (2 * ra9) ** E.WAR_PYTH_EXP
    ip9, s = q.outs / 27.0, q.gs / q.g
    target = (1 - E.WAR_POOL_SHARE_HITTERS) * E.WAR_POOL          # a full 2,430-game season
    sp = (target + (E.WAR_ROLE_GAP / rpw) * ((1 - s) * ip9).sum()) / ip9.sum()
    if not E.WAR_REPL_SP_BAND[0] <= sp <= E.WAR_REPL_SP_BAND[1]:
        raise SystemExit(f'{y}: solved starter bar {sp:.4f} is outside {E.WAR_REPL_SP_BAND}; nothing written')
    rp = sp - E.WAR_ROLE_GAP / rpw
    q['hWAR'] = E.WAR_RAA_SCALE * (ra9 - rate) * ip9 / rpw + (rp + (sp - rp) * s) * ip9
    q['sp'] = s > SP_GS_RATIO
    qual = q.pa >= PCTL_BF_PER_GAME_MLB * TEAM_GAMES
    q['hWAR_pctl'] = 0
    for role in (True, False):
        pv = np.sort(q.hWAR[qual & (q.sp == role)].round(2).to_numpy())
        v = q.hWAR[q.sp == role].round(2).to_numpy()
        lo, hi = np.searchsorted(pv, v, 'left'), np.searchsorted(pv, v, 'right')
        q.loc[q.sp == role, 'hWAR_pctl'] = np.clip(np.round(100 * (lo + .5 * (hi - lo)) / len(pv)), 1, 100).astype(int)
    info = dict(anchor=round(anchor, 3), xwMean=round(m, 5), xwSd=round(sd, 5), lgXw=round(lg, 5), lgRA9=round(ra9, 4),
                lgERA=round(era, 4), rpw=round(rpw, 4), replSp=round(sp, 4), shift=round(shift, 4),
                n=len(q), poolSp=int((qual & q.sp).sum()), poolRp=int((qual & ~q.sp).sum()))
    print(y, info, f'sum {q.hWAR.sum():.1f}', flush=True)
    return q, info


def check():
    lb = json.load(open(os.path.join(ROOT, 'data', 'pitcher_leaderboard_rs.json')))
    mlb = [r for r in lb if r.get('team') not in AAA_TEAMS and r.get('mlbId')]
    q, _ = score(2026, bip_from_pickle({(r['pitcher'], r['team']): r['mlbId'] for r in mlb if not is_combined_team(r['team'])}))
    ship = {}
    for r in sorted(mlb, key=lambda r: is_combined_team(r['team'])):     # a combined row wins over the stints
        ship[r['mlbId']] = r
    j = q[q.id.isin(ship)]
    s = j.id.map(lambda i: ship[i])
    w = s.map(lambda r: r['hWAR']).astype(float); h = s.map(lambda r: r['hdERA']).astype(float)
    p = s.map(lambda r: r['hWAR_pctl']).astype(float); xw = s.map(lambda r: r['xwOBA']).astype(float)
    big = j.outs >= 90
    for lab, a, b in (('hWAR', j.hWAR, w), ('hdERA', j.hdERA, h), ('hWAR_pctl', j.hWAR_pctl, p), ('xwOBA', j.xw, xw)):
        d = (a - b)[big]
        print(f'2026 check, {int(big.sum())} pitchers with 30+ IP, {lab}: mean diff {d.mean():.4f}, SD {d.std():.4f}, max {d.abs().max():.4f}, r {np.corrcoef(a[big], b[big])[0, 1]:.5f}')
    k = (j.hWAR - w).abs().sort_values(ascending=False).index[:6]
    print([(j.name_[i] if 'name_' in j else j['name'][i], round(j.hWAR[i], 2), w[i], ship[j.id[i]]['team']) for i in k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='score 2026 and compare with the shipped hWAR; write nothing')
    if ap.parse_args().check:
        return check()
    out = {'_source': 'scripts/builders/build_past_hdwar.py', '_league': {}}
    for y in SEASONS:
        q, info = score(y, bip_from_cache(y)); gc.collect()
        out['_league'][str(y)] = info
        out[str(y)] = {str(r.id): {'hWAR': round(r.hWAR, 2), 'hWAR_pctl': int(r.hWAR_pctl), 'hdERA': round(r.hdERA, 2),
                                   'outs': int(r.outs)} for r in q.itertuples()}
    tmp = OUT + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, separators=(',', ':'), sort_keys=True)
    os.replace(tmp, OUT)
    print(f'wrote {OUT}: {os.path.getsize(OUT) / 1e3:.0f} KB')


if __name__ == '__main__':
    main()

"""build_season_pools.py: the league of a past MLB season (2021-2025), so a pitcher card of that season reads on it.

Writes data/_season_pools/ (gitignored, about 0.5 GB per season), read by cards/pitcher.py when every pitch of an MLB
scratch-tab card is from one past season:
  pitches_{Y}.pkl   every regular-season pitch in the shape of a sheet row: Savant outcomes and zone (the CSV plate plane),
                    neutral-environment metrics (the Stuff+ training pickle, joined by the gate's own join), and the
                    season's own Stuff+ and Loc+ per pitch. The card hands this file to the pool code it already has.
  frame_{Y}.pkl     the Stuff+ feature frame (train_stuff.build_df, PlateZ on the midpoint plane)
  stuff_{Y}.pkl     the Stuff+ model of the season: the v21 design fitted on every OTHER season 2021-2026, with the
                    season's own anchor scales (100 = that season's average) and arm angles
  pool_{Y}.json     each pitcher's season row, the angle regressions, the league averages, the Pitcher+ baseline, hdERA

Known limits: one row per pitcher-season (a traded pitcher is one cell, the live pools hold one per club); a bunt in play
is known only from its sacrifice event; tags are Savant's, with the scraper's remap (KC to CU, FO to FS).

Run the stages in order, alone on this machine (8 GB):
  PYTHONHASHSEED=0 .venv/bin/python scripts/builders/build_season_pools.py rows 2021 2022 2023 2024 2025
  PYTHONHASHSEED=0 .venv/bin/python scripts/builders/build_season_pools.py stuff 2021 2022 2023 2024 2025
  PYTHONHASHSEED=0 .venv/bin/python scripts/builders/build_season_pools.py pool 2021 2022 2023 2024 2025
  PYTHONHASHSEED=0 .venv/bin/python scripts/builders/build_season_pools.py check      # 2026 by the same pool code
"""
import csv
import gc
import io
import json
import os
import pickle
import sys
import time
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'research', 'stuff'))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(DATA, '_season_pools')
SEASONS = (2021, 2022, 2023, 2024, 2025)
# FanGraphs Guts (wOBA, wOBAScale), the export of 2026-12-03.
GUTS = {2021: (.314426, 1.20864), 2022: (.309746, 1.25875), 2023: (.318375, 1.20409),
        2024: (.310179, 1.24245), 2025: (.313055, 1.23167)}
CFIP = {2021: 3.1700, 2022: 3.1124, 2023: 3.2550, 2024: 3.1665, 2025: 3.1351}
TAG = {'KC': 'CU', 'CS': 'CU', 'FO': 'FS'}                         # scrapers/pitcher2026.py pitch_type_remap, plus CS
DESC = {'ball': 'Ball', 'blocked_ball': 'Ball', 'automatic_ball': 'Ball', 'called_strike': 'Called Strike',
        'automatic_strike': 'Called Strike', 'swinging_strike': 'Swinging Strike', 'swinging_strike_blocked': 'Swinging Strike',
        'foul_tip': 'Swinging Strike', 'bunt_foul_tip': 'Swinging Strike', 'foul': 'Foul', 'foul_pitchout': 'Foul',
        'hit_into_play': 'In Play', 'hit_by_pitch': 'Hit By Pitch', 'foul_bunt': 'Foul Bunt', 'missed_bunt': 'Missed Bunt',
        'pitchout': 'Pitchout'}
EVENT = {'field_out': 'Groundout', 'strikeout': 'Strikeout', 'single': 'Single', 'walk': 'Walk', 'double': 'Double',
         'home_run': 'Home Run', 'force_out': 'Forceout', 'grounded_into_double_play': 'Grounded Into DP',
         'hit_by_pitch': 'Hit By Pitch', 'field_error': 'Field Error', 'sac_fly': 'Sac Fly', 'sac_bunt': 'Sac Bunt',
         'intent_walk': 'Intent Walk', 'triple': 'Triple', 'fielders_choice': 'Fielders Choice', 'double_play': 'Double Play',
         'fielders_choice_out': 'Fielders Choice Out', 'truncated_pa': None, 'strikeout_double_play': 'Strikeout Double Play',
         'catcher_interf': 'Catcher Interference', 'sac_fly_double_play': 'Sac Fly Double Play', 'triple_play': 'Triple Play',
         'sac_bunt_double_play': 'Sac Bunt Double Play'}


def path(kind, y):
    return os.path.join(OUT, f'{kind}_{y}.{"json" if kind == "pool" else "pkl"}')


def save(obj, p):
    with open(p + '.tmp', 'wb') as f:
        pickle.dump(obj, f, protocol=5)
    os.replace(p + '.tmp', p)


def load(p):
    with open(p, 'rb') as f:
        return pickle.load(f)


# ── rows ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def build_rows(y):
    import stuff_gate_v2 as G
    from pipeline.utils import compute_in_zone
    t0 = time.time()
    pk = load(G.T.HIST_PKL.format(year=y) if y != 2025 else G.T.PRIOR_PKL)
    # The cache labels repeat (it is a concat of chunks), and the gate's join returns labels: number the rows first.
    df = pd.read_pickle(G.cache_path(y)).reset_index(drop=True)
    if set(df['game_type']) != {'R'}:
        sys.exit(f'{y}: the cache holds games that are not regular season')
    join = G._rows_fingerprint(pk, df) if y == 2025 else G._rows_ordered(pk, df, y)
    of = {j: i for i, j in enumerate(join) if j is not None}
    num = {c: pd.to_numeric(df[c], errors='coerce').to_numpy(dtype='float64', na_value=np.nan)
           for c in ('balls', 'strikes', 'plate_x', 'plate_z', 'sz_top', 'sz_bot', 'launch_speed', 'launch_angle',
                     'estimated_woba_using_speedangle', 'delta_run_exp')}
    txt = {c: df[c].astype(object).where(df[c].notna(), None).tolist()
           for c in ('player_name', 'p_throws', 'stand', 'pitch_type', 'description', 'events', 'bb_type', 'game_date')}
    pid = pd.to_numeric(df['pitcher']).astype('int64').tolist()
    idx = df.index.tolist()
    del df
    gc.collect()
    ids = defaultdict(set)
    for n, i in zip(txt['player_name'], pid):
        ids[n].add(i)
    twins = {n for n, s in ids.items() if len(s) > 1}
    unknown = ({d for d in txt['description'] if d and d not in DESC} | {e for e in txt['events'] if e and e not in EVENT})
    if unknown:
        sys.exit(f'{y}: unmapped description or event {unknown}')
    keep = ('Velocity', 'Spin Rate', 'IndVertBrk', 'HorzBrk', 'xIndVrtBrk', 'xHorzBrk', 'RelPosZ', 'RelPosX', 'Extension',
            'ArmAngle', 'VAA', 'HAA', 'SpinAxis', 'Velocity_raw', 'VAA_raw')
    f = lambda c, k: None if not np.isfinite(num[c][k]) else float(num[c][k])
    out, n_neutral, n_pz = [], 0, 0
    for k, lab in enumerate(idx):
        i = of.get(lab)
        q = pk[i] if i is not None else {}
        n_neutral += i is not None
        ev, bb = EVENT.get(txt['events'][k]), txt['bb_type'][k]
        if ev in ('Sac Bunt', 'Sac Bunt Double Play'):
            bb = 'bunt'
        nm, re = txt['player_name'][k], f('delta_run_exp', k)
        pt = txt['pitch_type'][k]
        b, s = num['balls'][k], num['strikes'][k]
        p = {'PitchID': f'{y}_{k}', '_source': 'MLB', 'mlbId': pid[k], 'PTeam': 'MLB',
             'Pitcher': f'{nm} #{pid[k]}' if nm in twins else nm, 'Throws': txt['p_throws'][k], 'Bats': txt['stand'][k],
             'Pitch Type': TAG.get(pt, pt), 'Game Date': str(txt['game_date'][k])[:10], 'Description': DESC.get(txt['description'][k]),
             'Count': f'{int(b)}-{int(s)}' if 0 <= b <= 3 and 0 <= s <= 2 else None, 'Event': ev, 'BBType': bb,
             'PlateX': f('plate_x', k), 'PlateZ': f('plate_z', k), 'SzTop': f('sz_top', k), 'SzBot': f('sz_bot', k),
             'ExitVelo': f('launch_speed', k), 'LaunchAngle': f('launch_angle', k),
             'xwOBA': f('estimated_woba_using_speedangle', k), 'RunExp': None if re is None else -re}
        for c in keep:
            p[c] = q.get(c)
        if q and q.get('PlateZ') is not None and p['PlateZ'] is not None:
            n_pz += abs(float(q['PlateZ']) - p['PlateZ']) < .02
        p['InZone'] = compute_in_zone(p)
        out.append(p)
    os.makedirs(OUT, exist_ok=True)
    if n_neutral < .97 * len(out) or n_pz < .98 * n_neutral:
        sys.exit(f'{y}: join failed (neutral metrics on {n_neutral}, plate height equal on {n_pz} of {len(out)}). Nothing written.')
    save(out, path('pitches', y))
    bip = [p for p in out if p['Description'] == 'In Play']
    print(f"{y}: {len(out)} pitches, neutral metrics on {n_neutral / len(out):.2%}, plate height equal to the pickle on "
          f"{n_pz / n_neutral:.2%}; {len(twins)} names with two pitchers; balls in play {len(bip)}, xwOBA on "
          f"{sum(p['xwOBA'] is not None for p in bip) / len(bip):.2%}; InZone {sum(p['InZone'] == 'Yes' for p in out) / len(out):.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)


# ── Stuff+ ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _T():
    import stuff_plus.train_stuff as T
    return T


def frame(y):
    """The season's Stuff+ feature frame, cached. 2026 is the live pickle, as the trainer reads it."""
    T = _T()
    if os.path.exists(path('frame', y)):
        return pd.read_pickle(path('frame', y))
    if y == 2026:
        D = load(T.PKL)
        ep = {(p.get('Pitcher'), p.get('PTeam')) for p in D if p.get('Pitch Type') == 'EP'}
        rows = [p for p in D if p.get('_source') == 'MLB' and (p.get('Pitcher'), p.get('PTeam')) not in ep]
        del D
    else:
        rows = load(path('pitches', y))
        ep = {p['Pitcher'] for p in rows if p['Pitch Type'] == 'EP'}
        rows = T.prior_to_midpoint([p for p in rows if p['Pitcher'] not in ep])     # every pitch, as the card hands build_df
    saved = T.LG_WOBA, T.WOBA_SCALE
    if y != 2026:
        T.LG_WOBA, T.WOBA_SCALE = GUTS[y]
    try:
        d = T.build_df(rows)
    finally:
        T.LG_WOBA, T.WOBA_SCALE = saved
    del rows
    for c in d.columns:
        if c in ('velocity', 'target_xrv') or d[c].dtype == 'float64':
            d[c] = pd.to_numeric(d[c], errors='coerce').astype('float32')
    d.to_pickle(path('frame', y) + '.tmp')
    os.replace(path('frame', y) + '.tmp', path('frame', y))
    print(f"{y}: frame {len(d)} rows, target on {d['target_xrv'].notna().mean():.1%}, arm angle {d['arm_angle'].notna().mean():.1%}, "
          f"cross {d['cross'].notna().mean():.1%}", flush=True)
    gc.collect()
    return d


def scales(T, d):
    """train_stuff._standardize's per-type (mu, sd): pitchers with QUAL_N pitches of the type."""
    a = d.groupby(['pitcher', 'pitch_type'])['raw'].agg(['mean', 'size']).reset_index()
    out = {}
    for pt, sub in a.groupby('pitch_type'):
        src = a[a.pitch_type.isin(T.ANCHOR_BORROW[pt])] if pt in T.ANCHOR_BORROW else sub
        q = src[src['size'] >= T.QUAL_N]
        base = q if len(q) >= 5 else src
        out[pt] = {'mu': float(base['mean'].mean()), 'sd': float(base['mean'].std()), 'n': int(len(q))}
    return out


def build_stuff(y):
    T = _T()
    t0 = time.time()
    X, t = [], []
    for z in (*SEASONS, 2026):
        d = frame(z)
        if z == y:
            continue
        d = d[d['target_xrv'].notna()]
        X.append(T.design(d).astype('float32'))
        t.append(d['target_xrv'].to_numpy(dtype='float64'))
        del d
        gc.collect()
    X, t = pd.concat(X, ignore_index=True), np.concatenate(t)
    print(f'{y}: fit on {len(X)} pitches of the other five seasons, {len(X.columns)} features', flush=True)
    model = T._fit(X, t)
    feats = list(X.columns)
    del X, t
    gc.collect()
    d = frame(y)
    d['raw'] = -model.predict(T.design(d).reindex(columns=feats, fill_value=0).astype('float32'))
    sc = scales(T, d)
    arm = {'pt': {k: float(v) for k, v in d.groupby(['pitcher', 'pitch_type'])['arm_angle'].mean().dropna().items()},
           'all': {k: float(v) for k, v in d.groupby('pitcher')['arm_angle'].mean().dropna().items()}}
    save({'season': y, 'version': T.BUNDLE_VERSION, 'model': model, 'features': feats, 'scales': sc, 'arm': arm}, path('stuff', y))
    mu, sd = (d['pitch_type'].map(lambda k, w=w: sc[k][w]).astype(float) for w in ('mu', 'sd'))
    atom = 100 + T.K_SCALE * (d['raw'] - mu) / sd
    at = dict(zip(d['pid'], atom))
    rows = load(path('pitches', y))
    n = 0
    for p in rows:
        v = at.get(p['PitchID'])
        p['Stuff+'] = int(round(v)) if v is not None and np.isfinite(v) else None
        n += p['Stuff+'] is not None
    save(rows, path('pitches', y))
    print(f"{y}: Stuff+ on {n / len(rows):.1%} of pitches, mean {np.nanmean(atom):.2f}; scales "
          + ' '.join(f"{k} {v['mu']:+.4f}/{v['sd']:.4f} ({v['n']})" for k, v in sorted(sc.items())) + f' ({time.time() - t0:.0f}s)', flush=True)


# ── pool ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def within_slope(tr):
    """process_data.fit_within_pitcher_slope: the slope of z on x with each pitcher's own means removed."""
    g = defaultdict(lambda: [0.0, 0.0, 0])
    for k, x, z in tr:
        a = g[k]; a[0] += x; a[1] += z; a[2] += 1
    sxx = sxy = 0.0
    for k, x, z in tr:
        sx, sz, n = g[k]
        dx = x - sx / n
        sxx += dx * dx; sxy += dx * (z - sz / n)
    return sxy / sxx if sxx else None


def angle_regressions(rows, sf):
    v, h, px = defaultdict(list), defaultdict(list), defaultdict(list)
    for p in rows:
        pt, th = p.get('Pitch Type'), p.get('Throws')
        a, b = sf(p.get('VAA')), sf(p.get('PlateZ'))
        if pt and a is not None and b is not None:
            v[pt].append(((p['Pitcher'], th), b, a))
        a, b = sf(p.get('HAA')), sf(p.get('PlateX'))
        if pt and a is not None and b is not None and th in ('L', 'R'):
            s = 1.0 if th == 'R' else -1.0
            h[pt].append(((p['Pitcher'], th), b * s, a * s)); px[(pt, th)].append(b)
    vr = {pt: {'slope': within_slope(t), 'leagueAvgPlateZ': sum(x[1] for x in t) / len(t)} for pt, t in v.items() if len(t) >= 100}
    hr = {pt: {'slope': within_slope(t), 'leagueAvgPlateX': {x: sum(px[(pt, x)]) / len(px[(pt, x)]) for x in 'RL' if len(px[(pt, x)]) >= 10}}
          for pt, t in h.items() if len(t) >= 100}
    return vr, hr


PT_KEYS = ('strikePct', 'izPct', 'swStrRate', 'swStrPct', 'cswPct', 'izWhiffPct', 'twoStrikeWhiffPct', 'chasePct', 'gbPct', 'fpsPct')
MEAN_KEYS = {'velocity': 'Velocity', 'spinRate': 'Spin Rate', 'indVertBrk': 'IndVertBrk', 'horzBrk': 'HorzBrk', 'relPosZ': 'RelPosZ',
             'relPosX': 'RelPosX', 'extension': 'Extension', 'armAngle': 'ArmAngle', 'vaa': 'VAA', 'haa': 'HAA'}


def park_table(y, game_pks):
    """(gameHome {gamePk: club id}, parkFactors {club id: factor}) for the games of season y, from the 2021-2026
    gamePk map and data/park_factors.json. Stops when a game or a home park is missing."""
    with open(os.path.join(DATA, '_mlb_gamepk_home.json')) as f:
        gh = json.load(f)
    with open(os.path.join(DATA, 'park_factors.json')) as f:
        pf = json.load(f).get(str(y)) or {}
    games = {str(g) for g in game_pks}
    home = {g: gh[g] for g in games if g in gh}
    if len(home) < len(games) or not pf:
        sys.exit(f'{y}: {len(games) - len(home)} of {len(games)} games have no home club in data/_mlb_gamepk_home.json, '
                 f'or park_factors.json has no {y}. Nothing written.')
    gone = {h for h in home.values() if str(h) not in pf}
    if gone:
        sys.exit(f'{y}: no park factor for home clubs {sorted(gone)}. Nothing written.')
    return home, {str(h): pf[str(h)] for h in set(home.values())}


def pool_from_rows(rows, key, lines, team_games, park=None):
    """Every pitcher's season row through the card's own context code, plus the season's league numbers.
    key(p) names the pitcher; lines {key: official line}; park (gameHome, parkFactors) puts the leaderboard's
    park-adjusted xRV input under Pitcher+. The caller has installed the season in cards.pitcher."""
    from cards import pitcher as P
    from pipeline.compute import compute_expected_stats, compute_stats
    from pipeline.pitcherplus import PARK_ADJ_KEY, build_baseline, score_row
    from pipeline.utils import PCTL_BF_PER_GAME_MLB
    sf = P.sf
    vr, hr = angle_regressions(rows, sf)
    by = defaultdict(list)
    for p in rows:
        by[key(p)].append(p)
    co, bm = P._xrv_anchors()
    ctx = {'norm_by_pitcher': by, 'count_offsets': co, 'bip_count_means': bm, 'vaa_reg': vr, 'haa_reg': hr,
           'pitcher_pools': {}, 'pitch_pools': {}}
    if park:
        dev = ctx['park_dev_of'] = P.park_dev_lookup(*park)
        ctx['park_quiet'] = True
        n_none = sum(dev(p) is None for p in rows)
        if n_none > .005 * len(rows):
            sys.exit(f'{n_none} of {len(rows)} pitches have no park. Nothing written.')
        print(f'  park step: {len(rows) - n_none} of {len(rows)} pitches carry a park factor', flush=True)
    pitchers, types = {}, {}
    for k, pl in by.items():
        row, plb, locp = P._compute_scratch_pitcher_context(k, ctx)
        rec = {c: row.get(c) for c in (*P._SCRATCH_POOL_STATS, 'pa', 'count', 'nBip', 'runValue', 'rv100', PARK_ADJ_KEY)}
        ln = lines.get(k)
        if ln:
            tbf = ln['battersFaced']
            rec.update(tbf=tbf, outs=ln['outs'], kPct=ln['strikeOuts'] / tbf, bbPct=(ln['baseOnBalls'] - ln['intentionalWalks']) / tbf,
                       era=27.0 * ln['earnedRuns'] / ln['outs'] if ln['outs'] else None)
            rec['kbbPct'] = rec['kPct'] - rec['bbPct']
        rec['name'], rec['_is_pos'] = pl[-1]['Pitcher'], False
        pitchers[k] = rec
        tp = defaultdict(list)
        for p in pl:
            if p.get('Pitch Type'):
                tp[p['Pitch Type']].append(p)
        types[k] = {}
        for pt, pp in tp.items():
            cs = compute_stats(pp)
            xs = compute_expected_stats(pp, None)
            d = {'count': len(pp), 'nBip': cs['nBip'], 'nVAA': plb[pt]['nVAA'], 'stuffScore': plb[pt]['stuffScore'],
                 'locPlus': locp.get(pt), 'xwOBAcon': xs.get('xwOBAcon'), 'xwOBA': xs.get('xwOBA')}
            for c, col in MEAN_KEYS.items():
                vals = [v for v in (sf(p.get(col)) for p in pp) if v is not None]
                d[c] = sum(vals) / len(vals) if vals else None
            d.update({c: cs.get(c) for c in PT_KEYS})
            types[k][pt] = d

    def wmean(pairs, nd=4):
        pairs = [(v, w) for v, w in pairs if v is not None and w]
        tw = sum(w for _v, w in pairs)
        return round(sum(v * w for v, w in pairs) / tw, nd) if tw else None

    if park and sum(r.get(PARK_ADJ_KEY) is not None for r in pitchers.values()) < .99 * sum(
            r.get('xRv100') is not None for r in pitchers.values()):
        sys.exit('The park-adjusted xRV input is missing on more than 1% of pitchers. Nothing written.')
    real = [r for r in pitchers.values() if r.get('tbf')]
    base = build_baseline([dict(r, team='MLB') for r in real])
    if base is None:
        sys.exit('Pitcher+ baseline came back empty')
    for r in pitchers.values():
        r['pitcherPlus'] = (None if r.get('stuffScore') is None or r.get('xRv100') is None
                            else score_row(dict(r, team='MLB'), base))
    lg = {}
    for pt in {pt for d in types.values() for pt in d}:
        ds = [d[pt] for d in types.values() if pt in d]
        lg[pt] = {c: wmean([(d.get(c), d['count']) for d in ds]) for c in (*MEAN_KEYS, *PT_KEYS, 'xwOBA')}
        lg[pt]['xwOBAcon'] = wmean([(d['xwOBAcon'], d['nBip']) for d in ds])
        lg[pt]['count'] = len(ds)
    ov = {c: wmean([(r.get(c), r['count']) for r in real])
          for c in ('izPct', 'cswPct', 'swStrPct', 'chasePct', 'fpsPct', 'izWhiffPct', 'twoStrikeWhiffPct', 'extension', 'fbVelo', 'stuffScore', 'locPlus')}
    ov.update({c: wmean([(r.get(c), r.get('tbf')) for r in real]) for c in ('kPct', 'bbPct', 'kbbPct', 'xwOBA', 'babip')})
    ov.update({c: wmean([(r.get(c), r.get('nBip')) for r in real]) for c in ('xwOBAcon', 'gbPct', 'hardHitPct', 'barrelPctAgainst')})
    ov['count'] = len(real)
    qual = sorted(k for k, r in pitchers.items() if (r.get('tbf') or 0) >= PCTL_BF_PER_GAME_MLB * team_games)
    out = {'pitchers': pitchers, 'pitchTypes': types, 'qualified': qual, 'vaaRegressions': vr, 'haaRegressions': hr,
           'pitcherPlusBase': {k: list(v) for k, v in base.items()}, 'leagueAverages': lg, 'pitcherLeagueAverages': ov}
    if park:
        out['gameHome'], out['parkFactors'] = park
    return out


def savant_barrels(y):
    """{mlbId: (barrel share, batted balls)}: Savant's own barrel flag. The cache has no launch_speed_angle."""
    u = f'https://baseballsavant.mlb.com/leaderboard/statcast?type=pitcher&year={y}&position=&team=&min=1&csv=true'
    with urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=90) as r:
        rd = list(csv.DictReader(io.StringIO(r.read().decode('utf-8-sig'))))
    if len(rd) < 600:
        sys.exit(f'{y}: Savant returned {len(rd)} pitchers for the barrel table. Not writing the pool.')
    return {int(x['player_id']): int(x['barrels']) / int(x['attempts']) for x in rd if int(x['attempts'])}


def build_pool(y):
    from cards import pitcher as P
    from pipeline import eraplus as E
    t0 = time.time()
    rows = load(path('pitches', y))
    if not any(p.get('Stuff+') is not None for p in rows):
        sys.exit(f'{y}: no Stuff+ on the pitches; run the stuff stage first')
    P.install_season(y, rows=rows, guts=GUTS[y])
    # Loc+ on the season's own location values and anchors, the card's rule (_loc_cont in cards/pitcher.py)
    from pipeline import locplus as LP
    by_p, by_t = defaultdict(list), defaultdict(list)
    for p in rows:
        by_p[(p['Pitcher'], 'MLB', p['Throws'])].append(p)
        by_t[(p['Pitcher'], 'MLB', p['Pitch Type'], p['Throws'])].append(p)
    anc = LP.compute_loc_plus(rows, by_p, by_t, *GUTS[y], return_anchors=True)[3]
    del by_p, by_t
    n = 0
    for p in rows:
        p['Loc+'] = None
        a = anc['pt'].get(LP.group_of(p)) if LP._is_scorable(p) else None
        if a and a[0] is not None and a[1] and a[1] > 1e-12:
            v = LP.location_value(p, anc['surfaces'])
            if v is not None:
                p['Loc+'] = int(round(100.0 - LP.LOC_SCALE_K * (v - a[0]) / a[1]))
                n += 1
    # The game of each pitch, for the park step of Pitcher+: the PitchID suffix is the row position in the cache.
    import stuff_gate_v2 as G
    gp = pd.to_numeric(G.load_cache(y)['game_pk']).astype('int64').tolist()
    for p in rows:
        p['_gamePk'] = gp[int(p['PitchID'].split('_', 1)[1])]
    del gp
    save(rows, path('pitches', y))
    print(f"{y}: Loc+ on {n / len(rows):.1%} of pitches, mean {np.mean([p['Loc+'] for p in rows if p['Loc+'] is not None]):.2f} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(DATA, '_proj', f'lines_pitching_{y}.json')) as f:
        lines = {r['id']: r for r in json.load(f) if r.get('battersFaced')}
    pool = pool_from_rows(rows, lambda p: p['mlbId'], lines, 162, park=park_table(y, {p['_gamePk'] for p in rows}))
    brl = savant_barrels(y)
    with open(P.PAST_HDWAR_PATH) as f:
        hd = json.load(f)
    L, recs = hd['_league'][str(y)], hd[str(y)]
    for k, r in pool['pitchers'].items():
        r['barrelPctAgainst'] = brl.get(k)
        r['hdERA'] = (recs.get(str(k)) or {}).get('hdERA')
    pool['pitcherLeagueAverages'].update(era=round(L['lgERA'], 2), lgERA=L['lgERA'], lgRA9=L['lgRA9'], hdera=L['anchor'], fip=round(L['lgERA'], 2),
                                         xFIP=round(L['lgERA'], 2), siera=round(L['lgERA'], 2))
    pool['eraPlusConstants'] = {'anchor': L['anchor'], 'dhB': E.DH_B, 'lgXw': L['lgXw'], 'muSd': {'xw': [L['xwMean'], L['xwSd']]}}
    w = [(r['barrelPctAgainst'], r['nBip']) for r in pool['pitchers'].values() if r['barrelPctAgainst'] is not None and r.get('nBip')]
    pool['pitcherLeagueAverages']['barrelPctAgainst'] = round(sum(a * b for a, b in w) / sum(b for _a, b in w), 4)
    pool['fipConstant'] = CFIP[y]
    from datetime import date
    pool['meta'] = {'season': y, 'built': date.today().isoformat(), 'pitches': len(rows), 'guts': GUTS[y]}
    with open(path('pool', y) + '.tmp', 'w') as f:
        json.dump(pool, f)
    os.replace(path('pool', y) + '.tmp', path('pool', y))
    ov = pool['pitcherLeagueAverages']
    print(f"{y}: pool {len(pool['pitchers'])} pitchers, {len(pool['qualified'])} in the percentile pool; league K% {ov['kPct']:.4f} BB% {ov['bbPct']:.4f} "
          f"Stuff+ {ov['stuffScore']} Loc+ {ov['locPlus']} xwOBA {ov['xwOBA']} barrel {ov['barrelPctAgainst']} ext {ov['extension']} ({time.time() - t0:.0f}s)", flush=True)


# ── check ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def check():
    """2026 through pool_from_rows against the shipped leaderboard: single-team pitchers, 300+ pitches."""
    from cards import pitcher as P
    from pipeline.utils import AAA_TEAMS, is_combined_team
    rows = P._load_mlb_pickle()
    with open(os.path.join(DATA, 'pitcher_leaderboard_rs.json')) as f:
        lb = [r for r in json.load(f) if r['team'] not in AAA_TEAMS and not is_combined_team(r['team'])]
    ship = {(r['pitcher'], r['team']): r for r in lb}
    lines = {k: {'battersFaced': r['tbf'], 'outs': 1, 'strikeOuts': r['kPct'] * r['tbf'], 'baseOnBalls': r['bbPct'] * r['tbf'],
                 'intentionalWalks': 0, 'earnedRuns': 0} for k, r in ship.items() if r.get('tbf')}
    with open(os.path.join(DATA, 'gamepk_home_rs.json')) as f:
        gh = json.load(f)
    with open(os.path.join(DATA, 'park_factors.json')) as f:
        pf = json.load(f)['2026']
    pool = pool_from_rows(rows, lambda p: (p['Pitcher'], p['PTeam']), lines, 162, park=(gh, pf))
    for s in (*P._SCRATCH_POOL_STATS, 'pitcherPlus'):
        d = [(r[s] - ship[k][s], ship[k][s]) for k, r in pool['pitchers'].items()
             if k in ship and r['count'] >= 300 and r.get(s) is not None and ship[k].get(s) is not None]
        a = np.array(d)
        print(f'{s:18s} n {len(a)}  mean diff {a[:, 0].mean():+.5f}  max {np.abs(a[:, 0]).max():.5f}  SD of the stat {a[:, 1].std():.5f}')
    with open(P.METADATA_PATH) as f:
        m = json.load(f)
    for pt in ('FF', 'SI', 'SL', 'CU', 'CH'):
        print(pt, 'nVAA slope', round(pool['vaaRegressions'][pt]['slope'], 5), m['vaaRegressions'][pt]['slope'],
              'nHAA slope', round(pool['haaRegressions'][pt]['slope'], 5), m['haaRegressions'][pt]['slope'],
              'whiff', pool['leagueAverages'][pt]['swStrPct'], m['leagueAverages'][pt]['swStrPct'],
              'velo', pool['leagueAverages'][pt]['velocity'], m['leagueAverages'][pt]['velocity'])
    print({k: (v, m['pitcherLeagueAverages'].get(k)) for k, v in pool['pitcherLeagueAverages'].items()})


def main():
    stage, years = (sys.argv[1] if len(sys.argv) > 1 else ''), [int(a) for a in sys.argv[2:]]
    if stage == 'check':
        return check()
    fn = {'rows': build_rows, 'stuff': build_stuff, 'pool': build_pool}.get(stage)
    if fn is None or not years or any(y not in SEASONS for y in years):
        sys.exit(__doc__)
    for y in years:
        fn(y)
        gc.collect()


if __name__ == '__main__':
    main()

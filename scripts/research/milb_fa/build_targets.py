"""Broad first-pass sign lists (SP, RP, position players) from the MiLB FA CSVs.

Each player is scored at his PRIMARY level: the highest level where he has at
least MIN_PA plate appearances / MIN_TBF batters faced, else the level where he
has the most. The score is a z against SAME-AGE PEERS at that level: for each
level and stat, a PA- (TBF-) weighted quadratic fit of the stat on age over
everyone FanGraphs lists there with POOL_MIN or more, then the player's residual
over the weighted residual SD. So a 23-year-old league-average at AAA reads
above zero, and a 30-year-old league-average at AAA reads below it.

  hitters:  Score = z(wRC+); z(K%) (sign flipped), z(ISO), z(BB%) shown beside it
  pitchers: Score = mean of z(K-BB%) and z(SwStr%); z(xFIP) (sign flipped) shown.
            Pitchers are fit against same-ROLE peers at the level (role = GS / G at that level).

Tracked AAA atoms (score_corpus.py) and the 2026 MLB leaderboard line ride along
as context. Every cutoff below is a CONVENTION for a broad first pass, not a
measured value: the lists are meant to be narrowed by hand.

    python3 scripts/research/milb_fa/build_targets.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline import fg_overrides as F  # noqa: E402
from pipeline.utils import AAA_TEAMS  # noqa: E402
from scripts.builders.build_free_agents import REMOVED, RETIRED, SIGNED  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
DL = os.path.expanduser('~/Downloads')
LEVELS = {1: 'AAA', 2: 'AA', 3: 'A+', 4: 'A', 7: 'CPX', 8: 'DSL'}
RANK = {'AAA': 0, 'AA': 1, 'A+': 2, 'A': 3, 'CPX': 4, 'DSL': 5}

# conventions (broad first pass; not measured)
POOL_MIN = 50            # PA / TBF to enter a level's age-peer fit
MIN_PA, MIN_TBF = 100, 75
SP_GS_SHARE = 0.5        # combined GS / G at or above = starter, when the sheet gives no SP/RP
CUT_HIGH = 0.5           # Score at AAA / AA
CUT_HIGH_SP = 0.25       # starters at AAA / AA: starting depth is scarcer, so the SP net is wider
CUT_LOW = 1.0            # Score at A+ and below
STUFF_SP, STUFF_RP = 100, 104   # AAA Stuff+ (MLB scale) on 300+ tracked pitches
VELO_RP, VELO_RP_K = 96.0, 25.0  # RP: primary FB velo with K% at or above
XWOBA_AAA = .360         # hitters: AAA xwOBA on 100+ tracked PA
TOP_SHARE = 0.25         # projection route: top quarter of the list's free agents at each level
LOW_Z = 1.5              # CPX / DSL check: SD above the level mean (no age term)


def pull(stats, level):
    cache = os.path.join(D, f'_fg_{stats}_{level}.json')
    if os.path.exists(cache):
        return pd.DataFrame(json.load(open(cache)))
    url = (f'{F.FG_MILB_API}?pos=all&level={level}&lg=&stats={stats}&qual=0&type=0'
           f'&season=2026&seasonEnd=2026&org=&ind=0&splitTeam=false&pageitems=10000&pagenum=1')
    rows = F._http_get_json(url, timeout=120)
    if not isinstance(rows, list) or len(rows) < 300:
        sys.exit(f'FanGraphs {stats} level {level} returned a bad response; nothing written.')
    json.dump(rows, open(cache, 'w'))
    return pd.DataFrame(rows)


def peer_z(pool, w, age, stat, flip=False, by=('lvl',)):
    """{(lvl, mlbId): z} of stat against a weighted quadratic age fit, per level
    (and per role for pitchers: starters and relievers are fit apart, since a
    reliever's K-BB% runs higher by role, not by skill)."""
    out = {}
    for key, g in pool.groupby(list(by)):
        lvl = key[0] if isinstance(key, tuple) else key
        g = g[pd.to_numeric(g[stat], errors='coerce').notna() & g[age].notna()]
        y, a, ww = g[stat].astype(float).values, g[age].astype(float).values, g[w].astype(float).values
        fit = g[ww >= POOL_MIN]
        ya, aa, wa = fit[stat].astype(float).values, fit[age].astype(float).values, fit[w].astype(float).values
        X = np.column_stack([np.ones_like(aa), aa, aa ** 2])
        beta = np.linalg.lstsq(X * np.sqrt(wa)[:, None], ya * np.sqrt(wa), rcond=None)[0]
        res = ya - X @ beta
        sd = np.sqrt(np.sum(wa * res ** 2) / np.sum(wa))
        pred = np.column_stack([np.ones_like(a), a, a ** 2]) @ beta
        z = (y - pred) / sd * (-1 if flip else 1)
        out.update({(lvl, int(m)): v for m, v in zip(g['mlbId'], z)})
    return out


def raw_z(pool, w, stat):
    """{(lvl, mlbId): z} of stat against the level's weighted mean and SD, no age term."""
    out = {}
    for lvl, g in pool.groupby('lvl'):
        g = g[pd.to_numeric(g[stat], errors='coerce').notna()]
        f = g[g[w] >= POOL_MIN]
        y, ww = f[stat].astype(float), f[w].astype(float)
        mu = np.average(y, weights=ww)
        sd = np.sqrt(np.average((y - mu) ** 2, weights=ww))
        out.update({(lvl, int(m)): (float(v) - mu) / sd for m, v in zip(g['mlbId'], g[stat])})
    return out


def line_2025(side):
    """{mlbId: (levels, PA/IP, wRC+ / K-BB%)} from the 2025 FanGraphs lines, PA- (TBF-) weighted
    across levels, MLB included. FanGraphs' own combined line is not cached for 2025."""
    out = {}
    rows = []
    for l, name in ((0, 'MLB'), (1, 'AAA'), (2, 'AA'), (3, 'A+'), (4, 'A')):
        f = pd.DataFrame(json.load(open(os.path.join(D, 'backtest', f'2025_{side}_L{l}.json'))))
        f = f[f.xMLBAMID.notna()].assign(mlbId=lambda t: t.xMLBAMID.astype(int), lvl=name)
        rows.append(f)
    f = pd.concat(rows, ignore_index=True)
    w = 'PA' if side == 'bat' else 'TBF'
    stat = 'wRC+' if side == 'bat' else 'K-BB%'
    f[w] = pd.to_numeric(f[w], errors='coerce')
    f[stat] = pd.to_numeric(f[stat], errors='coerce')
    f = f[(f[w] > 0) & f[stat].notna()]
    for mid, g in f.groupby('mlbId'):
        if side == 'bat':
            vol = int(g[w].sum())
        else:
            ip = pd.to_numeric(g['IP'], errors='coerce').fillna(0)
            outs = int((np.floor(ip) * 3 + np.round((ip - np.floor(ip)) * 10)).sum())
            vol = f'{outs // 3}.{outs % 3}'
        out[mid] = (', '.join(g.lvl), vol, float(np.average(g[stat], weights=g[w])))
    return out


def mlb_context(side):
    rows = json.load(open(os.path.join(ROOT, 'data', f'{side}_leaderboard_rs.json')))
    by = {}
    for r in rows:
        if r['team'] in AAA_TEAMS:
            continue
        combined = r['team'].endswith('TM')
        if r['mlbId'] not in by or combined:
            by[r['mlbId']] = r
    return by


def level_frame(stats):
    frames = []
    for lvl in LEVELS:
        f = pull(stats, lvl)
        f = f[f.xMLBAMID.notna()].copy()
        f['mlbId'] = f.xMLBAMID.astype(int)
        f['lvl'] = LEVELS[lvl]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def pick_primary(rows, wcol, nmin):
    lv = rows[rows.Level.isin(RANK)].copy()
    lv['_r'] = lv.Level.map(RANK)
    ok = lv[lv[wcol] >= nmin]
    return (ok.sort_values('_r').iloc[0] if len(ok) else lv.sort_values(wcol).iloc[-1])


def main():
    sign = pd.read_csv(os.path.join(D, 'signing_status.csv')).set_index('mlbId')
    nf = pd.read_csv(os.path.join(D, 'not_free.csv'))
    drop = (set(SIGNED) | set(RETIRED) | set(REMOVED) | set(sign.index[sign.signedAfter])
            | set(nf.loc[nf.notFree, 'mlbId']))
    out = {}

    # ---------- hitters ----------
    H = pd.read_csv(os.path.join(DL, 'milb_fa_2026_hitters.csv'))
    pool = level_frame('bat')
    pool['PA'] = pd.to_numeric(pool.PA)
    z = {k: peer_z(pool, 'PA', 'Age', s, flip=f) for k, s, f in
         (('zwRC', 'wRC+', False), ('zK', 'K%', True), ('zISO', 'ISO', False), ('zBB', 'BB%', False))}
    rawz_b = raw_z(pool, 'PA', 'wRC+')
    tr = pd.read_csv(os.path.join(D, 'tracked_hitters.csv'))
    tr = tr[tr.level == 'AAA'].set_index('mlbId')
    mlb = mlb_context('hitter')
    prev_b = line_2025('bat')
    rows = []
    for mid, g in H.groupby('mlbId'):
        p = pick_primary(g, 'PA', MIN_PA)
        rec = {c: p[c] for c in ('mlbId', 'Name', 'Pos', 'PosSource', 'Bats', 'Age', 'Level', 'Team',
                                 'PA', 'AVG', 'OBP', 'SLG', 'wRC+', 'K%', 'BB%', 'ISO', 'SwStr%', 'IFFB%', 'SB')}
        rec['Score'] = z['zwRC'].get((p.Level, mid))
        rec['rawZ'] = rawz_b.get((p.Level, mid))
        for k in ('zK', 'zISO', 'zBB'):
            rec[k] = z[k].get((p.Level, mid))
        c = g[g.Level == 'Combined']
        rec['AllLevels'] = c.Team.iloc[0] if len(c) else p.Level
        rec['TotalPA'] = int(c.PA.iloc[0]) if len(c) else int(p.PA)
        if mid in tr.index and tr.loc[mid, 'trackedPA'] >= 1:
            t = tr.loc[mid]
            rec.update({'AAA_trkPA': int(t.trackedPA), 'AAA_xwOBA': t.xwOBA, 'AAA_EV90': t.EV90,
                        'AAA_Chase%': t['Chase%'] * 100, 'AAA_ZCon%': t['ZContact%'] * 100})
        l25 = prev_b.get(mid)
        if l25:
            rec.update({'Levels_2025': l25[0], 'PA_2025': l25[1], 'wRC+_2025': round(l25[2])})
        m = mlb.get(mid)
        if m:
            rec.update({'MLB_PA': m.get('pa'), 'MLB_wRC+': m.get('wRCplus'), 'MLB_xwOBA': m.get('xwOBA'),
                        'MLB_Process+': m.get('processPlus'), 'MLB_hpWAR': m.get('hpWAR')})
        rec['LastOrg'], rec['Transactions'] = p.LastOrg, p.Transactions
        why = []
        if rec.get('AAA_trkPA', 0) >= 100 and rec.get('AAA_xwOBA', 0) >= XWOBA_AAA:
            why.append(f'untested: AAA xwOBA {rec["AAA_xwOBA"]:.3f}'.replace('0.', '.'))
        if p.Level in ('CPX', 'DSL') and p.PA >= MIN_PA and (rec['rawZ'] or 0) >= LOW_Z:
            why.append(f'untested: wRC+ {rec["rawZ"]:.1f} SD above the {p.Level} mean')
        rec['Why'] = '; '.join(why)
        rec['_keep'] = bool(why) and mid not in drop
        rows.append(rec)
    out['position_players'] = pd.DataFrame(rows)

    # ---------- pitchers ----------
    P = pd.read_csv(os.path.join(DL, 'milb_fa_2026_pitchers.csv'))
    pool = level_frame('pit')
    pool['TBF'] = pd.to_numeric(pool.TBF)
    g_, gs_ = pd.to_numeric(pool.G), pd.to_numeric(pool.GS)
    pool['role'] = np.where(gs_ / g_ >= SP_GS_SHARE, 'SP', 'RP')
    z = {k: peer_z(pool, 'TBF', 'Age', s, flip=f, by=('lvl', 'role')) for k, s, f in
         (('zKBB', 'K-BB%', False), ('zSw', 'SwStr%', False), ('zxFIP', 'xFIP', True))}
    rawz_p = raw_z(pool, 'TBF', 'K-BB%')
    tr = pd.read_csv(os.path.join(D, 'tracked_pitchers.csv'))
    tr = tr[tr.level == 'AAA'].set_index('mlbId')
    mlb = mlb_context('pitcher')
    prev_p = line_2025('pit')
    rows = {'SP': [], 'RP': []}
    for mid, g in P.groupby('mlbId'):
        p = pick_primary(g, 'TBF', MIN_TBF)
        c = g[g.Level == 'Combined']
        tot = c.iloc[0] if len(c) else p
        # role: the sheet's SP / RP label when it has one, else GS / G
        if str(p.Pos).endswith(('SP', 'RP')):
            role = str(p.Pos)[-2:]
        else:   # MiLB plus the 2026 MLB line (the site's leaderboard row), so MLB starts count
            m0 = mlb.get(mid) or {}
            g_all = (tot.G or 0) + (m0.get('g') or 0)
            gs_all = (tot.GS or 0) + (m0.get('gs') or 0)
            role = 'SP' if g_all and gs_all / g_all >= SP_GS_SHARE else 'RP'
        rec = {cc: p[cc] for cc in ('mlbId', 'Name', 'Pos', 'PosSource', 'Throws', 'Age', 'Level', 'Team', 'AgeVsLvl',
                                    'G', 'GS', 'IP', 'TBF', 'ERA', 'FIP', 'xFIP', 'K%', 'BB%', 'K-BB%',
                                    'SwStr%', 'GB%')}
        a, b = z['zKBB'].get((p.Level, mid)), z['zSw'].get((p.Level, mid))
        rec['Score'] = np.nanmean([a, b]) if a is not None and b is not None else a
        rec['zKBB'], rec['zSwStr'], rec['zxFIP'] = a, b, z['zxFIP'].get((p.Level, mid))
        rec['rawZ'] = rawz_p.get((p.Level, mid))
        rec['AllLevels'] = c.Team.iloc[0] if len(c) else p.Level
        rec['TotalIP'] = tot.IP
        if mid in tr.index:
            t = tr.loc[mid]
            rec.update({'AAA_pitches': int(t.pitches), 'AAA_Stuff+': t.stuff, 'FB': t.fbType,
                        'FBvelo': t.fbVelo, 'FBmax': t.fbMax})
        l25 = prev_p.get(mid)
        if l25:
            rec.update({'Levels_2025': l25[0], 'IP_2025': l25[1], 'K-BB%_2025': round(l25[2] * 100, 1)})
        m = mlb.get(mid)
        if m:
            rec.update({'MLB_IP': m.get('ip'), 'MLB_Stuff+': m.get('stuffScore'), 'MLB_hpERA': m.get('hpERA'),
                        'MLB_xFIP': m.get('xFIP'), 'MLB_hpWAR': m.get('hpWAR')})
        rec['LastOrg'], rec['Transactions'] = p.LastOrg, p.Transactions
        why = []
        if p.Level in ('CPX', 'DSL') and p.TBF >= MIN_TBF and (rec['rawZ'] or 0) >= LOW_Z:
            why.append(f'untested: K-BB% {rec["rawZ"]:.1f} SD above the {p.Level} mean')
        st, n = rec.get('AAA_Stuff+'), rec.get('AAA_pitches', 0)
        if st is not None and n >= 300 and st >= (STUFF_SP if role == 'SP' else STUFF_RP):
            why.append(f'untested: AAA Stuff+ {st:.0f}')
        # the velo route reads the all-levels K% and needs the full sample
        if (role == 'RP' and rec.get('FBvelo', 0) >= VELO_RP and tot.TBF >= MIN_TBF
                and tot['K%'] >= VELO_RP_K):
            why.append(f'untested: {rec["FB"]} {rec["FBvelo"]:.1f} mph with K% {tot["K%"]:.1f} (all levels)')
        rec['Why'] = '; '.join(why)
        rec['_keep'] = bool(why) and mid not in drop
        rows[role].append(rec)
    out['starters'] = pd.DataFrame(rows['SP'])
    out['relievers'] = pd.DataFrame(rows['RP'])

    mlb_ids = {}
    for sd in ('bat', 'pit'):
        L0 = pd.DataFrame(json.load(open(os.path.join(D, 'backtest', f'2026_{sd}_L0.json'))))
        w = pd.to_numeric(L0['PA' if sd == 'bat' else 'TBF'], errors='coerce')
        mlb_ids[sd] = set(L0.loc[(w > 0) & L0.xMLBAMID.notna(), 'xMLBAMID'].astype(int))
    pb = pd.read_csv(os.path.join(D, 'projections_bat.csv')).set_index('mlbId')
    pp = pd.read_csv(os.path.join(D, 'projections_pit.csv')).set_index('mlbId')
    for name, df in out.items():
        bat = name == 'position_players'
        pj = pb if bat else pp
        if bat:   # two seasons out, bat + position, on his own level's scale (per Wally 2026-11-06)
            key, hi, unit = 'proj2_value_LVL', True, 'bat + position runs two seasons out'
            pcols = ['proj2_value_LVL', 'proj2_wRC+_LVL', 'proj2_wRC+_LVL_2026only', 'proj2_posRuns',
                     'posPrimary', 'proj2_wRC+_MLB', 'proj1_wRC+_LVL']
        else:     # next season (age adds nothing for pitchers), on his own level's scale
            key, hi, unit = 'proj1_RA9_LVL', False, 'RA9 next season'
            pcols = ['proj1_RA9_LVL', 'proj1_K-BB%_LVL', 'proj2_RA9_LVL', 'proj1_RA9_MLB']
        df = df.join(pj[pcols + ['maxLvl', 'projNote']], on='mlbId')
        # cohort = highest minor league level reached; MaxLevel shows MLB when he played there
        df['primLvl'] = df.maxLvl.fillna(df.Level)
        mlb26 = mlb_ids['bat' if bat else 'pit']
        df['MaxLevel'] = np.where(df.mlbId.isin(mlb26), 'MLB', df.primLvl)
        # the projection route: top TOP_SHARE of this list's free agents AT EACH LEVEL, so a
        # young A-ball player competes with A-ball players (depth view). A convention, not measured.
        live = df[~df.mlbId.isin(drop) & df[key].notna()]
        rank = live.groupby('primLvl')[key].rank(ascending=not hi, method='min')
        size = live.groupby('primLvl')[key].transform('size')
        df['LevelRank'] = (rank.astype(int).astype(str) + ' of ' + size.astype(str)).reindex(df.index)
        top = (rank <= np.ceil(size * TOP_SHARE)).reindex(df.index).fillna(False).astype(bool)
        df.loc[top, 'Why'] = (f'top {int(TOP_SHARE * 100)}% at level on {unit}; ' + df.loc[top, 'Why']).str.rstrip('; ')
        df['_keep'] = (top | (df.Why != '')) & ~df.mlbId.isin(drop)
        keep = df[df._keep].drop(columns=['_keep', 'Score', 'rawZ', 'LastOrg', 'Transactions', 'maxLvl']
                                 + [c for c in df.columns if c.startswith('z')]).copy()
        keep['_r'] = keep.primLvl.map(RANK).fillna(9)
        keep = keep.sort_values(['_r', key], ascending=[True, not hi], na_position='last')
        keep = keep.rename(columns={'Level': 'StatsLevel', 'primLvl': 'CohortLevel'})
        for c in pcols:
            if c == 'posPrimary':
                continue
            keep[c] = keep[c].astype(float)
            keep[c] = (keep[c] * 100).round(1) if 'K-BB%' in c else keep[c].round(1 if bat else 2)
        for c in ('AAA_xwOBA', 'MLB_xwOBA'):
            if c in keep:
                keep[c] = keep[c].map(lambda v: '' if pd.isna(v) else f'{v:.3f}'.lstrip('0'))
        for c in ('AAA_Stuff+', 'MLB_Stuff+'):
            if c in keep:
                keep[c] = keep[c].map(lambda v: '' if pd.isna(v) else int(np.floor(v + 0.5)))
        for c in ('AAA_EV90', 'AAA_Chase%', 'AAA_ZCon%', 'FBvelo', 'MLB_hpERA', 'MLB_xFIP', 'MLB_hpWAR'):
            if c in keep:
                keep[c] = keep[c].astype(float).round(1 if c != 'MLB_hpERA' and c != 'MLB_xFIP' else 2)
        keep = keep.drop(columns='_r')
        path = os.path.join(DL, f'milb_fa_targets_{name}.csv')
        keep.to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
        print(f'{name}: {len(keep)} of {len(df)} kept; by cohort {keep.CohortLevel.value_counts().to_dict()}')
    print('dropped as signed / retired:', len(drop & set(H.mlbId) | drop & set(P.mlbId)))


if __name__ == '__main__':
    main()

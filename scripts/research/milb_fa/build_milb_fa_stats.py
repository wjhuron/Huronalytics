"""2026 minor league lines for every player on the released and elected-FA lists.

Reads data/_milb_fa/resolved.csv (resolve_ids.py). Pulls the FanGraphs
minor-league leaders endpoint once per level (1 AAA, 2 AA, 3 A+, 4 A, 7 CPX,
8 DSL) and once for level 0, FanGraphs' own all-levels line, which becomes the
Combined row for a player with two or more levels. Position comes from
Wally's 2026/27 offseason sheet (sheet_positions.py) and, for a player not on
it, from FanGraphs. Pitchers get the pitching line, everyone else the batting
line; a player with no line on his own side falls back to the other side and
says so in Note. A player
with no line on either side is left out.

Age is the baseball age on 2026-06-30 from the MLB person record. AgeVsLvl is
that age minus the PA- (hitters) or TBF- (pitchers) weighted mean FanGraphs age
of everyone at the level; the Combined row carries the PA/TBF-weighted mean of
the player's level values.

Writes ~/Downloads/milb_fa_2026_hitters.csv and milb_fa_2026_pitchers.csv.

    python3 scripts/research/milb_fa/build_milb_fa_stats.py
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline import fg_overrides as F  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
OUT = os.path.expanduser('~/Downloads')
SEASON = 2026
LEVELS = {1: 'AAA', 2: 'AA', 3: 'A+', 4: 'A', 7: 'CPX', 8: 'DSL'}

# FanGraphs column -> output column. Picked for description or prediction;
# counting stats only where they carry the sample or a skill (HR, SB).
BAT = {'G': 'G', 'PA': 'PA', 'HR': 'HR', 'SB': 'SB', 'CS': 'CS',
       'AVG': 'AVG', 'OBP': 'OBP', 'SLG': 'SLG', 'ISO': 'ISO', 'BABIP': 'BABIP',
       'wOBA': 'wOBA', 'wRC+': 'wRC+', 'BB%': 'BB%', 'K%': 'K%', 'SwStr%': 'SwStr%',
       'GB%': 'GB%', 'FB%': 'FB%', 'IFFB%': 'IFFB%', 'Pull%': 'Pull%', 'HR/FB': 'HR/FB',
       'Spd': 'Spd', 'wBsR': 'wBsR'}
PIT = {'G': 'G', 'GS': 'GS', 'IP': 'IP', 'TBF': 'TBF',
       'ERA': 'ERA', 'FIP': 'FIP', 'xFIP': 'xFIP',
       'K%': 'K%', 'BB%': 'BB%', 'K-BB%': 'K-BB%', 'SwStr%': 'SwStr%',
       'GB%': 'GB%', 'HR/9': 'HR/9', 'HR/FB': 'HR/FB', 'BABIP': 'BABIP', 'LOB%': 'LOB%'}
PCT = {'BB%', 'K%', 'SwStr%', 'GB%', 'FB%', 'IFFB%', 'Pull%', 'HR/FB', 'K-BB%', 'LOB%', 'Str%'}
DEC3 = {'AVG', 'OBP', 'SLG', 'ISO', 'BABIP', 'wOBA'}


def pull(stats, level):
    url = (f'{F.FG_MILB_API}?pos=all&level={level}&lg=&stats={stats}&qual=0&type=0'
           f'&season={SEASON}&seasonEnd={SEASON}&org=&ind=0&splitTeam=false'
           f'&pageitems=10000&pagenum=1')
    rows = F._http_get_json(url, timeout=120)
    if not isinstance(rows, list) or len(rows) < 300:
        sys.exit(f'FanGraphs {stats} level {level}: got {type(rows).__name__} '
                 f'{len(rows) if isinstance(rows, list) else ""}; nothing written.')
    df = pd.DataFrame(rows)
    df = df[df['xMLBAMID'].notna()].copy()
    df['mlbId'] = df['xMLBAMID'].astype(int)
    if df['mlbId'].duplicated().any():
        sys.exit(f'FanGraphs {stats} level {level}: duplicate ids; nothing written.')
    df['lvl'] = level
    return df


def people(ids):
    out = {}
    ids = sorted(ids)
    for i in range(0, len(ids), 150):
        chunk = ','.join(map(str, ids[i:i + 150]))
        with urllib.request.urlopen(f'https://statsapi.mlb.com/api/v1/people?personIds={chunk}',
                                    timeout=120) as r:
            for p in json.load(r)['people']:
                out[p['id']] = p
    missing = set(ids) - set(out)
    if missing:
        sys.exit(f'MLB people lookup missed {len(missing)} ids; nothing written.')
    return out


def baseball_age(birth):
    y, m, d = (int(x) for x in birth.split('-'))
    return SEASON - y - (1 if (m, d) > (6, 30) else 0)


def ip_outs(ip):
    ip = float(ip)
    return int(ip) * 3 + int(round((ip - int(ip)) * 10))


def main():
    tx = pd.read_csv(os.path.join(D, 'resolved.csv'), dtype={'mlbId': 'Int64'})
    if tx['mlbId'].isna().any():
        print('skipping unresolved rows:', tx.loc[tx['mlbId'].isna(), 'Player'].tolist())
        tx = tx[tx['mlbId'].notna()]
    # not actually free agents (fa_check.py): dropped here, so nothing downstream sees them
    nf_path = os.path.join(D, 'not_free.csv')
    if not os.path.exists(nf_path):
        sys.exit(f'Missing {nf_path}. Run signing_status.py then fa_check.py first.')
    nf = pd.read_csv(nf_path)
    gone = set(nf.loc[nf.notFree, 'mlbId'])
    print(f'dropping {len(gone)} players who are not free agents (data/_milb_fa/not_free.csv)')
    tx = tx[~tx['mlbId'].isin(gone)]
    tx = tx.sort_values('Date')
    players = []
    for mid, g in tx.groupby('mlbId', sort=False):
        last = g.iloc[-1]
        players.append({'mlbId': int(mid), 'ListPos': last['Position'],
                        'Transactions': '; '.join(f"{r.Date} {r.source} ({r.Team}, {r.Level})"
                                                  for r in g.itertuples()),
                        'LastOrg': last['Team']})
    players = pd.DataFrame(players)
    ppl = people(players['mlbId'])
    players['Name'] = players['mlbId'].map(lambda i: ppl[i]['fullName'])
    players['Age'] = players['mlbId'].map(lambda i: baseball_age(ppl[i]['birthDate'])
                                          if ppl[i].get('birthDate') else np.nan)
    players['Bats'] = players['mlbId'].map(lambda i: (ppl[i].get('batSide') or {}).get('code'))
    players['Throws'] = players['mlbId'].map(lambda i: (ppl[i].get('pitchHand') or {}).get('code'))
    # Position: Wally's offseason sheet first (sheet_positions.py), else FanGraphs
    # (per Wally 2026-11-06). The Numbers list position is no longer read.
    sp = os.path.join(D, 'sheet_positions.csv')
    if not os.path.exists(sp):
        sys.exit(f'Missing {sp}. Run scripts/research/milb_fa/sheet_positions.py first.')
    sheet_pos = pd.read_csv(sp).set_index('mlbId')['SheetPos'].to_dict()

    lines = {}
    for stats in ('bat', 'pit'):
        frames = []
        for lvl in list(LEVELS) + [0]:
            frames.append(pull(stats, lvl))
            print(f'{stats} level {lvl}: {len(frames[-1])} rows')
        lines[stats] = pd.concat(frames, ignore_index=True)

    for stats, wcol in (('bat', 'PA'), ('pit', 'TBF')):
        L = lines[stats]
        L['w'] = pd.to_numeric(L[wcol], errors='coerce')
        L['fgAge'] = pd.to_numeric(L['Age'], errors='coerce')
        per = L[L['lvl'] != 0]
        ok = per['fgAge'].notna() & (per['w'] > 0)
        mean_age = (per[ok].assign(x=per['fgAge'] * per['w']).groupby('lvl')[['x', 'w']].sum()
                    .pipe(lambda t: t['x'] / t['w']))
        L['lvlMeanAge'] = L['lvl'].map(mean_age)
        print(stats, 'level mean ages', mean_age.round(2).to_dict())
        # The level-0 line must be the sum of the level lines.
        tot = per.groupby('mlbId')['w'].sum()
        comb = L[L['lvl'] == 0].set_index('mlbId')['w']
        bad = (comb - tot.reindex(comb.index)).abs() > 0
        if bad.any():
            print(f'WARNING {stats}: {bad.sum()} combined lines do not equal the sum of their '
                  f'levels in {wcol}, e.g. {list(comb[bad].index[:5])}')

    out = {'bat': [], 'pit': []}
    no_line, src_count = [], {'sheet': 0, 'FanGraphs': 0}
    for p in players.itertuples():
        mine_b = lines['bat'][lines['bat']['mlbId'] == p.mlbId]
        mine_p = lines['pit'][lines['pit']['mlbId'] == p.mlbId]
        has_b, has_p = (mine_b['lvl'] != 0).any(), (mine_p['lvl'] != 0).any()
        if p.mlbId in sheet_pos:
            pos, src = sheet_pos[p.mlbId], 'sheet'
            side = 'pit' if pos.endswith('P') else 'bat'
        else:
            src = 'FanGraphs'
            fg_p = mine_p[(mine_p['lvl'] != 0) & (mine_p['positionDB'] == 'P')]
            if len(fg_p):
                side, pos = 'pit', f'{p.Throws or ""}HP'
            elif has_b:
                b = mine_b[mine_b['lvl'] != 0].sort_values('w').iloc[-1]
                side, pos = 'bat', b['positionDB']
            else:
                side, pos = 'pit', f'{p.Throws or ""}HP'
        mine = mine_p if side == 'pit' else mine_b
        note = ''
        if not (has_p if side == 'pit' else has_b) and (has_b if side == 'pit' else has_p):
            note = (f'position {pos}, but FanGraphs has only a '
                    f'{"batting" if side == "pit" else "pitching"} line; that line is shown')
            side = 'bat' if side == 'pit' else 'pit'
            mine = mine_p if side == 'pit' else mine_b
        src_count[src] += 1
        base = {'mlbId': p.mlbId, 'Name': p.Name, 'Pos': pos, 'PosSource': src, 'Bats': p.Bats,
                'Throws': p.Throws, 'Age': p.Age, 'Transactions': p.Transactions,
                'LastOrg': p.LastOrg, 'Note': note}
        per = mine[mine['lvl'] != 0].sort_values('lvl')
        if per.empty:
            no_line.append(p.Name)   # no MiLB line: left out of the CSVs (per Wally 2026-11-06)
            continue
        cmap = BAT if side == 'bat' else PIT
        rel = []
        for r in per.itertuples():
            row = {**base, 'Level': LEVELS[r.lvl], 'Team': 'multiple teams' if r.Team.startswith('-')
                   else pd.Series([r.Team]).str.replace(r'<[^>]+>', '', regex=True).iloc[0]}
            row['AgeVsLvl'] = p.Age - r.lvlMeanAge if pd.notna(p.Age) else np.nan
            rel.append((row['AgeVsLvl'], r.w))
            for k, v in cmap.items():
                row[v] = per.loc[r.Index, k]
            if side == 'pit':
                row['Str%'] = per.loc[r.Index, 'Strikes'] / per.loc[r.Index, 'Pitches'] \
                    if per.loc[r.Index, 'Pitches'] else np.nan
            out[side].append(row)
        if len(per) > 1:
            c = mine[mine['lvl'] == 0]
            if c.empty:
                sys.exit(f'{p.Name}: {len(per)} levels but no FanGraphs combined line; nothing written.')
            c = c.iloc[0]
            row = {**base, 'Level': 'Combined', 'Team': ', '.join(LEVELS[l] for l in per['lvl'])}
            ws = sum(w for _, w in rel)
            row['AgeVsLvl'] = sum(a * w for a, w in rel) / ws if ws and pd.notna(p.Age) else np.nan
            for k, v in cmap.items():
                row[v] = c[k]
            if side == 'pit':
                row['Str%'] = c['Strikes'] / c['Pitches'] if c['Pitches'] else np.nan
            out[side].append(row)

    lead = ['mlbId', 'Name', 'Pos', 'PosSource', 'Bats', 'Throws', 'Age', 'Level', 'Team', 'AgeVsLvl']
    tail = ['LastOrg', 'Transactions', 'Note']
    for side, cmap, fname in (('bat', BAT, 'milb_fa_2026_hitters.csv'),
                              ('pit', PIT, 'milb_fa_2026_pitchers.csv')):
        cols = lead + list(cmap.values()) + (['Str%'] if side == 'pit' else []) + tail
        df = pd.DataFrame(out[side]).reindex(columns=cols)
        for c in cols:
            if c in ('mlbId', 'Name', 'Pos', 'PosSource', 'Bats', 'Throws', 'Level', 'Team',
                     'LastOrg', 'Transactions', 'Note', 'IP'):
                continue
            df[c] = pd.to_numeric(df[c], errors='coerce')
        # display: percents as 0-100 with one decimal, 3-decimal rates without the leading zero
        for c in PCT & set(cols):
            df[c] = (df[c] * 100).round(1)
        for c in DEC3 & set(cols):
            df[c] = df[c].map(lambda v: '' if pd.isna(v) else
                              (f'{v:.3f}'[1:] if 0 <= v < 1 else
                               ('-' + f'{-v:.3f}'[1:] if -1 < v < 0 else f'{v:.3f}')))
        for c in ('ERA', 'FIP', 'xFIP', 'HR/9', 'Spd', 'wBsR'):
            if c in df:
                df[c] = df[c].round(2)
        if 'wRC+' in df:
            df['wRC+'] = np.floor(df['wRC+'] + 0.5)
        df['AgeVsLvl'] = df['AgeVsLvl'].round(1)
        for c in ('Age', 'G', 'GS', 'PA', 'TBF', 'HR', 'SB', 'CS', 'wRC+'):
            if c in df:
                df[c] = df[c].astype('Int64')
        order = {'AAA': 0, 'AA': 1, 'A+': 2, 'A': 3, 'CPX': 4, 'DSL': 5, 'Combined': 6, 'none': 7}
        df = df.assign(_o=df['Level'].map(order)).sort_values(['Name', 'mlbId', '_o']).drop(columns='_o')
        path = os.path.join(OUT, fname)
        tmp = path + '.tmp'
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
        print(f'{fname}: {len(df)} rows, {df.mlbId.nunique()} players')
    print('position source:', src_count)
    print(f'{len(no_line)} players have no {SEASON} MiLB line and are left out')


if __name__ == '__main__':
    main()

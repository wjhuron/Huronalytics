"""The strict MiLB FA short list (per Wally 2026-11-07: the broad lists were far too loose).

Starts from the three target lists (build_targets.py) and keeps a player only when
EVERY gate for his group holds. The projection rank (top TOP within his cohort level)
is the backtested part; every other gate is a CONVENTION set by hand for a strict
first cut, not a measured value:

  AAA cohort pitchers   K-BB% >= 17% (RP) / 14% (SP), and Stuff+ >= 100 (RP) / 97 (SP):
                        MLB Stuff+ when he threw 10+ MLB innings, else AAA Stuff+ on 300+ pitches
  AA / A+ / A pitchers  K-BB% >= 18% and SwStr% >= 13%; age <= 26 at AA, <= 24 below
  AAA cohort hitters    projected MLB wRC+ two seasons out >= 85 (>= 80 at C, SS, CF)
  AA hitters            age <= 24 and projected AA wRC+ two seasons out >= 115
  A+ / A hitters        age <= 23 and projected wRC+ at level two seasons out >= 120
  AA and lower hitters  also a 2026 wRC+ of 100 or better at the stat level (2026 must carry it)

MLB 2026 is read from the MLB Stats API by id (games played, hitting or pitching), so a
player with an MLB game and no PA still counts; the line itself comes from the site leaderboard.
Writes ~/Downloads/milb_fa_shortlist.csv and the doc HTML to the path given as argv[1].

    python3 scripts/research/milb_fa/build_short_list.py /path/to/doc.html
"""
import html
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

DL = os.path.expanduser('~/Downloads')
TOP = 0.10
LOW = {'AA': 26, 'A+': 24, 'A': 24}
HIT_AGE = {'AA': 24, 'A+': 23, 'A': 23}
HIT_LVL_BAR = {'AA': 115, 'A+': 120, 'A': 120}


def pct(rank):
    if not isinstance(rank, str):   # no projection (an untested route only): never passes the rank gate
        return np.nan
    a, b = rank.split(' of ')
    return int(a) / int(b)


def mlb_games(ids):
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), 100):
        u = ('https://statsapi.mlb.com/api/v1/people?personIds=' + ','.join(map(str, ids[i:i + 100]))
             + '&hydrate=stats(group=[hitting,pitching],type=[season],season=2026,sportId=1)')
        with urllib.request.urlopen(u, timeout=60) as r:
            for p in json.load(r)['people']:
                g = {}
                for st in p.get('stats', []):
                    grp = st.get('group', {}).get('displayName')
                    for s in st['splits']:
                        if s.get('team') is None or 'numTeams' in s:   # the season total row
                            g[grp] = max(g.get(grp, 0), s['stat'].get('gamesPlayed', 0))
                        else:
                            g.setdefault(grp, s['stat'].get('gamesPlayed', 0))
                out[p['id']] = g
    if len(out) < len(ids):
        sys.exit(f'MLB API returned {len(out)} of {len(ids)} people; nothing written.')
    return out


def fmt(v, d=1, lead=True):
    if pd.isna(v):
        return ''
    s = f'{v:.{d}f}'
    return s if lead or not s.startswith('0.') else s[1:]


sp = pd.read_csv(os.path.join(DL, 'milb_fa_targets_starters.csv')).assign(Role='SP')
rp = pd.read_csv(os.path.join(DL, 'milb_fa_targets_relievers.csv')).assign(Role='RP')
hb = pd.read_csv(os.path.join(DL, 'milb_fa_targets_position_players.csv'))
games = mlb_games(set(sp.mlbId) | set(rp.mlbId) | set(hb.mlbId))
keep = {}

P = pd.concat([sp, rp], ignore_index=True)
P['pct'] = P.LevelRank.map(pct)
P['mlbG'] = P.mlbId.map(lambda i: games[i].get('pitching', 0))
P['MaxLevel'] = np.where(P.mlbG > 0, 'MLB', P.MaxLevel.where(P.MaxLevel != 'MLB', P.CohortLevel))
P['Stuff'] = np.where(P.MLB_IP.fillna(0) >= 10, P['MLB_Stuff+'],
                      np.where(P.AAA_pitches.fillna(0) >= 300, P['AAA_Stuff+'], np.nan))
P['StuffSrc'] = np.where(P.MLB_IP.fillna(0) >= 10, 'MLB', np.where(P.AAA_pitches.fillna(0) >= 300, 'AAA', ''))
aaa = P.CohortLevel == 'AAA'
ok_aaa = aaa & (P.pct <= TOP) & np.where(P.Role == 'RP', (P['K-BB%'] >= 17) & (P.Stuff >= 100),
                                         (P['K-BB%'] >= 14) & (P.Stuff >= 97))
ok_low = (~aaa & (P.pct <= TOP) & (P['K-BB%'] >= 18) & (P['SwStr%'] >= 13)
          & (P.Age <= P.CohortLevel.map(LOW)))
keep['SP'] = P[(ok_aaa | ok_low) & (P.Role == 'SP')]
keep['RP'] = P[(ok_aaa | ok_low) & (P.Role == 'RP')]

H = hb.copy()
H['pct'] = H.LevelRank.map(pct)
H['mlbG'] = H.mlbId.map(lambda i: max(games[i].get('hitting', 0), games[i].get('fielding', 0)))
H['MaxLevel'] = np.where(H.mlbG > 0, 'MLB', H.MaxLevel.where(H.MaxLevel != 'MLB', H.CohortLevel))
prem = H.posPrimary.isin(['C', 'SS', 'CF'])
ok_aaa = (H.CohortLevel == 'AAA') & (H.pct <= TOP) & (H['proj2_wRC+_MLB'] >= np.where(prem, 80, 85))
ok_low = ((H.CohortLevel != 'AAA') & (H.pct <= TOP) & (H.Age <= H.CohortLevel.map(HIT_AGE))
          & (H['proj2_wRC+_LVL'] >= H.CohortLevel.map(HIT_LVL_BAR)) & (H['wRC+'] >= 100))
keep['POS'] = H[ok_aaa | ok_low]

order = {'AAA': 0, 'AA': 1, 'A+': 2, 'A': 3}
rows = []
for g, d in keep.items():
    d = d.assign(_o=d.CohortLevel.map(order)).sort_values(['_o', 'pct'])
    for r in d.itertuples():
        rows.append((g, r))
out = pd.DataFrame([{**{k: getattr(r, k) for k in ('mlbId', 'Name', 'Age', 'MaxLevel', 'CohortLevel', 'LevelRank')},
                     'Group': g} for g, r in rows])
out.to_csv(os.path.join(DL, 'milb_fa_shortlist.csv'), index=False)
for g, d in keep.items():
    print(g, len(d), d.CohortLevel.value_counts().to_dict(), 'MLB 2026:', int((d.MaxLevel == 'MLB').sum()))
    cols = ['Name', 'Age', 'MaxLevel', 'CohortLevel', 'LevelRank']
    print(d[cols + (['K-BB%', 'Stuff', 'StuffSrc', 'MLB_IP'] if g != 'POS' else ['posPrimary', 'wRC+', 'proj2_wRC+_MLB', 'proj2_wRC+_LVL', 'MLB_PA'])].to_string())

# ---------- the doc ----------
e = html.escape


# itertuples mangles names with % and +, so build the tables from plain dicts instead
def table(d, spec):
    t = ['<table border="1" cellpadding="3"><tr>' + ''.join(f'<th>{e(h)}</th>' for h, _ in spec) + '</tr>']
    for _, r in d.assign(_o=d.CohortLevel.map(order)).sort_values(['_o', 'pct']).iterrows():
        t.append('<tr>' + ''.join(f'<td>{e(str(f(r)))}</td>' for _, f in spec) + '</tr>')
    return '\n'.join(t) + '</table>'


def mlb_pit(r):
    if r.MaxLevel != 'MLB':
        return ''
    s = f'{r.MLB_IP:g} IP' if pd.notna(r.MLB_IP) else f'{int(r.mlbG)} G'
    if pd.notna(r['MLB_Stuff+']):
        s += f', Stuff+ {int(np.floor(r["MLB_Stuff+"] + 0.5))}'
    if pd.notna(r.MLB_hpERA):
        s += f', hpERA {r.MLB_hpERA:.2f}'
    return s


def mlb_hit(r):
    if r.MaxLevel != 'MLB':
        return ''
    if pd.isna(r.MLB_PA):
        return f'{int(r.mlbG)} G, no PA'
    s = f'{int(r.MLB_PA)} PA'
    if pd.notna(r['MLB_wRC+']):
        s += f', wRC+ {int(np.floor(r["MLB_wRC+"] + 0.5))}'
    return s


PSPEC = [('Name', lambda r: r.Name), ('Throws', lambda r: r.Throws), ('Age', lambda r: r.Age),
         ('Max level 2026', lambda r: r.MaxLevel), ('Ranked among', lambda r: f'{r.CohortLevel} FAs'),
         ('Rank', lambda r: r.LevelRank), ('IP (stat level)', lambda r: f'{r.IP:g} ({r.StatsLevel})'),
         ('K-BB%', lambda r: fmt(r['K-BB%'])), ('SwStr%', lambda r: fmt(r['SwStr%'])),
         ('xFIP', lambda r: fmt(r.xFIP, 2)),
         ('Stuff+', lambda r: f'{int(np.floor(r.Stuff + 0.5))} ({r.StuffSrc})' if pd.notna(r.Stuff) else ''),
         ('FB velo', lambda r: fmt(r.FBvelo)), ('Proj RA9 at level', lambda r: fmt(r.proj1_RA9_LVL, 2)),
         ('MLB 2026', mlb_pit)]
HSPEC = [('Name', lambda r: r.Name),
         ('Pos', lambda r: r.posPrimary if isinstance(r.posPrimary, str) else r.Pos), ('Age', lambda r: r.Age),
         ('Max level 2026', lambda r: r.MaxLevel), ('Ranked among', lambda r: f'{r.CohortLevel} FAs'),
         ('Rank', lambda r: r.LevelRank), ('PA (stat level)', lambda r: f'{int(r.PA)} ({r.StatsLevel})'),
         ('wRC+', lambda r: int(r['wRC+'])), ('K%', lambda r: fmt(r['K%'])), ('ISO', lambda r: fmt(r.ISO, 3, False)),
         ('2025 wRC+', lambda r: '' if pd.isna(r['wRC+_2025']) else f"{int(r['wRC+_2025'])} ({r.Levels_2025})"),
         ('Proj wRC+ at level, 2027-28', lambda r: fmt(r['proj2_wRC+_LVL'], 0)),
         ('Proj MLB wRC+, 2027-28', lambda r: fmt(r['proj2_wRC+_MLB'], 0)), ('MLB 2026', mlb_hit)]

allp = pd.concat([keep['SP'], keep['RP']])
mlb_names = sorted(set(allp.loc[allp.MaxLevel == 'MLB', 'Name']) | set(keep['POS'].loc[keep['POS'].MaxLevel == 'MLB', 'Name']))
n = sum(len(d) for d in keep.values())
doc = f"""<h1>MiLB free agents: strict short list</h1>
<p>{n} players out of 1,226 free agents with a 2026 minor league line: {len(keep['SP'])} starter{'s' if len(keep['SP']) != 1 else ''}, {len(keep['RP'])} relievers and {len(keep['POS'])} position players. Each player must pass every gate for his group. The lists are sorted by level, then by rank.</p>
<h2>How a player gets on</h2>
<ul>
<li><b>Ranked among</b> is the highest minor league level the player reached in 2026. He competes only with free agents at that level. MLB players rank with the AAA group.</li>
<li><b>Rank</b> is the backtested projection, top 10% only. It uses 2026 at every level translated to the AAA scale, the 2025 season for hitters, and age. Five replicate seasons, 2021-2026, all out of sample.</li>
<li><b>AAA pitchers</b> also need K-BB% of 17% (RP) or 14% (SP) and Stuff+ of 100 (RP) or 97 (SP). Stuff+ is the MLB value after 10+ MLB innings, else the AAA value on 300+ pitches.</li>
<li><b>AA and lower pitchers</b> need K-BB% of 18% and SwStr% of 13%, at age 26 or under at AA and 24 or under below.</li>
<li><b>AAA hitters</b> need a projected MLB wRC+ of 85 two seasons out, or 80 at C, SS and CF.</li>
<li><b>AA and lower hitters</b> need age 24 or under at AA (23 below) and a projected wRC+ at level of 115 at AA (120 below). The 2026 line itself must be at least league average (wRC+ 100), so a strong 2025 cannot carry a weak 2026.</li>
<li>The K-BB%, Stuff+, wRC+ and age bars are conventions set by hand for a strict cut. They are not measured values. The rank is the measured part.</li>
</ul>
<h2>Starters</h2>
{table(keep['SP'], PSPEC)}
<h2>Relievers</h2>
{table(keep['RP'], PSPEC)}
<h2>Position players</h2>
{table(keep['POS'], HSPEC)}
<h2>On this list and in MLB in 2026</h2>
<p>{len(mlb_names)} players: {e(', '.join(mlb_names))}. The MLB 2026 column gives each line from the site leaderboard.</p>
<p>Full broad lists: milb_fa_targets_*.csv in Downloads. This short list: milb_fa_shortlist.csv.</p>
"""
with open(sys.argv[1], 'w') as f:
    f.write(doc)
print('doc chars', len(doc), 'MLB 2026 players on the list:', mlb_names)

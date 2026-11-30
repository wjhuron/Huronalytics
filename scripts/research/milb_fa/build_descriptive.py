"""Descriptive MiLB FA list: how each free agent did AT HIS LEVEL in 2026, with no
projection (per Wally 2026-11-07; the predictive doc is build_short_list.py).

Each player is read at his stat level: the highest 2026 level with 100+ PA / 75+ TBF.
Every percentile is against EVERYONE FanGraphs lists at that level with 50+ PA / TBF,
pitchers against the same role (GS / G >= 0.5 at the level = SP), so it describes the
season, not the free-agent pool.

  hitters:  rank = wRC+ percentile at level
  pitchers: rank = mean of the K-BB%, xFIP and ERA percentiles at level (skill, a
            batted-ball-neutral run estimate, and actual runs), equal weights
A player is listed when his rank is in the top third of his level. The equal weights
and the top-third line are CONVENTIONS for a broad descriptive list, not measured.
Age and age vs level (years from the level's PA / TBF-weighted mean age) are shown, not
used. Writes ~/Downloads/milb_fa_descriptive_{hitters,pitchers}.csv and the doc HTML to argv[1].

    python3 scripts/research/milb_fa/build_descriptive.py /path/to/doc.html
"""
import html
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def mlb_games(ids):
    """{mlbId: {'hitting': G, 'pitching': G}} for 2026 MLB, from the MLB Stats API by id
    (the same read as build_short_list.py, copied: that script runs on import)."""
    import urllib.request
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
                    for sp in st['splits']:
                        s = sp['stat']
                        if s.get('gamesPlayed', 0) >= g.get(grp, 0):
                            g[grp] = s.get('gamesPlayed', 0)
                            g[grp + '_PA'] = s.get('plateAppearances')
                            g[grp + '_IP'] = s.get('inningsPitched')
                out[p['id']] = g
    if len(out) < len(ids):
        sys.exit(f'MLB API returned {len(out)} of {len(ids)} people; nothing written.')
    return out

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
D = os.path.join(ROOT, 'data', '_milb_fa')
DL = os.path.expanduser('~/Downloads')
LEVELS = {1: 'AAA', 2: 'AA', 3: 'A+', 4: 'A', 7: 'CPX', 8: 'DSL'}
RANK = {v: i for i, v in enumerate(LEVELS.values())}
MIN = {'bat': 100, 'pit': 75}
POOL_MIN = 50
TOP = 1 / 3          # top third of the level (Wally's own examples, Robaina at AA, sit just inside it)
e = html.escape


def pool(side):
    fr = []
    for code, name in LEVELS.items():
        f = pd.DataFrame(json.load(open(os.path.join(D, f'_fg_{side}_{code}.json'))))
        f = f[f.xMLBAMID.notna()].assign(mlbId=lambda t: t.xMLBAMID.astype(int), Level=name)
        fr.append(f)
    f = pd.concat(fr, ignore_index=True)
    w = 'PA' if side == 'bat' else 'TBF'
    for c in ('PA', 'TBF', 'G', 'GS', 'wRC+', 'K-BB%', 'xFIP', 'ERA', 'Age'):
        if c in f:
            f[c] = pd.to_numeric(f[c], errors='coerce')
    f['w'] = f[w]
    if side == 'pit':
        f['role'] = np.where(f.GS / f.G >= 0.5, 'SP', 'RP')
    return f


def pctl(pool_vals, v, higher_better):
    """Share of the level pool below v (above v when lower is better), 0-100."""
    a = pool_vals[~np.isnan(pool_vals)]
    if np.isnan(v) or not len(a):
        return np.nan
    return 100 * ((a < v).mean() + 0.5 * (a == v).mean()) if higher_better else \
        100 * ((a > v).mean() + 0.5 * (a == v).mean())


def stat_level(g, w, n):
    lv = g[g.Level.isin(RANK)].assign(_r=lambda t: t.Level.map(RANK))
    ok = lv[lv[w] >= n]
    return ok.sort_values('_r').iloc[0] if len(ok) else None


def build(side):
    P = pool(side)
    mean_age = P[P.w > 0].groupby('Level').apply(lambda t: np.average(t.Age.dropna(), weights=t.loc[t.Age.notna(), 'w']))
    fa = pd.read_csv(os.path.join(DL, f'milb_fa_2026_{"hitters" if side == "bat" else "pitchers"}.csv'))
    w = 'PA' if side == 'bat' else 'TBF'
    rows = []
    for mid, g in fa.groupby('mlbId'):
        p = stat_level(g, w, MIN[side])
        if p is None:
            continue
        rec = p.to_dict()
        rec['AgeVsLvl'] = p.Age - mean_age[p.Level]
        lv = g[g.Level.isin(RANK)].assign(_r=lambda t: t.Level.map(RANK)).sort_values('_r')
        rec['_maxMiLB'] = lv.Level.iloc[0]
        rec['_milbLevels'] = ', '.join(f"{r.Level} ({int(r.PA)} PA)" if side == 'bat' else f"{r.Level} ({r.IP} IP)"
                                       for r in lv.itertuples())
        if side == 'bat':
            pl = P[(P.Level == p.Level) & (P.w >= POOL_MIN)]
            rec['wRC+ pctl'] = pctl(pl['wRC+'].values, p['wRC+'], True)
            rec['score'] = rec['wRC+ pctl']
        else:
            pos = str(p.Pos)
            role = pos[-2:] if pos.endswith(('SP', 'RP')) else ('SP' if p.G and p.GS / p.G >= 0.5 else 'RP')
            rec['Role'] = role
            pl = P[(P.Level == p.Level) & (P.w >= POOL_MIN) & (P.role == role)]
            rec['K-BB% pctl'] = pctl(pl['K-BB%'].values * 100, p['K-BB%'], True)
            rec['xFIP pctl'] = pctl(pl.xFIP.values, p.xFIP, False)
            rec['ERA pctl'] = pctl(pl.ERA.values, p.ERA, False)
            rec['score'] = np.nanmean([rec['K-BB% pctl'], rec['xFIP pctl'], rec['ERA pctl']])
            rec['poolN'] = len(pl)
        rows.append(rec)
    df = pd.DataFrame(rows)
    games = mlb_games(df.mlbId)
    grp = 'hitting' if side == 'bat' else 'pitching'
    df['MLB2026_G'] = df.mlbId.map(lambda i: games[i].get(grp, 0))
    # Max level and the level list include MLB when he played there (per Wally 2026-11-07).
    df['MaxLevel'] = np.where(df.MLB2026_G > 0, 'MLB', df._maxMiLB)
    mlb = df.mlbId.map(lambda i: (f"MLB ({games[i].get(grp + '_PA')} PA)" if side == 'bat'
                                  else f"MLB ({games[i].get(grp + '_IP')} IP)") if games[i].get(grp, 0) > 0 else '')
    df['Levels2026'] = [', '.join(x for x in (m, l) if x) for m, l in zip(mlb, df._milbLevels)]
    df = df.rename(columns={'Level': 'StatLevel'})
    df['Listed'] = df.score >= 100 * (1 - TOP)
    return df


H, Pt = build('bat'), build('pit')
lb = {s: {r['mlbId']: r for r in json.load(open(os.path.join(ROOT, 'data', f'{s}_leaderboard_rs.json')))
          if r['team'] not in ('ROC', 'AAA') and (r['team'].endswith('TM') or True)}
      for s in ('hitter', 'pitcher')}
for s, df in (('hitter', H), ('pitcher', Pt)):
    best = {}
    for r in json.load(open(os.path.join(ROOT, 'data', f'{s}_leaderboard_rs.json'))):
        if r['team'] in ('ROC', 'AAA'):
            continue
        if r['mlbId'] not in best or r['team'].endswith('TM'):
            best[r['mlbId']] = r
    if s == 'hitter':
        df['MLB 2026'] = df.mlbId.map(lambda i: (f"{best[i]['pa']} PA, wRC+ {int(np.floor(best[i]['wRCplus'] + 0.5))}"
                                                 if i in best and best[i].get('wRCplus') is not None else ''))
    else:
        df['MLB 2026'] = df.mlbId.map(lambda i: (f"{best[i]['ip']} IP, Stuff+ {int(np.floor(best[i]['stuffScore'] + 0.5))}"
                                                 if i in best and best[i].get('stuffScore') is not None else
                                                 (f"{best[i]['ip']} IP" if i in best else '')))
    df.loc[(df['MLB 2026'] == '') & (df.MLB2026_G > 0), 'MLB 2026'] = df.MLB2026_G.astype(str) + ' G'

for name, df in (('hitters', H), ('pitchers', Pt)):
    out = df[df.Listed].copy()
    out['_r'] = out.StatLevel.map(RANK)
    out = out.sort_values(['_r', 'score'], ascending=[True, False])
    drop = ['_r', '_maxMiLB', '_milbLevels', 'LastOrg', 'Transactions', 'Note', 'Listed', 'PosSource', 'MLB2026_G']
    if name == 'hitters':
        drop.append('score')     # same number as the wRC+ percentile
    out = out.drop(columns=[c for c in drop if c in out])
    lead = ['mlbId', 'Name', 'Pos', 'Role', 'Age', 'MaxLevel', 'StatLevel', 'Levels2026', 'MLB 2026', 'Team', 'AgeVsLvl']
    out = out[[c for c in lead if c in out] + [c for c in out if c not in lead]]
    p = os.path.join(DL, f'milb_fa_descriptive_{name}.csv')
    out.to_csv(p + '.tmp', index=False)
    os.replace(p + '.tmp', p)
    print(name, len(out), 'of', len(df), out.StatLevel.value_counts().to_dict(), 'MaxLevel', out.MaxLevel.value_counts().to_dict())


def f1(v, d=1):
    if pd.isna(v):
        return ''
    t = f'{v:.{d}f}'
    return t[1:] if t.lstrip('-').strip('0.') == '' else t   # no '-0.0'


def f3(v):
    return '' if pd.isna(v) else f'{v:.3f}'.lstrip('0') if v >= 0 else f'{v:.3f}'


def table(df, spec):
    t = ['<table border="1" cellpadding="3"><tr>' + ''.join(f'<th>{e(h)}</th>' for h, _ in spec) + '</tr>']
    for _, r in df.iterrows():
        t.append('<tr>' + ''.join(f'<td>{e(str(fn(r)))}</td>' for _, fn in spec) + '</tr>')
    return '\n'.join(t) + '</table>'


ip = lambda r: f'{r.IP}'
PSPEC = [('Name', lambda r: r.Name), ('Pos', lambda r: r.Pos), ('Age', lambda r: int(r.Age)),
         ('Age vs level', lambda r: f1(r.AgeVsLvl)), ('IP', ip), ('ERA', lambda r: f1(r.ERA, 2)),
         ('xFIP', lambda r: f1(r.xFIP, 2)), ('K-BB%', lambda r: f1(r['K-BB%'])), ('SwStr%', lambda r: f1(r['SwStr%'])),
         ('GB%', lambda r: f1(r['GB%'])),
         ('Pctl K-BB% / xFIP / ERA', lambda r: f"{f1(r['K-BB% pctl'], 0)} / {f1(r['xFIP pctl'], 0)} / {f1(r['ERA pctl'], 0)}"),
         ('Rank score', lambda r: f1(r.score, 0)), ('Max level', lambda r: r.MaxLevel), ('2026 levels', lambda r: r.Levels2026), ('MLB 2026', lambda r: r['MLB 2026'])]
HSPEC = [('Name', lambda r: r.Name), ('Pos', lambda r: r.Pos), ('Age', lambda r: int(r.Age)),
         ('Age vs level', lambda r: f1(r.AgeVsLvl)), ('PA', lambda r: int(r.PA)), ('AVG/OBP/SLG', lambda r: f'{f3(r.AVG)}/{f3(r.OBP)}/{f3(r.SLG)}'),
         ('wRC+', lambda r: int(r['wRC+'])), ('K%', lambda r: f1(r['K%'])), ('BB%', lambda r: f1(r['BB%'])),
         ('ISO', lambda r: f3(r.ISO)), ('SwStr%', lambda r: f1(r['SwStr%'])), ('SB', lambda r: int(r.SB) if pd.notna(r.SB) else ''),
         ('wRC+ pctl at level', lambda r: f1(r['wRC+ pctl'], 0)), ('Max level', lambda r: r.MaxLevel), ('2026 levels', lambda r: r.Levels2026),
         ('MLB 2026', lambda r: r['MLB 2026'])]

parts = ['<h1>MiLB free agents: 2026 performance at level (descriptive)</h1>',
         '<p>This doc describes how each free agent did in 2026 at his level. It does not project anything. '
         'The predictive doc is the strict short list. A player appears here when he finished in the top third of his level.</p>',
         '<h2>How to read it</h2><ul>'
         '<li>Each player is shown at his <b>stat level</b>: the highest 2026 level with 100+ PA or 75+ batters faced.</li>'
         '<li><b>Max level</b> is the highest level he played at in 2026, MLB included. <b>2026 levels</b> lists every level with his PA or IP there. '
         'The stat line and percentiles come from the stat level, which is the section he sits in.</li>'
         '<li>Every percentile is against <b>everyone</b> at that level with 50+ PA or batters faced, not only free agents. '
         'Pitchers are compared with the same role: starters with starters, relievers with relievers.</li>'
         '<li><b>Hitters</b> rank on wRC+ percentile at the level.</li>'
         '<li><b>Pitchers</b> rank on the mean of three percentiles: K-BB%, xFIP and ERA.</li>'
         '<li><b>Age vs level</b> is years older (positive) or younger (negative) than the level average. It is shown, not used in the rank.</li>'
         '<li>The equal weights and the top-third line are conventions for a broad list. They are not measured values.</li></ul>']
for title, df, spec, filt in (('Starters', Pt, PSPEC, lambda d: d.Role == 'SP'), ('Relievers', Pt, PSPEC, lambda d: d.Role == 'RP'),
                              ('Position players', H, HSPEC, lambda d: d.index == d.index)):
    d = df[df.Listed & filt(df)].copy()
    parts.append(f'<h2>{title} ({len(d)})</h2>')
    for lv in LEVELS.values():
        dl = d[d.StatLevel == lv].sort_values('score', ascending=False)
        if len(dl):
            parts.append(f'<h3>{lv} stat line ({len(dl)})</h3>' + table(dl, spec))
doc = '\n'.join(parts)
with open(sys.argv[1], 'w') as f:
    f.write(doc)
print('doc chars', len(doc))
for n in ('Julio Robaina', 'Nestor Lorant'):
    r = Pt[Pt.Name == n].iloc[0]
    print(n, r.StatLevel, r.Role, 'pctl', round(r['K-BB% pctl']), round(r['xFIP pctl']), round(r['ERA pctl']), 'score', round(r.score), 'listed', r.Listed)

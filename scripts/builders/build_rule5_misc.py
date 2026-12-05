"""The rows behind the Rule 5 Misc tabs: data/rule5_misc.json (2026-12-04, per Wally).

The players of the minor league phase Rule 5 list (data/_milb2026/rule5_minors_list.csv, the list
build_aaa_free_agents.py reads for the Triple-A tabs) who have tracked 2026 regular-season data BELOW Triple-A.
In the corpus that is two levels: Single-A, which is the Florida State League (10 clubs), and Rookie, the complex
league games that have tracking. One row for each (player, level); a player with both has two rows.

The ruler is the Florida State League:
  * an FSL row ranks inside the FSL pools (pitcher_pool_A.json, hitter_pool_A.json): pitchers against the pitchers
    at Savant's line of 1.25 batters per team game, hitters against every pool hitter, the rules of the Triple-A tabs.
  * Stuff+, Loc+ and FB velocity stay on the MLB scale and rank against the shipped MLB rows, on every row.
  * a row that is NOT in the FSL (level CPX) gets a rank on Stuff+ and Loc+ only; its other cells have no color.
  * BB+, SD+, CT+ and Process+ read 100 = the FSL average on every row (the MLB-scale grade over the FSL mean).
  * the pinned average row is the FSL.
There is no hdERA, hdERA+, Pitcher+, xwRC+ or MLB projection here: each needs a constant measured at the level, and
none exists below Triple-A.

Official lines: hitters from FanGraphs (level 4 = Single-A, level 7 = complex), pitchers from the MLB Stats API
(sportId 14, league FSL; sportId 16, leagues FCL and ACL). Both are cached in data/_milb2026/ (r5misc_*.json); delete
the cache files to pull again. The season endpoint gives one row for each pitcher at a level, so a pitcher who moved
between two Single-A leagues carries his combined line.

    .venv/bin/python scripts/builders/build_rule5_misc.py [--retag]
--retag (2026-12-04, per Wally) reads the MiLB2026 scratch tabs and grades their Single-A and complex-league rows on this
machine, on the tab's hand-made pitch types, with the code of the AAA builder's --retag (grade_new_tab). The grades go
to data/_milb2026/r5misc_retag.json (gitignored, the only copy); a run with no flag reads that file. A pitcher in it
takes his re-tagged Stuff+, Loc+ and FB velocity when the tab holds at least 90% of his pitches at the level
(RETAG_MIN_COVERAGE of the AAA builder). The FSL average row and the rulers stay on the feed pitch types.
Needs the four pools first, one at a time on this machine:
    PYTHONHASHSEED=0 .venv/bin/python scripts/research/cards/aaa_pitcher_pool.py --level Single-A
    PYTHONHASHSEED=0 .venv/bin/python scripts/research/cards/aaa_pitcher_pool.py --level Rookie
    PYTHONHASHSEED=0 .venv/bin/python scripts/research/cards/aaa_relative_grades.py --level Single-A
    PYTHONHASHSEED=0 .venv/bin/python scripts/research/cards/aaa_relative_grades.py --level Rookie
"""
import csv
import json
import os
import sys
import urllib.request
from datetime import date

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pipeline.compute import HITTER_INVERT_PCTL, floor_pctls, rank_in_quantiles  # noqa: E402
from pipeline.utils import PCTL_BF_PER_GAME_MLB, SP_GS_RATIO  # noqa: E402
from scripts.builders import build_aaa_free_agents as A  # noqa: E402
from scripts.builders import build_free_agents as B  # noqa: E402

DATA = os.path.join(ROOT, 'data')
M = os.path.join(DATA, '_milb2026')
OUT = os.path.join(DATA, 'rule5_misc.json')
LIST = os.path.join(M, 'rule5_minors_list.csv')
SEASON = B.BASE_SEASON
# corpus level tag -> (label on the row, is it the ruler level, FanGraphs level, MLB Stats API sportId, its leagues)
LEVELS = {'A': ('A (FSL)', True, 4, 14, ('FSL',)), 'CPX': ('CPX (not FSL)', False, 7, 16, ('FCL', 'ACL'))}
RULER = 'A'
# Columns of the Triple-A tabs that have no value below Triple-A (see the docstring).
P_KEYS = [k for k in A.P_KEYS if k not in ('hdERA', 'pitcherPlus')]
H_KEYS = A.H_KEYS
NOT_RULED_OK = ('stuffScore', 'locPlus')          # the only ranks a row outside the FSL carries
RETAG = os.path.join(M, 'r5misc_retag.json')
RETAG_FORMAT = 1
CORPUS_LEVEL = {'A': 'Single-A', 'CPX': 'Rookie'}
MIN_RULER = 50                                    # values a ruler needs, as on the Triple-A tabs


def _get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def _cached(path, pull):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f), True
    d = pull()
    with open(path + '.tmp', 'w') as f:
        json.dump(d, f)
    os.replace(path + '.tmp', path)
    return d, False


def fg_hitters(level):
    """{mlbId: FanGraphs line} of one minor league level."""
    def pull():
        from pipeline import fg_overrides as F
        q = (f'pos=all&level={level}&lg=&stats=bat&qual=0&type=0&season={SEASON}&seasonEnd={SEASON}'
             '&org=&ind=0&splitTeam=false&pageitems=10000&pagenum=1')
        rows = F._http_get_json(f'{F.FG_MILB_API}?{q}', timeout=60)
        if not isinstance(rows, list) or len(rows) < 200:
            sys.exit(f'FanGraphs level {level}: no usable answer. Nothing written.')
        return rows
    rows, was = _cached(os.path.join(M, f'r5misc_fg_bat_level{level}.json'), pull)
    print(f'FanGraphs hitters level {level}: {len(rows)} lines ({"cache" if was else "pulled"})')
    return {int(r['xMLBAMID']): r for r in rows if r.get('xMLBAMID')}


def pitcher_lines(sport, leagues):
    """{mlbId: official season line} of one level, the leagues named only."""
    def pull():
        d = _get(f'https://statsapi.mlb.com/api/v1/stats?stats=season&group=pitching&sportId={sport}&season={SEASON}'
                 '&playerPool=all&limit=5000&gameType=R')
        sp = d['stats'][0]['splits']
        if len(sp) < 200 or len(sp) != d['stats'][0].get('totalSplits'):
            sys.exit(f'MLB Stats API sportId {sport}: {len(sp)} of {d["stats"][0].get("totalSplits")} lines. Nothing written.')
        return [{'id': s['player']['id'], 'league': (s.get('league') or {}).get('name'), **s['stat']} for s in sp]
    rows, was = _cached(os.path.join(M, f'r5misc_lines_pitching_{sport}.json'), pull)
    print(f'official pitcher lines sportId {sport}: {len(rows)} ({"cache" if was else "pulled"})')
    return {r['id']: r for r in rows if r['league'] in leagues}


def birth_dates(ids):
    def pull():
        out = {}
        ids_ = sorted(ids)
        for i in range(0, len(ids_), 100):
            d = _get('https://statsapi.mlb.com/api/v1/people?personIds=' + ','.join(str(x) for x in ids_[i:i + 100]))
            for p in d['people']:
                out[str(p['id'])] = p.get('birthDate')
        return out
    path = os.path.join(M, 'r5misc_births.json')
    d, _was = _cached(path, pull)
    if any(str(i) not in d for i in ids):
        os.remove(path)
        d, _was = _cached(path, pull)
    return {int(k): v for k, v in d.items()}


def refresh_retag():
    """Grade the Single-A and Rookie regular-season rows of every scratch tab and rewrite the cache."""
    from pipeline.fetch import read_scratch_tab_pitches
    levels, notes = {t: {} for t in LEVELS}, []
    for tab in A.RETAG_TAB_ORDER:
        rows = read_scratch_tab_pitches(tab)
        for tag in LEVELS:
            got = A.grade_new_tab(rows, tab, level=CORPUS_LEVEL[tag])
            n = sum(e['n'] for e in got.values())
            ns = sum(1 for e in got.values() for x in e['g'] if x[1] is not None)
            notes.append(f'{tab} tab, {CORPUS_LEVEL[tag]}: {len(got)} pitchers, {n} pitches graded here ({ns} with a Stuff+)')
            if got:
                levels[tag][tab] = got
    with open(RETAG + '.tmp', 'w') as f:
        json.dump({'format': RETAG_FORMAT, 'read': date.today().isoformat(), 'levels': levels}, f, ensure_ascii=False)
    os.replace(RETAG + '.tmp', RETAG)
    for line in notes:
        print(line)
    print(f'   -> {os.path.relpath(RETAG, ROOT)}')


def load_retag():
    """{level tag: ({mlbId: means}, {mlbId: tab})} from the cache; empty when there is none."""
    if not os.path.exists(RETAG):
        print(f're-tagged grades: NO cache at {os.path.relpath(RETAG, ROOT)}; every grade is on the feed pitch types. Build it with --retag.')
        return {t: ({}, {}) for t in LEVELS}
    with open(RETAG) as f:
        d = json.load(f)
    if d.get('format') != RETAG_FORMAT:
        sys.exit(f'{RETAG} is format {d.get("format")}, not {RETAG_FORMAT}. Run with --retag. Nothing written.')
    out = {}
    for tag in LEVELS:
        merged, src = {}, {}
        for tab in A.RETAG_TAB_ORDER:                      # a pitcher on two tabs takes the last one, as on the AAA tabs
            for mid, e in (d['levels'][tag].get(tab) or {}).items():
                merged[mid], src[mid] = e, tab
        out[tag] = (A.retag_means(merged, {'stuff': {}, 'loc': {}}), src)
    print(f"re-tagged grades: cache read {d['read']}; " + ', '.join(f'{LEVELS[t][0]} {len(out[t][0])} pitchers' for t in LEVELS))
    return out


def era_of(ln):
    outs = ln.get('outs') or 0
    return 27.0 * ln['earnedRuns'] / outs if outs else None


def main():
    if '--retag' in sys.argv:
        refresh_retag()
    retag = load_retag()
    n_retag, retag_short = 0, []
    with open(LIST, encoding='utf-8-sig') as f:
        listed = {int(r['mlbId']): r for r in csv.DictReader(f) if (r.get('mlbId') or '').strip()}
    pool_p, pool_h = {}, {}
    for tag in LEVELS:
        for kind, store, fix in (('pitcher', pool_p, 'aaa_pitcher_pool.py'), ('hitter', pool_h, 'aaa_relative_grades.py')):
            p = os.path.join(M, f'{kind}_pool_{tag}.json')
            if not os.path.exists(p):
                lv = {'A': 'Single-A', 'CPX': 'Rookie'}[tag]
                sys.exit(f'{p} is missing; nothing written. Build it (alone on this machine): '
                         f'PYTHONHASHSEED=0 .venv/bin/python scripts/research/cards/{fix} --level {lv}')
            with open(p) as f:
                store[tag] = json.load(f)
    mlb_p = json.load(open(os.path.join(DATA, 'pitcher_leaderboard_rs.json')))
    mlb_p = mlb_p['data'] if isinstance(mlb_p, dict) else mlb_p
    fg = {tag: fg_hitters(LEVELS[tag][2]) for tag in LEVELS}
    pl = {tag: pitcher_lines(LEVELS[tag][3], LEVELS[tag][4]) for tag in LEVELS}
    births = birth_dates(set(listed))

    # ---- the FSL rulers
    rp, rh = pool_p[RULER], pool_h[RULER]
    tg = rp['meta']['teamGames']
    for mid, r in rp['pitchers'].items():
        ln = pl[RULER].get(int(mid))
        r['era'] = era_of(ln) if ln else None
    qual = [r for r in rp['pitchers'].values() if tg.get(r['club']) and (r.get('tbf') or 0) >= PCTL_BF_PER_GAME_MLB * tg[r['club']]]
    quant_p = {}
    for k in P_KEYS:
        v = [r[k] for r in qual if r.get(k) is not None]
        if len(v) >= MIN_RULER:
            quant_p[k] = [float(x) for x in np.percentile(v, np.arange(101))]
    rulers = {k: A.mlb_ruler(mlb_p, k) for k in A.MLB_RULED}
    inv_p = {k: A.low_is_good(mlb_p, k) for k in P_KEYS + list(A.MLB_RULED)}
    print(f'FSL pitcher ruler: {len(qual)} of {len(rp["pitchers"])} pitchers clear {PCTL_BF_PER_GAME_MLB} BF per team game; '
          f'ruled stats {sorted(quant_p)}; no ruler (under {MIN_RULER} values or no shipped rank), so no colour: '
          f'{sorted(k for k in P_KEYS if k not in quant_p or inv_p.get(k) is None)}')
    if len(qual) < MIN_RULER:
        print(f'   WARNING: under {MIN_RULER} qualified FSL pitchers. Only Stuff+, Loc+ and FB velocity carry a colour.')
    fg_r = {m: fg[RULER][int(m)] for m in rh if int(m) in fg[RULER]}           # FanGraphs lines of the FSL pool hitters
    quant_h = {}
    for k in H_KEYS:
        v = [r[k] for r in rh.values() if r.get(k) is not None]
        if len(v) >= MIN_RULER and k not in A.H_GRADES:
            quant_h[k] = [float(x) for x in np.percentile(v, np.arange(101))]
    for k, col in A.OFFICIAL.items():
        v = [l[col] for l in fg_r.values() if l.get(col) is not None]
        if len(v) >= MIN_RULER and k != 'pa':
            quant_h[k] = [float(x) for x in np.percentile(v, np.arange(101))]
    grade_mean, grade_q = {}, {}
    for k, src in A.H_GRADES.items():
        both = [(v[src], v.get('pa') or 0) for v in rh.values() if v.get(src) is not None]
        grade_mean[k] = sum(a * n for a, n in both) / sum(n for _a, n in both)
        grade_q[k] = [float(x) for x in np.percentile([a for a, _n in both], np.arange(101))]
    print(f'FSL hitter ruler: {len(rh)} pool hitters, {len(fg_r)} with a FanGraphs Single-A line; FSL grade means on the MLB scale: '
          + ', '.join(f'{k} {v:.1f}' for k, v in grade_mean.items()))

    # ---- the rows
    pitchers, hitters, no_line = [], [], []
    for tag, (label, ruled, _fgl, _sid, _lg) in LEVELS.items():
        for mid, x in listed.items():
            b = births.get(mid)
            base = {'mlbId': mid, 'team': x['Team'], 'faDate': None, 'faAge': B.baseball_age(b, SEASON + 1) if b else None,
                    'sheetPos': x['Pos'], 'sheetLevel': x['Level'], 'faStatus': 'Rule 5 eligible', 'level': label,
                    'inRulerLeague': ruled, 'listThrows': x.get('Throws') or None, 'listBats': x.get('Bats') or None}
            if x['Kind'] == 'Pitchers' and str(mid) in pool_p[tag]['pitchers']:
                s = pool_p[tag]['pitchers'][str(mid)]
                if s.get('throws') and x.get('Throws') and s['throws'] != x['Throws']:
                    sys.exit(f"{s['name']} ({mid}): the list says {x['Throws']}, the {tag} pool {s['throws']}. Nothing written.")
                ln = pl[tag].get(mid) or {}
                if not ln:
                    no_line.append(f"{s['name']} ({label})")
                row = dict(base, pitcher=s['name'], aaaClub=s['club'], throws=s.get('throws'), count=s.get('count'), faRole=x['Pos'],
                           g=ln.get('gamesPitched'), gs=ln.get('gamesStarted'),
                           ip=str(ln['inningsPitched']) if ln.get('inningsPitched') not in (None, '') else None)
                if (ln.get('gamesPitched') or 0) > 0:
                    row['faRole'] = 'SP' if (ln.get('gamesStarted') or 0) / ln['gamesPitched'] > SP_GS_RATIO else 'RP'
                for k in P_KEYS:
                    row[k] = s.get(k)
                row['era'] = era_of(ln) if ln else None
                for k, src in A.MLB_RULED.items():
                    row[k] = s.get(src)
                rt = retag[tag][0].get(str(mid))
                if rt and rt['graded'] < A.RETAG_MIN_COVERAGE * (s.get('count') or 0):
                    retag_short.append(f"{s['name']} {label} ({rt['graded']} of {s.get('count')} pitches graded)")
                    rt = None
                if rt:
                    row.update(stuffScorePool=row['stuffScore'], stuffScore=rt['stuff'], stuffSource=retag[tag][1][str(mid)] + ' tab',
                               stuffPitches=rt['graded'])
                    if rt['hasVelo']:
                        row.update(fbVeloPool=row['fbVelo'], fbVelo=rt['fbVelo'])
                    if rt.get('loc') is not None:
                        row.update(locPlusPool=row['locPlus'], locPlus=rt['loc'])
                    n_retag += 1
                for k in P_KEYS + list(A.MLB_RULED):
                    v = row.get(k)
                    if v is None or inv_p.get(k) is None or (not ruled and k not in NOT_RULED_OK):
                        continue
                    if k in A.MLB_RULED:
                        xs, ps = rulers[k]
                        row[k + '_pctl'] = int(np.floor(np.interp(v, xs, ps) + 0.5))
                    elif k in quant_p:
                        p = rank_in_quantiles(quant_p[k], v)
                        row[k + '_pctl'] = 100 - p if inv_p[k] else p
                pitchers.append(row)
            elif x['Kind'] == 'Hitters' and str(mid) in pool_h[tag]:
                s = pool_h[tag][str(mid)]
                official = fg[tag].get(mid)
                row = dict(base, hitter=s['name'], aaaClub=s['club'], position=x['Pos'], g=official.get('G') if official else None,
                           nSwings=s.get('nSwings'))
                for k in H_KEYS:
                    row[k] = s.get(k)
                for k, col in A.OFFICIAL.items():
                    row[k] = official.get(col) if official else s.get(k)
                row['officialLine'] = 'FanGraphs' if official else 'corpus'
                for k, src in A.H_GRADES.items():
                    v = s.get(src)
                    row[k] = v / grade_mean[k] * 100 if v is not None else None
                    if v is not None and ruled:
                        row[k + '_pctl'] = rank_in_quantiles(grade_q[k], v)
                if ruled:
                    for k in H_KEYS + list(A.OFFICIAL):
                        v = row.get(k)
                        if v is None or k not in quant_h:
                            continue
                        p = rank_in_quantiles(quant_h[k], v)
                        row[k + '_pctl'] = 100 - p if k in HITTER_INVERT_PCTL else p
                hitters.append(row)
    floor_pctls(pitchers)
    floor_pctls(hitters)
    bad = [r.get('pitcher') or r.get('hitter') for r in pitchers + hitters if not r['inRulerLeague']
           and any(k.endswith('_pctl') and k[:-5] not in NOT_RULED_OK for k in r)]
    if bad:
        sys.exit(f'A row outside the FSL carries a rank it must not: {bad}. Nothing written.')

    # ---- the FSL average row: ALL of the FSL pools, not the players listed
    def wmean(rows, key, wkey):
        v = [(r[key], r[wkey]) for r in rows if r.get(key) is not None and (r.get(wkey) or 0) > 0]
        return sum(a * b for a, b in v) / sum(b for _, b in v) if v else None
    allp = list(rp['pitchers'].values())
    lg = rp['pitcherLeagueAverages']
    fsl_lines = [pl[RULER][int(m)] for m in rp['pitchers'] if int(m) in pl[RULER]]
    avg_p = {'kPct': lg.get('kPct'), 'bbPct': lg.get('bbPct'), 'kbbPct': lg.get('kbbPct'), 'swStrPct': lg.get('swStrPct'),
             'chasePct': lg.get('chasePct'), 'xwOBA': lg.get('xwOBA'), 'xwOBAcon': lg.get('xwOBAcon'), 'gbPct': lg.get('gbPct'),
             'era': 27.0 * sum(l['earnedRuns'] for l in fsl_lines) / sum(l['outs'] for l in fsl_lines), 'fbVelo': lg.get('fbVelo'),
             'hardHitPct': wmean(allp, 'hardHitPct', 'nBip'), 'barrelPctAgainst': wmean(allp, 'barrelPctAgainst', 'nBip'),
             'stuffScore': wmean(allp, 'stuffScoreMLB', 'count'), 'locPlus': wmean(allp, 'locPlusMLB', 'count')}
    fgl = [l for l in fg_r.values() if l.get('PA')]
    tot = lambda k: sum(float(l.get(k) or 0) for l in fgl)
    tb = tot('1B') + 2 * tot('2B') + 3 * tot('3B') + 4 * tot('HR')
    pa_of = {m: l['PA'] for m, l in fg_r.items() if l.get('PA')}
    allh = [dict(v, _pa=pa_of[m]) for m, v in rh.items() if m in pa_of]
    pw = lambda col: (sum(l[col] * l['PA'] for l in fgl if l.get(col) is not None) / sum(l['PA'] for l in fgl if l.get(col) is not None))
    avg_h = {'avg': tot('H') / tot('AB'), 'obp': (tot('H') + tot('BB') + tot('HBP')) / (tot('AB') + tot('BB') + tot('HBP') + tot('SF')),
             'slg': tb / tot('AB'), 'bbPct': tot('BB') / tot('PA'), 'kPct': tot('SO') / tot('PA'), 'wOBA': pw('wOBA'), 'wRCplus': pw('wRC+'),
             'xwOBA': wmean(allh, 'xwOBA', '_pa'), 'xSLG': wmean(allh, 'xSLG', '_pa'), 'ev95': wmean(allh, 'ev95', 'nBip'),
             'hardHitPct': wmean(allh, 'hardHitPct', 'nBip'), 'barrelPct': wmean(allh, 'barrelPct', 'nBip'),
             'chasePct': wmean(allh, 'chasePct', 'count'), 'whiffPct': wmean(allh, 'whiffPct', 'nSwings'),
             'izContactPct': wmean(allh, 'izContactPct', 'nSwings'), 'bbPlus': 100.0, 'sdPlus': 100.0, 'ctPlus': 100.0,
             'processPlus': 100.0, 'batSpeed': wmean(allh, 'batSpeed', 'nCompSwings')}
    print('FSL averages, pitchers: ' + ', '.join(f'{k} {v:.3f}' for k, v in avg_p.items() if v is not None))
    print('FSL averages, hitters:  ' + ', '.join(f'{k} {v:.3f}' for k, v in avg_h.items() if v is not None))
    if not pitchers or not hitters:
        sys.exit(f'{len(pitchers)} pitcher rows and {len(hitters)} hitter rows: the list or the pools are short. Nothing written.')
    out = {'generatedAt': date.today().isoformat(), 'season': SEASON, 'ageSeason': SEASON + 1, 'avgLabel': 'FSL Avg',
           'poolBuilt': {t: pool_p[t]['meta']['built'] for t in LEVELS}, 'averages': {'pitchers': avg_p, 'hitters': avg_h},
           'pitchers': sorted(pitchers, key=lambda r: (r['mlbId'], r['level'])), 'hitters': sorted(hitters, key=lambda r: (r['mlbId'], r['level']))}
    with open(OUT + '.tmp', 'w') as f:
        json.dump(out, f, separators=(',', ':'), ensure_ascii=False)
    os.replace(OUT + '.tmp', OUT)
    for kind, rows in (('pitchers', pitchers), ('hitters', hitters)):
        print(f'{kind}: ' + ', '.join(f'{lab} {sum(r["level"] == lab for r in rows)}' for lab, *_ in LEVELS.values())
              + f'; players on both levels: {len(rows) - len({r["mlbId"] for r in rows})}')
    print(f're-tagged Stuff+ applied to {n_retag} of {len(pitchers)} pitcher rows')
    if retag_short:
        print(f'   NOT re-tagged, the tab holds under {A.RETAG_MIN_COVERAGE:.0%} of his pitches at the level: ' + '; '.join(retag_short))
    if no_line:
        print(f'   NO official line at the level (G, GS, IP, ERA blank; role from the list): {"; ".join(no_line)}')
    print(f'wrote {os.path.relpath(OUT, ROOT)} ({os.path.getsize(OUT) // 1024} KB)')


if __name__ == '__main__':
    main()

"""Build data/aaa_free_agents.json, the rows behind the site's AAA Free Agents tabs (2026-11-29, per Wally).

Who: every player in the three departure columns of the "2026/27 MLB Offseason" sheet (Elected MLB FA/Non-tendered,
Elected MiLB FA, Released) with NO New Team next to him, who has 2026 Triple-A Statcast data. A player with MLB time is
kept too: the MLB Free Agents tabs show his MLB numbers, these tabs his Triple-A numbers. The one group left out is the
players who elected MLB free agency before 2026-11-20 (MLB_FA_KEEP_FROM). `team` on a row is the MLB
organization he left (the sheet tab), so the site's Team filter works; `aaaClub` is the Triple-A club he played for last. No projection columns (the
Triple-A bridge is weak, per Wally 2026-10-02).

Matching is by ID, never by name against a leaderboard: each sheet row is looked up in the MLB transactions API on its
own date (build_free_agents.transaction_ids). A row with no id is printed and left out. The hand decisions of
build_free_agents.py (SIGNED, RETIRED, REMOVED) are honoured, so a player taken off the MLB list stays off this one.

Numbers: the Triple-A pools the cards read (data/_milb2026/pitcher_pool_AAA.json, hitter_pool_AAA.json: the full 2026
Triple-A regular season, every club). A hitter's official line (PA, AVG/OBP/SLG, HR, SB, BB%, K%, wOBA, wRC+) is
FanGraphs' Triple-A line, as on a ROC row. Games, starts and innings are the official Triple-A line (data/_proj).
Percentiles are against ALL of Triple-A, the cards' ruler:
  hitters   data/aaa_hitter_quantiles_rs.json, the table ROC rows rank against (rank_in_quantiles)
  pitchers  the Triple-A pitchers inside Savant's line (1.25 batters faced per team game; cards.pitcher.aaa_qualified)
  hitter grades (BB+, SD+, CT+, Process+) read 100 = the Triple-A average, as on the AAA cards (H_GRADES)
  Stuff+, Loc+ and fastball velocity are pitch metrics: they show on the MLB scale and rank against the MLB pool, read
  from the shipped MLB rows (value -> stored percentile), the rule of the AAA cards (AAA_MLB_RULED).
The direction of a percentile (is a low value good?) is read from the shipped MLB rows, not listed here a second time.

The pools and CI: the corpus is local and gitignored, so this file is built here and committed, like
aaa_hitter_quantiles_rs.json. The site fetches it directly; no pipeline run is needed.

    .venv/bin/python scripts/builders/build_aaa_free_agents.py [/path/to/2026-27-MLB-Offseason.xlsx] [--retag]
    With no path it uses the last sheet it read (data/_milb2026/offseason_sheet.json).
    --retag reads the MiLB2026 NEW tab again and refreshes the re-tagged grade cache. The ROC and AAA tab grades come from a
    local file; --retag-rocaaa reads those two tabs again too.
    (the sheet as File > Download > Microsoft Excel, or the {tab: rows} JSON the sync tools use)
"""
import json
import os
import re
import sys
from datetime import date

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pipeline.compute import HITTER_INVERT_PCTL, floor_pctls, rank_in_quantiles  # noqa: E402
from pipeline.pitcherplus import score_row  # noqa: E402
from pipeline.utils import PCTL_BF_PER_GAME_MLB  # noqa: E402
from scripts.builders import build_free_agents as B  # noqa: E402

DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(DATA, 'aaa_free_agents.json')
POOL_P = os.path.join(DATA, '_milb2026', 'pitcher_pool_AAA.json')
POOL_H = os.path.join(DATA, '_milb2026', 'hitter_pool_AAA.json')
FG_H = os.path.join(DATA, '_milb2026', 'fg_hitters_level1.json')
QUANT_H = os.path.join(DATA, 'aaa_hitter_quantiles_rs.json')
SEASON = B.BASE_SEASON
DEP_COLS = {1: 'elected MLB FA', 3: 'elected MiLB FA', 5: 'released'}
ENTRY = re.compile(r'^(?:(\d{1,2})/(\d{1,2}):\s*)?(\S+)\s+(.*?)(\*)?\s*(?:\(([^()]*)\))?\s*$')
# A player who elected MLB free agency BEFORE this date is left off these tabs (per Wally 2026-11-29): that group is the
# major-league free-agent class (the post-World Series elections), established big leaguers whose Triple-A time is a rehab
# stint. The 11/20 non-tenders stay, and so does every minor-league free agent and every released player.
MLB_FA_KEEP_FROM = f'{B.BASE_SEASON}-11-20'
# Hitter grades read 100 = the Triple-A average, the AAA card's rule (cards/milb_corpus.py _AAA_GRADES / apply_aaa_ruler):
# row key -> pool key. The pool holds them on the MLB scale; the value shown is pool value / the PA-weighted Triple-A mean
# x 100. BB+ reads the prior-free value, because Triple-A bat speed covers 3.7% of swings.
H_GRADES = {'bbPlus': 'bbPlusNoBat', 'ctPlus': 'ctPlus', 'sdPlus': 'sdPlus', 'processPlus': 'processPlus'}
# Re-tagged Stuff+, Loc+ and Pitcher+ (2026-11-29, per Wally). The MiLB2026 NEW tab holds pitchers whose pitch types he re-tagged by hand, and CI
# writes a per-pitch Stuff+ there on those tags (MLB scale). For a pitcher on these tabs who is also in NEW, Stuff+ and Loc+ are the means
# of his NEW-tab per-pitch grades over the same Triple-A regular-season games, not the pool's values on the feed's tags, and
# Pitcher+ is scored again on those grades (shifted to the Triple-A scale, on the pool's baseline).
# CI does not grade a NEW row that is also on the ROC or AAA tab (a game against Rochester); such a pitch takes the ROC / AAA
# tab's grade when the two tabs carry the SAME pitch type, and is left out when they differ (its grade is on the other tag).
# `--retag` reads the NEW tab and rewrites the cache; a plain run applies the cache as it stands.
# No pitch counts twice: the mean runs over NEW rows only, one per PitchID (a repeated PitchID stops the run), and a ROC / AAA
# row only lends its grade to the NEW row of the same PitchID. A pitcher with more NEW pitches than the pool holds stops the run.
RETAG_CACHE = os.path.join(DATA, '_milb2026', 'new_tab_stuff.json')
# The ROC / AAA tab grades by PitchID ({PitchID: [pitch type, Stuff+, Loc+]}), read once and kept: those tabs do not change
# (per Wally 2026-11-29), so --retag reads the NEW tab only. --retag-rocaaa reads them again; that is owed after a Stuff+ or
# Loc+ change that rewrites the grade columns (a retrain, a design change).
ROCAAA_GRADES = os.path.join(DATA, '_milb2026', 'rocaaa_tab_grades.json')
# The last offseason sheet this builder read, kept so a run with no sheet path (a --retag, a pool rebuild) uses the same
# sheet. Give a path again whenever the sheet changed.
# A re-tagged grade is used only when the graded NEW pitches cover at least this share of the pitcher's Triple-A season.
# A pitcher added to the NEW tab since the last site update has no grade on his rows yet, except the pitches of a game
# against Rochester (taken from the ROC / AAA tab): Gose read 53 of 871 on 2026-11-29, and a mean of those 53 is not his
# Stuff+. Below the line the pool value stays and the run says so. The line is a convention inside a wide gap: on that
# date every graded pitcher was at .94 or more and the ungraded one at .06.
RETAG_MIN_COVERAGE = 0.90
SHEET_COPY = os.path.join(DATA, '_milb2026', 'offseason_sheet.json')
PITCHER_LABEL = re.compile(r'^(RH|LH)?(SP|RP|P)$')
# Leaderboard key -> FanGraphs Triple-A column (the official line), as in build_aaa_hitter_quantiles.py.
OFFICIAL = {'pa': 'PA', 'avg': 'AVG', 'obp': 'OBP', 'slg': 'SLG', 'ops': 'OPS', 'iso': 'ISO', 'babip': 'BABIP', 'wOBA': 'wOBA',
            'hr': 'HR', 'sb': 'SB', 'bbPct': 'BB%', 'kPct': 'K%', 'wRCplus': 'wRC+'}
# Pitch metrics keep the MLB scale and the MLB pool (cards.pitcher.AAA_MLB_RULED): row key -> pool key holding the MLB-scale value.
MLB_RULED = {'stuffScore': 'stuffScoreMLB', 'locPlus': 'locPlusMLB', 'fbVelo': 'fbVelo'}
# Sheet rows the date + name lookup cannot resolve, found by hand on 2026-11-29 in the MLB transactions feed (the data behind
# each club's milb.com transactions page) and in milb_transactions_master.csv: (sheet tab, sheet cell) -> MLB id.
# Two players of one name elected free agency on the same day (Ramos, Carlos Rodríguez), the feed spells a name another
# way (Jihwan Bae) or dates the move a day earlier (Robles, 10/29), and for Foley and Leibrandt the feed holds NO
# free-agency move at all (both still read on their Triple-A rosters there); the sheet is the authority for those two.
SHEET_IDS = {
    ('CIN', '11/2: LHSP Brandon Leibrandt (MLB)'): 605335,     # no election in the feed; id from his 2026 Louisville moves
    ('CLE', '11/2: 2B Luis Rodríguez (CPX)'): 800170,          # ACL Guardians, "SS Luis Rodriguez elected free agency"
    ('MIL', '11/2: 2B Ji-hwan Bae (MLB)'): 678225,             # Nashville Sounds, "CF Jihwan Bae elected free agency"
    ('NYM', '11/2: CF José Ramos (AAA)'): 682947,              # Syracuse Mets
    ('SDP', '11/2: C Carlos Rodríguez (A+)'): 692025,          # Fort Wayne TinCaps, C
    ('SDP', '11/2: CF Carlos Rodríguez (AAA)'): 677578,        # El Paso Chihuahuas, RF
    ('SEA', '10/30: RF Victor Robles'): 645302,                # Seattle Mariners, elected 2026-10-29
    ('SFG', '11/2: RHRP Jason Foley (MLB)'): 671345,           # outrighted to Sacramento 2026-10-29; no election in the feed
    ('SFG', '11/2: LF José Ramos (A+)'): 692374,               # Eugene Emeralds, OF
}
P_KEYS = ['tbf', 'era', 'hdERA', 'kPct', 'bbPct', 'kbbPct', 'swStrPct', 'chasePct', 'izWhiffPct', 'xwOBA', 'xwOBAcon', 'hardHitPct',
          'barrelPctAgainst', 'gbPct', 'babip', 'fbVelo', 'extension', 'pitcherPlus', 'xRv100']
H_KEYS = ['xwOBA', 'xwOBAcon', 'xBA', 'xSLG', 'ev95', 'maxEV', 'hardHitPct', 'barrelPct', 'gbPct', 'chasePct', 'whiffPct', 'contactPct',
          'izContactPct', 'swingPct', 'batSpeed', 'processPlus', 'bbPlus', 'sdPlus', 'ctPlus']


def read_sheet(path):
    if path.lower().endswith('.json'):
        with open(path) as f:
            return json.load(f)
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    return {ws.title: [[('' if c is None else str(c)) for c in r] for r in ws.iter_rows(values_only=True)]
            for ws in wb.worksheets if ws.title != 'Claude Cache'}


def unsigned_departures(sheet):
    """Sheet rows in a departure column with no New Team. Returns (rows, cells that could not be read)."""
    out, bad = [], []
    for tab, rows in sheet.items():
        for r in rows[2:]:
            r = r + [''] * (12 - len(r))
            for c, kind in DEP_COLS.items():
                cell = r[c].strip()
                if not cell or r[c + 1].strip():
                    continue                              # empty, or signed / retired (a New Team cell)
                m = ENTRY.match(cell)
                if not m or not m.group(1):
                    bad.append((tab, kind, cell))         # no date: the transactions API cannot give an id
                    continue
                mo, da, pos, name, _star, paren = m.groups()
                out.append({'tab': tab, 'kind': kind, 'date': f'{SEASON}-{int(mo):02d}-{int(da):02d}', 'pos': pos,
                            'name': name.strip(), 'level': (paren or '').strip(), 'raw': cell})
    return out, bad


def retag_stuff(new_rows, rocaaa_rows):
    """Per NEW-tab pitcher, the re-tagged grades over his Triple-A regular-season pitches (see RETAG_CACHE):
    'stuff' / 'loc' the mean of the per-pitch grades on the MLB scale, 'stuffAAA' / 'locAAA' the same pitches on the
    Triple-A scale (each grade less the pool's shift for its pitch type or location group, rounded, as the pool builder and
    the AAA card do), which is what Pitcher+ reads. A pitcher is identified through the game: (gamePk, name) in the corpus
    player table, never by name alone."""
    import csv
    import gzip
    import pandas as pd
    from pipeline.locplus import group_of_code
    with open(POOL_P) as f:
        shift = json.load(f)['shift']
    blank = lambda p, k: str(p.get(k) or '').strip() in ('', 'None')
    man = pd.read_csv(os.path.join(DATA, '_milb2026', 'manifest.csv'), usecols=['game_pk', 'level', 'gameType'])
    aaa_reg = set(man[(man.level == 'AAA') & (man.gameType == 'R')].game_pk.astype(str))
    ids = {}
    with gzip.open(os.path.join(DATA, '_milb2026', 'players.csv.gz'), 'rt') as fh:
        for r in csv.DictReader(fh):
            ids.setdefault((r['game_pk'], r['name']), set()).add(r['mlbId'])
    other = rocaaa_rows if isinstance(rocaaa_rows, dict) else {p['PitchID']: p for p in rocaaa_rows}
    seen = set()
    out = {}
    for p in new_rows:
        if p['PitchID'] in seen:
            sys.exit(f"The NEW tab lists PitchID {p['PitchID']} more than once ({p['Pitcher']}); a pitch would count twice. "
                     'Nothing written. Remove the repeated rows from the tab.')
        seen.add(p['PitchID'])
        pk = p['PitchID'].split('_')[0]
        if pk not in aaa_reg:
            continue
        m = ids.get((pk, p['Pitcher']))
        if not m or len(m) != 1:
            continue
        e = out.setdefault(next(iter(m)), {'s': [], 'sA': [], 'l': [], 'lA': [], 'n': 0, 'filled': 0, 'tagDiff': 0, 'name': p['Pitcher']})
        e['n'] += 1
        pt = p.get('Pitch Type')
        src = p
        if blank(p, 'Stuff+'):
            o = other.get(p['PitchID'])
            if o is None or blank(o, 'Stuff+'):
                continue
            if o.get('Pitch Type') != pt:
                e['tagDiff'] += 1          # its grade is on the other tab's pitch type
                continue
            src = o
            e['filled'] += 1
        g = float(src['Stuff+'])
        e['s'].append(g); e['sA'].append(int(round(g - shift['stuff'].get(pt, 0.0))))
        if not blank(src, 'Loc+'):
            lc = float(src['Loc+'])
            grp = group_of_code(pt)
            e['l'].append(lc); e['lA'].append(int(round(lc - shift['loc'].get(str(grp), 0.0))))
    mean = lambda v: sum(v) / len(v) if v else None
    return {mid: {'stuff': mean(e['s']), 'stuffAAA': mean(e['sA']), 'loc': round(mean(e['l']), 1) if e['l'] else None,
                  'locAAA': round(mean(e['lA']), 1) if e['lA'] else None, 'n': e['n'], 'graded': len(e['s']),
                  'gradedLoc': len(e['l']), 'filled': e['filled'], 'tagDiff': e['tagDiff'], 'name': e['name']}
            for mid, e in out.items() if e['s']}


def rocaaa_grades(refresh=False):
    """{PitchID: {'Pitch Type', 'Stuff+', 'Loc+'}} of the ROC and AAA tabs, from ROCAAA_GRADES; read from the sheet when asked."""
    if refresh:
        from pipeline.fetch import DIVISION_WORKBOOK_IDS, NEW_TAB_WORKBOOK, _gspread_client, read_pitches_from_sheet
        rows = read_pitches_from_sheet(_gspread_client(), DIVISION_WORKBOOK_IDS[NEW_TAB_WORKBOOK], only_tabs={'ROC', 'AAA'})
        got = {p['PitchID']: [p.get('Pitch Type'), p.get('Stuff+'), p.get('Loc+')] for p in rows}
        if len(got) < 10000:
            sys.exit(f'Only {len(got)} ROC / AAA rows came back; {os.path.relpath(ROCAAA_GRADES, ROOT)} is NOT rewritten.')
        with open(ROCAAA_GRADES + '.tmp', 'w') as f:
            json.dump(got, f)
        os.replace(ROCAAA_GRADES + '.tmp', ROCAAA_GRADES)
        print(f'ROC / AAA tabs read: {len(got)} pitches -> {os.path.relpath(ROCAAA_GRADES, ROOT)}')
    if not os.path.exists(ROCAAA_GRADES):
        sys.exit(f'{os.path.relpath(ROCAAA_GRADES, ROOT)} is missing. Build it once: add --retag-rocaaa to this command.')
    with open(ROCAAA_GRADES) as f:
        return {k: {'Pitch Type': v[0], 'Stuff+': v[1], 'Loc+': v[2]} for k, v in json.load(f).items()}


def refresh_retag_cache(read_rocaaa=False):
    """Read the NEW tab (and the ROC / AAA tabs only when asked) and rewrite the re-tagged grade cache."""
    from pipeline.fetch import read_scratch_tab_pitches
    other = rocaaa_grades(refresh=read_rocaaa)
    new_rows = read_scratch_tab_pitches('NEW')
    got = retag_stuff(new_rows, other)
    if len(got) < 20:
        sys.exit(f'Only {len(got)} NEW-tab pitchers came back with a Stuff+; the cache is NOT rewritten. Check the NEW tab.')
    with open(POOL_P) as f:
        pool = json.load(f)['pitchers']
    over = [(v['name'], v['n'], pool[m]['count']) for m, v in got.items() if m in pool and v['n'] > pool[m]['count']]
    if over:
        sys.exit(f'These pitchers have MORE Triple-A pitches in the NEW tab than the season holds (name, NEW, season): {over}. '
                 'A pitch is listed twice or under the wrong game. The cache is NOT rewritten.')
    with open(RETAG_CACHE + '.tmp', 'w') as f:
        json.dump({'read': date.today().isoformat(), 'pitchers': got}, f, ensure_ascii=False)
    os.replace(RETAG_CACHE + '.tmp', RETAG_CACHE)
    print(f'NEW tab read: {len(new_rows)} rows, {len(got)} pitchers with Triple-A regular-season grades, '
          f'{sum(v["filled"] for v in got.values())} pitches graded from the ROC / AAA tabs -> {os.path.relpath(RETAG_CACHE, ROOT)}')


def mlb_ruler(rows, key):
    """(sorted values, their stored percentiles) from the shipped MLB rows: the MLB pool's own ruler for a pitch metric."""
    pairs = sorted((r[key], r[key + '_pctl']) for r in rows
                   if r.get(key) is not None and r.get(key + '_pctl') is not None and r.get('team') not in ('ROC', 'AAA'))
    return np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float)


def low_is_good(rows, key):
    """Direction of a stored percentile, read from the shipped MLB rows (None when the stat has no shipped rank)."""
    v = [(r[key], r[key + '_pctl']) for r in rows if r.get(key) is not None and r.get(key + '_pctl') is not None
         and r.get('team') not in ('ROC', 'AAA')]
    if len(v) < 50:
        return None
    return bool(np.corrcoef([a for a, _ in v], [b for _, b in v])[0, 1] < 0)


def main():
    args = [a for a in sys.argv[1:] if a not in ('--retag', '--retag-rocaaa')]
    if len(args) > 1:
        sys.exit(__doc__)
    # Settle the sheet BEFORE any slow read, so a wrong path stops the run at once.
    if args:
        sheet_path = os.path.expanduser(args[0])
        if not os.path.exists(sheet_path):
            sys.exit(f'No file at {sheet_path}. Nothing read, nothing written.\n'
                     'Give the real path of the sheet (Google Sheets: File > Download > Microsoft Excel), or give no path '
                     f'to use the last sheet this builder read ({os.path.relpath(SHEET_COPY, ROOT)}).')
    elif os.path.exists(SHEET_COPY):
        sheet_path = SHEET_COPY
        print(f'no sheet path given: using the last sheet read, {os.path.relpath(SHEET_COPY, ROOT)} '
              f'(saved {date.fromtimestamp(os.path.getmtime(SHEET_COPY)).isoformat()})')
    else:
        sys.exit(f'No sheet path given and no saved sheet at {os.path.relpath(SHEET_COPY, ROOT)}. '
                 'Download the sheet (File > Download > Microsoft Excel) and give its path.')
    if '--retag' in sys.argv or '--retag-rocaaa' in sys.argv:
        refresh_retag_cache(read_rocaaa='--retag-rocaaa' in sys.argv)
    for p, fix in ((POOL_P, 'scripts/research/cards/aaa_pitcher_pool.py'), (POOL_H, 'scripts/research/cards/aaa_relative_grades.py')):
        if not os.path.exists(p):
            sys.exit(f'{p} is missing; nothing written. Rebuild it (alone on this machine): .venv/bin/python {fix}')
    sheet = read_sheet(sheet_path)
    if sheet_path != SHEET_COPY:
        with open(SHEET_COPY + '.tmp', 'w') as f:
            json.dump(sheet, f)
        os.replace(SHEET_COPY + '.tmp', SHEET_COPY)
    deps, bad = unsigned_departures(sheet)
    tx = B.transaction_ids(sorted({d['date'] for d in deps}))
    blocked = set(B.SIGNED) | set(B.RETIRED) | set(B.REMOVED)
    by_id, no_id, n_blocked, n_hand, n_mlb_fa = {}, [], 0, 0, 0
    for d in deps:
        if d['kind'] == 'elected MLB FA' and d['date'] < MLB_FA_KEEP_FROM:
            n_mlb_fa += 1
            continue
        ids = tx.get((d['date'], B.norm_name(d['name'])))
        if (d['tab'], d['raw']) in SHEET_IDS:
            mid = SHEET_IDS[(d['tab'], d['raw'])]
            n_hand += 1
        elif not ids or len(ids) != 1:
            no_id.append(d)
            continue
        else:
            mid = next(iter(ids))
        if mid in blocked:
            n_blocked += 1
            continue
        by_id.setdefault(mid, d)
    print(f'sheet: {len(deps)} unsigned departures, {n_mlb_fa} left out (elected MLB free agency before {MLB_FA_KEEP_FROM}), '
          f'{len(by_id)} players with an id, {len(no_id)} with no id, '
          f'{n_hand} of them by SHEET_IDS, {n_blocked} held out by SIGNED / RETIRED / REMOVED, {len(bad)} undated cells not read')

    with open(POOL_P) as f:
        pool_p = json.load(f)
    with open(POOL_H) as f:
        pool_h = json.load(f)
    with open(FG_H) as f:
        fg = json.load(f)
    with open(QUANT_H) as f:
        quant_h = json.load(f)['quantiles']
    # xwRC+ on the Triple-A scale, the AAA card's method (cards/milb_corpus.py apply_aaa_ruler): FanGraphs' own
    # wRC+-per-wOBA slope at the level (100+ PA, PA weighted) times his xwOBA against the level's PA-weighted mean
    # xwOBA, so Triple-A averages 100. The MLB formula reads a Triple-A line about 17 points high (CLAUDE.md).
    # The xwOBA is the hitter pool's, the one this file shows, so the column ranks exactly as the xwOBA beside it (the card
    # reads the raw corpus pool, a few points apart for some hitters).
    xw_pool = {m: v['xwOBA'] for m, v in pool_h.items() if v.get('xwOBA') is not None}
    grade_mean, grade_q = {}, {}
    for k, src in H_GRADES.items():
        both = [(v[src], v.get('pa') or 0) for v in pool_h.values() if v.get(src) is not None]
        grade_mean[k] = sum(a * n for a, n in both) / sum(n for _a, n in both)
        grade_q[k] = [float(x) for x in np.percentile([a for a, _n in both], np.arange(101))]
    print('hitter grades on the Triple-A scale; Triple-A means on the MLB scale: ' + ', '.join(f'{k} {v:.1f}' for k, v in grade_mean.items()))
    fg_lines = [v['line'] for v in fg.values() if v.get('line')]
    fit = [l for l in fg_lines if l.get('PA', 0) >= 100 and l.get('wOBA') is not None and l.get('wRC+') is not None]
    xw_slope = float(np.polyfit([l['wOBA'] for l in fit], [l['wRC+'] for l in fit], 1, w=np.sqrt([l['PA'] for l in fit]))[0])
    pa_of = {k: v['line']['PA'] for k, v in fg.items() if v.get('line') and v['line'].get('PA')}
    both = [(v, pa_of[m]) for m, v in xw_pool.items() if m in pa_of]
    xw_lg = sum(v * n for v, n in both) / sum(n for _v, n in both)
    chk = sum((100 + xw_slope * (v - xw_lg)) * n for v, n in both) / sum(n for _v, n in both)
    print(f'xwRC+ on the Triple-A scale: slope {xw_slope:.1f} wRC+ per point of wOBA x 1000 / 1000, Triple-A xwOBA {xw_lg:.4f}, '
          f'{len(fit)} hitters in the slope fit; PA-weighted mean of the result {chk:.1f} (must be 100)')
    mlb_p = json.load(open(os.path.join(DATA, 'pitcher_leaderboard_rs.json')))
    mlb_h = json.load(open(os.path.join(DATA, 'hitter_leaderboard_rs.json')))
    mlb_p = mlb_p['data'] if isinstance(mlb_p, dict) else mlb_p
    mlb_h = mlb_h['data'] if isinstance(mlb_h, dict) else mlb_h
    births = dict(B.birth_dates())
    lines = {}
    for kind in ('pitching', 'hitting'):
        with open(os.path.join(DATA, '_proj', f'aaa_lines_{kind}_{SEASON}.json')) as f:
            lines[kind] = {r['id']: r for r in json.load(f)}
        for r in lines[kind].values():
            if r.get('birth'):
                births.setdefault(r['id'], r['birth'])

    # ---- the Triple-A rulers
    tg = pool_p['meta']['teamGames']
    qual = [r for r in pool_p['pitchers'].values() if tg.get(r['club']) and (r.get('tbf') or 0) >= PCTL_BF_PER_GAME_MLB * tg[r['club']]]
    quant_p = {}
    for k in P_KEYS:
        v = [r[k] for r in qual if r.get(k) is not None]
        if len(v) >= 50:
            quant_p[k] = [float(x) for x in np.percentile(v, np.arange(101))]
    rulers = {k: mlb_ruler(mlb_p, k) for k in MLB_RULED}
    inv_p = {k: low_is_good(mlb_p, k) for k in P_KEYS + list(MLB_RULED)}
    inv_p['hdERA'] = True if inv_p.get('hdERA') is None else inv_p['hdERA']
    retag = {}
    if os.path.exists(RETAG_CACHE):
        with open(RETAG_CACHE) as f:
            _rt = json.load(f)
        retag = _rt['pitchers']
        print(f"re-tagged Stuff+: cache of {len(retag)} NEW-tab pitchers, read {_rt['read']} (refresh with --retag, which reads the NEW tab only)")
    else:
        print(f're-tagged Stuff+: NO cache at {os.path.relpath(RETAG_CACHE, ROOT)}; every Stuff+ is the pool value. Build it with --retag.')
    n_retag = 0
    retag_short = []
    # Pitcher+ replication: the pool's own inputs through score_row must give the pool's stored Pitcher+ before a re-tagged
    # input is trusted.
    pp_base = {k: tuple(v) for k, v in pool_p['pitcherPlusBase'].items()}
    gaps = [abs(score_row(dict(r, team=r['club']), pp_base) - r['pitcherPlus']) for r in pool_p['pitchers'].values() if r.get('pitcherPlus') is not None]
    if not gaps or max(gaps) > 0.05:
        sys.exit(f'Pitcher+ does not replicate from the pool (max gap {max(gaps) if gaps else None}); nothing written. '
                 'Rebuild the pool: .venv/bin/python scripts/research/cards/aaa_pitcher_pool.py')
    print(f'Pitcher+ replication: {len(gaps)} pool pitchers, max gap {max(gaps):.3f}')
    print(f'Triple-A pitcher ruler: {len(qual)} of {len(pool_p["pitchers"])} pitchers clear {PCTL_BF_PER_GAME_MLB} BF per team game; '
          f'low is good for {sorted(k for k, v in inv_p.items() if v)}; no shipped rank, so no colour: {sorted(k for k, v in inv_p.items() if v is None)}')

    def base(mid, d):
        b = births.get(mid)
        return {'mlbId': mid, 'team': d['tab'], 'faDate': d['date'], 'faAge': B.baseball_age(b, SEASON + 1) if b else None, 'sheetPos': d['pos'],
                'sheetLevel': d['level'] or None, 'faStatus': d['kind']}

    pitchers, hitters = [], []
    for mid, d in by_id.items():
        is_p = bool(PITCHER_LABEL.match(d['pos']))
        if is_p and str(mid) in pool_p['pitchers']:
            s = pool_p['pitchers'][str(mid)]
            row = base(mid, d)
            row.update(pitcher=s['name'], aaaClub=s['club'], throws=s.get('throws'), count=s.get('count'),
                       faRole='SP' if d['pos'].endswith('SP') else ('RP' if d['pos'].endswith('RP') else None))
            ln = lines['pitching'].get(mid) or {}
            row.update(g=ln.get('gamesPitched') if ln else None, gs=ln.get('gamesStarted') if ln else None,
                       ip=str(ln['inningsPitched']) if ln.get('inningsPitched') not in (None, '') else None)   # '35.0', as the MLB rows store it
            for k in P_KEYS:
                row[k] = s.get(k)
            for k, src in MLB_RULED.items():
                row[k] = s.get(src)
            rt = retag.get(str(mid))
            if rt and rt['graded'] < RETAG_MIN_COVERAGE * (s.get('count') or 0):
                retag_short.append(f"{s['name']} ({rt['graded']} of {s.get('count')} pitches graded)")
                rt = None
            if rt:
                row.update(stuffScorePool=row['stuffScore'], stuffScore=rt['stuff'], stuffSource='NEW tab', stuffPitches=rt['graded'])
                if rt.get('loc') is not None:
                    row.update(locPlusPool=row['locPlus'], locPlus=rt['loc'])
                # Pitcher+ on the pool's Triple-A baseline, with the re-tagged grades on the Triple-A scale in place of the pool's
                if rt.get('stuffAAA') is not None and s.get('xRv100') is not None:
                    pp = score_row(dict(s, team=s['club'], stuffScore=rt['stuffAAA'],
                                        locPlus=rt['locAAA'] if rt.get('locAAA') is not None else s.get('locPlus')), pp_base)
                    row.update(pitcherPlusPool=row['pitcherPlus'], pitcherPlus=pp)
                n_retag += 1
            for k in P_KEYS + list(MLB_RULED):
                v = row.get(k)
                if v is None or inv_p.get(k) is None:
                    continue
                if k in MLB_RULED:
                    xs, ps = rulers[k]
                    row[k + '_pctl'] = int(np.floor(np.interp(v, xs, ps) + 0.5))       # already in the shipped direction
                elif k in quant_p:
                    p = rank_in_quantiles(quant_p[k], v)
                    row[k + '_pctl'] = 100 - p if inv_p[k] else p
            pitchers.append(row)
        elif not is_p and str(mid) in pool_h:
            s = pool_h[str(mid)]
            row = base(mid, d)
            ln = lines['hitting'].get(mid) or {}
            row.update(hitter=s['name'], aaaClub=s['club'], position=d['pos'], g=ln.get('gamesPlayed') if ln else None,
                       nSwings=s.get('nSwings'))
            for k in H_KEYS:
                row[k] = s.get(k)
            official = (fg.get(str(mid)) or {}).get('line')
            for k, col in OFFICIAL.items():
                row[k] = official.get(col) if official else s.get(k)
            row['officialLine'] = 'FanGraphs' if official else 'corpus'
            for k, src in H_GRADES.items():
                v = s.get(src)
                row[k] = v / grade_mean[k] * 100 if v is not None else None
                row.pop(k + '_pctl', None)
                if v is not None:
                    row[k + '_pctl'] = rank_in_quantiles(grade_q[k], v)     # the rank of the pool value: a rescale keeps the order
            xw_raw = row.get('xwOBA')
            row['xWRCplus'] = 100 + xw_slope * (xw_raw - xw_lg) if xw_raw is not None else None
            for k in H_KEYS + list(OFFICIAL):
                v = row.get(k)
                if v is None or k not in quant_h or k in ('pa',) or k in H_GRADES:
                    continue
                p = rank_in_quantiles(quant_h[k], v)
                row[k + '_pctl'] = 100 - p if k in HITTER_INVERT_PCTL else p
            if row.get('xWRCplus') is not None and row.get('xwOBA_pctl') is not None:
                row['xWRCplus_pctl'] = row['xwOBA_pctl']      # it ranks exactly as xwOBA does
            hitters.append(row)
    floor_pctls(pitchers)
    floor_pctls(hitters)

    # ---- the Triple-A average row of each tab: ALL of Triple-A, not the players listed
    def wmean(rows, key, wkey):
        v = [(r[key], r[wkey]) for r in rows if r.get(key) is not None and (r.get(wkey) or 0) > 0]
        return sum(a * b for a, b in v) / sum(b for _, b in v) if v else None
    allp = list(pool_p['pitchers'].values())
    lg = pool_p['pitcherLeagueAverages']
    # the pool's own league rates where it publishes one; a sample-weighted mean of the pitcher values elsewhere
    avg_p = {'kPct': lg.get('kPct'), 'bbPct': lg.get('bbPct'), 'kbbPct': lg.get('kbbPct'), 'swStrPct': lg.get('swStrPct'),
             'chasePct': lg.get('chasePct'), 'xwOBA': lg.get('xwOBA'), 'xwOBAcon': lg.get('xwOBAcon'), 'gbPct': lg.get('gbPct'),
             'era': lg.get('era'), 'hdERA': lg.get('hdera'), 'fbVelo': lg.get('fbVelo'),
             'hardHitPct': wmean(allp, 'hardHitPct', 'nBip'), 'barrelPctAgainst': wmean(allp, 'barrelPctAgainst', 'nBip'),
             'stuffScore': wmean(allp, 'stuffScoreMLB', 'count'), 'locPlus': wmean(allp, 'locPlusMLB', 'count'),
             'pitcherPlus': wmean(allp, 'pitcherPlus', 'tbf')}
    fgl = [v['line'] for v in fg.values() if v.get('line') and v['line'].get('PA')]
    tot = lambda k: sum(float(l.get(k) or 0) for l in fgl)
    tb = tot('1B') + 2 * tot('2B') + 3 * tot('3B') + 4 * tot('HR')
    allh = [dict(v, _pa=pa_of[m]) for m, v in pool_h.items() if m in pa_of]
    avg_h = {'avg': tot('H') / tot('AB'), 'obp': (tot('H') + tot('BB') + tot('HBP')) / (tot('AB') + tot('BB') + tot('HBP') + tot('SF')),
             'slg': tb / tot('AB'), 'bbPct': tot('BB') / tot('PA'), 'kPct': tot('SO') / tot('PA'),
             'wOBA': sum(l['wOBA'] * l['PA'] for l in fgl if l.get('wOBA') is not None) / sum(l['PA'] for l in fgl if l.get('wOBA') is not None),
             'wRCplus': sum(l['wRC+'] * l['PA'] for l in fgl if l.get('wRC+') is not None) / sum(l['PA'] for l in fgl if l.get('wRC+') is not None),
             'xWRCplus': 100.0, 'xwOBA': xw_lg, 'xSLG': wmean(allh, 'xSLG', '_pa'), 'ev95': wmean(allh, 'ev95', 'nBip'),
             'hardHitPct': wmean(allh, 'hardHitPct', 'nBip'), 'barrelPct': wmean(allh, 'barrelPct', 'nBip'),
             'chasePct': wmean(allh, 'chasePct', 'count'), 'whiffPct': wmean(allh, 'whiffPct', 'nSwings'),
             'izContactPct': wmean(allh, 'izContactPct', 'nSwings'), 'bbPlus': 100.0, 'sdPlus': 100.0, 'ctPlus': 100.0,
             'processPlus': 100.0, 'batSpeed': wmean(allh, 'batSpeed', 'nCompSwings')}       # the grades are 100 by construction
    print('Triple-A averages, pitchers: ' + ', '.join(f'{k} {v:.3f}' for k, v in avg_p.items() if v is not None))
    print('Triple-A averages, hitters:  ' + ', '.join(f'{k} {v:.3f}' for k, v in avg_h.items() if v is not None))
    if len(pitchers) < 50 or len(hitters) < 50:
        sys.exit(f'Only {len(pitchers)} pitchers and {len(hitters)} hitters matched; the sheet or the pools are short. Nothing written.')
    out = {'generatedAt': date.today().isoformat(), 'season': SEASON, 'ageSeason': SEASON + 1,
           'poolBuilt': pool_p['meta']['built'], 'averages': {'pitchers': avg_p, 'hitters': avg_h}, 'pitchers': sorted(pitchers, key=lambda r: r['mlbId']),
           'hitters': sorted(hitters, key=lambda r: r['mlbId'])}
    with open(OUT + '.tmp', 'w') as f:
        json.dump(out, f, separators=(',', ':'), ensure_ascii=False)
    os.replace(OUT + '.tmp', OUT)
    n_fg = sum(r['officialLine'] == 'FanGraphs' for r in hitters)
    print(f're-tagged Stuff+ applied to {n_retag} of {len(pitchers)} pitchers (the NEW-tab pitchers who are on these tabs)')
    if retag_short:
        print(f'   NOT re-tagged, the NEW tab holds too few graded pitches (under {RETAG_MIN_COVERAGE:.0%} of the season): '
              + '; '.join(retag_short) + '. They keep the pool value. Run the site update so the tab gets its grades, then run this with --retag.')
    print(f'wrote {os.path.relpath(OUT, ROOT)}: {len(pitchers)} pitchers, {len(hitters)} hitters '
          f'({n_fg} hitters on the FanGraphs Triple-A line, {len(hitters) - n_fg} on the corpus line; {os.path.getsize(OUT) // 1024} KB)')
    for d in no_id:
        print(f'   NO ID, left out: {d["tab"]} {d["kind"]} "{d["raw"]}"')
    if bad:
        print(f'   {len(bad)} undated cells have no id and were not read (most are DSL or complex-league releases).')


if __name__ == '__main__':
    main()

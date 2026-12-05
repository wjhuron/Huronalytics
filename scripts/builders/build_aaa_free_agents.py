"""Build data/aaa_free_agents.json, the rows behind the site's AAA Free Agents tabs (2026-11-29, per Wally).

Who: every player in the three departure columns of the "2026/27 MLB Offseason" sheet (Elected MLB FA/Non-tendered,
Elected MiLB FA, Released) with NO New Team next to him, who has 2026 Triple-A Statcast data, plus SEASON_RELEASED. A player with MLB time is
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
    --retag reads the MiLB2026 scratch tabs (NEW and R5) again, grades them on this machine and refreshes the re-tagged grade cache. No site
    update is needed.
    (the sheet as File > Download > Microsoft Excel, or the {tab: rows} JSON the sync tools use)

The same run also writes data/rule5_eligible.json, the rows behind the Rule 5 tabs (2026-11-30, per Wally): the players of
a Rule 5 eligibility list (CSV: Player, Team, Pos, Age, FV, Org Rank, Level, Signed, Bats, Throws, Acquired) who have 2026
Triple-A data in the same pools. Same row format, same rulers, same Triple-A average row; `team` is his organization.
The list holds no ids, so a player is matched to a pool player by name AND birth date (the list's Age against the
official line's birth date), then by hand for a spelling the list writes another way (RULE5_IDS). A name with no pool
player of that age is left out: no Triple-A data, which is the tab's rule. A player who is on a Free Agents tab (the
MLB list, data/free_agents.json, or a row of the AAA Free Agents tabs) is left out too (per Wally 2026-11-30).
    --rule5 /path/to/rule-5-all.csv   read a new list; with no flag the run uses the last list read
                                      (data/_milb2026/rule5_list.csv), and writes no Rule 5 file when there is none.
Since 2026-12-04 (per Wally: no MLB phase of the Rule 5 Draft) the list is the MINOR LEAGUE phase list,
data/_milb2026/rule5_minors_list.csv, made from the rows of the `2026 Rule 5` workbook. It carries an mlbId column, and
a row with an mlbId is matched by that id alone (its Age can be blank). The rows of the same players below Triple-A
are a second file, data/rule5_misc.json, from scripts/builders/build_rule5_misc.py.
"""
import csv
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
from pipeline.utils import PCTL_BF_PER_GAME_MLB, SP_GS_RATIO  # noqa: E402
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
# Re-tagged Stuff+, Loc+ and Pitcher+ (2026-11-29, per Wally). The MiLB2026 NEW tab holds pitchers whose pitch types he re-tagged by hand.
# For a pitcher on these tabs who is also in NEW, Stuff+ and Loc+ are graded HERE, on this machine, from his NEW-tab rows of the
# Triple-A regular season (the pool's own games, the tab's pitch types), by the code the AAA pitcher pool and the cards use
# (cards.pitcher._build_scratch_league_context: one model rule, height by id). Pitcher+ is scored again on those grades,
# shifted to the Triple-A scale, on the pool's baseline. No site update is needed after a re-tag: `--retag` reads the NEW tab,
# grades it and rewrites the cache; a plain run applies the cache as it stands.
# Until 2026-11-29 the grades were read from the tab's Stuff+ / Loc+ columns, which CI writes. That needed a site update after
# every re-tag, CI does not grade a NEW row that is also on the ROC or AAA tab, and CI grades a pitcher with MLB time by a
# model that saw his MLB results (see the model rule in cards.pitcher._scratch_stuff_scores).
# The cache holds each pitch's unrounded MLB-scale grades, so a pool rebuild (a new Triple-A shift) needs no new read.
# No pitch counts twice: one row per PitchID (a repeated PitchID stops the run), and a pitcher with more NEW pitches than
# the pool holds stops the run.
RETAG_CACHE = os.path.join(DATA, '_milb2026', 'new_tab_stuff.json')
RETAG_FORMAT = 4
# Since 2026-11-30 (per Wally) the re-tag reads EVERY scratch tab of the workbook (pipeline.fetch.SCRATCH_TABS: NEW and R5),
# so a pitcher re-tagged in the R5 tab gets his re-tagged grades on the Rule 5 tabs. Each tab is graded as its own frame,
# because a pitcher's fastball reference comes from his own rows on that tab. A pitcher on two tabs takes the LAST tab in
# RETAG_TAB_ORDER; the run names him.
RETAG_TAB_ORDER = ('NEW', 'R5')
# A pitcher whose hand-made pitch types are in the Rochester tabs (ROC and AAA) and not in a scratch tab (per Wally
# 2026-12-02: Paxton Schultz). {tab label: {mlbId: sheet name}}. Only these pitchers are read from those tabs, each is
# graded like a scratch-tab pitcher, and a scratch tab wins when he is on both. A pitcher whose Triple-A season was with
# another club (Matt Waldron, El Paso) has no rows there: his Triple-A pitch types are the corpus ones and he keeps
# the pool value.
RETAG_TEAM_TABS = {'ROC': {'687606': 'Schultz, Paxton'}}
RETAG_SOURCES = tuple(RETAG_TEAM_TABS) + RETAG_TAB_ORDER      # later wins
# The last offseason sheet this builder read, kept so a run with no sheet path (a --retag, a pool rebuild) uses the same
# sheet. Give a path again whenever the sheet changed.
# A re-tagged grade is used only when the graded NEW pitches cover at least this share of the pitcher's Triple-A season.
# Below the line the NEW tab does not hold his season, the pool value stays and the run says so. The line is a convention
# inside a wide gap: on 2026-11-29 every pitcher was at .94 or more, or at .06.
RETAG_MIN_COVERAGE = 0.90
SHEET_COPY = os.path.join(DATA, '_milb2026', 'offseason_sheet.json')
# ---- Rule 5 tabs (2026-11-30, per Wally)
OUT_R5 = os.path.join(DATA, 'rule5_eligible.json')
MLB_ERA = os.path.join(DATA, '_milb2026', 'aaa_mlb_era_2027.json')      # scripts/research/projection/aaa_to_mlb_era.py apply
R5_COPY = os.path.join(DATA, '_milb2026', 'rule5_list.csv')        # the last list read; its mtime is the list's date
R5_PITCHER_POS = {'SP', 'RP', 'SP/RP'}                              # every other Pos on the list is a position player
R5_TEAM = {'CHW': 'CWS', 'WSN': 'WSH'}                             # the list's club codes -> the site's
# Role on the Rule 5 tabs AND the AAA Free Agents tabs is the site's rule (Utils.isStarter: GS / G above SP_GS_RATIO) on
# the Triple-A line the row shows, not the list's or the sheet's label (per Wally 2026-11-30). The Rule 5 list writes a
# pitcher's organization role: on the first build 24 of 64 "SP" had half or fewer of their Triple-A games as starts
# (Minton 8 G, 0 GS), and the Role filter showed them. On the offseason sheet 11 of 190 labels disagreed. The label is
# kept on the row as sheetPos, and is the role only for a pitcher with no official Triple-A games.
# The list's Age is a decimal as of the list's date. A pool player is the same person when his age on the day the list
# was saved is within this many years of it. Measured 2026-11-30 on 319 same-name pairs: 316 fall inside -.02 to +.09
# (the list ran about two weeks old), and the other 3 are 0.7 to 1.9 years away, three different people. Any value from
# .1 to .6 gives the same matches, so the line is a convention inside that gap.
R5_AGE_TOL = 0.25
# A list spelling the pool writes another way, found 2026-11-30 by last name + birth date + position:
# (list name, list club) -> MLB id.
RULE5_IDS = {
    ('Andrew F. Moore', 'PIT'): 681097,        # Andrew Moore, 1999-08-11
    ('Christhian Tortosa', 'PIT'): 665993,     # Cristhian Tortosa, 1998-10-30
    ('Hunter S. Owen', 'KCR'): 694818,         # Hunter Owen, 2002-01-30
    ('John Bertrand', 'SFG'): 802609,          # John Michael Bertrand, 1998-02-08
    ('Kohl Franklin (chc)', 'ARI'): 681673,    # Kohl Franklin, 1999-09-09
    ('Mike Walsh', 'PIT'): 805315,             # Michael Walsh, 2001-01-17
    ('Ryan M. Webb', 'CLE'): 669067,           # Ryan Webb, 1999-04-19 (Jacob Webb, 1999-03-23, is another pitcher)
    ('Zachary Leigh', 'CHC'): 684949,          # Zac Leigh, 1997-11-14
    # The list's Age is wrong for these two; the birth date is MLB.com's (per Wally 2026-11-30). Each name is one person
    # in the MLB people feed, on the Triple-A club of the list's organization, with the list's throwing hand.
    ('Ben Wereski', 'CIN'): 686844,            # MLB.com 1998-06-22 (age 28.4 on the list's date; the list says 29.1); Louisville
    ('Wilian Bormie', 'TEX'): 693781,          # MLB.com 2001-04-07 (25.6; the list says 23.7); Round Rock
}
# Players the list does not have, added by hand (per Wally): MLB id -> the list's fields. The role comes from his Triple-A
# line like every other row. A hand entry obeys the other rules: no pool row or a Free Agents tab row means no Rule 5 row.
# Empty since 2026-12-04: the list is the minor league phase list now, and the one hand entry (Jared Simpson, 688692) was
# for the MLB phase.
RULE5_ADD = {}
# Sean Sullivan (PIT, RP, 26.1 on the list) is MLB id 696155, born 2000-10-02, right-handed: 9.2 IP at Double-A and 5.1 at
# Single-A in 2026, no Triple-A game, so he has no row. The pool's Sean Sullivan (807743, born 2002-07-22, left-handed,
# Albuquerque) is the pitcher on the White Sox 40-man roster and is not on the list. Checked 2026-11-30, per Wally.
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
# Free agents the sheet does not hold, per Wally 2026-12-02: released DURING the season, and the sheet's Released column
# starts in late September. id -> (name, organization he left, position, release date in the MLB transactions feed). All
# are in the NEW tab. SIGNED / RETIRED / REMOVED and a sheet row win, so `build_free_agents.py --remove` takes one off.
SEASON_RELEASED = {
    658551: ('Junior Fernández', 'MIL', 'RHRP', '2026-07-16'),      # then Sultanes de Monterrey 2026-08-04
    674944: ('Sean Guenther', 'DET', 'LHRP', '2026-07-31'),
    678226: ('Daysbel Hernández', 'ATL', 'RHRP', '2026-07-07'),
    628708: ('Yunior Marte', 'PIT', 'RHRP', '2026-07-04'),          # not 805074, the Giants reliever of the same name
    686763: ('Gunner Mayer', 'SEA', 'RHRP', '2026-08-22'),
    606160: ('Rafael Montero', 'NYY', 'RHRP', '2026-08-10'),
    686745: ('Zach Peek', 'NYM', 'RHRP', '2026-09-09'),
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


def rule5_players(path, pool_ids, lines):
    """{mlbId: row dict} for the players of the Rule 5 list who are in a Triple-A pool, and the list rows left out.
    pool_ids: ids (int) in either pool. lines: {mlbId: official Triple-A line} (name, birth)."""
    from collections import defaultdict
    with open(path, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    need = {'Player', 'Team', 'Pos', 'Age', 'Level', 'Throws'}
    if not rows or not need <= set(rows[0]):
        sys.exit(f'{path} is not a Rule 5 list: columns {sorted(need)} are needed. Nothing written.')
    ref = date.fromtimestamp(os.path.getmtime(path))

    def age_on_ref(birth):
        y, m, d = (int(x) for x in birth.split('-'))
        return (ref - date(y, m, d)).days / 365.25
    cand = defaultdict(list)
    for mid in pool_ids:
        ln = lines.get(mid)
        if ln and ln.get('birth'):
            cand[B.norm_name(ln['name'])].append(mid)
    by_id, no_pool, age_off, twice = {}, [], [], []
    for x in rows:
        hand = RULE5_IDS.get((x['Player'], x['Team']))
        if (x.get('mlbId') or '').strip():
            hand = int(x['mlbId'])                # a list that carries the MLB id is matched by it alone
        if hand is not None:
            ok = [hand] if hand in pool_ids else []
            near = ok
        else:
            near = cand.get(B.norm_name(x['Player']), [])
            ok = [m for m in near if abs(age_on_ref(lines[m]['birth']) - float(x['Age'])) < R5_AGE_TOL]
        if len(ok) != 1:
            (age_off if near else no_pool).append(x)
            continue
        mid = ok[0]
        if mid in by_id:
            twice.append(x)
            continue
        pos = x['Pos'].strip()
        is_p = pos in R5_PITCHER_POS
        by_id[mid] = {'tab': R5_TEAM.get(x['Team'], x['Team']), 'kind': 'Rule 5 eligible', 'date': None, 'pos': pos,
                      'level': x['Level'].strip(), 'isPitcher': is_p, 'role': pos.split('/')[0] if is_p else None,
                      'name': x['Player'], 'extra': {'fv': x.get('FV') or None, 'orgRank': int(x['Org Rank']) if x.get('Org Rank') else None,
                                                     'acquired': x.get('Acquired') or None, 'listThrows': x.get('Throws') or None,
                                                     'listBats': x.get('Bats') or None}}
    for mid, x in RULE5_ADD.items():
        if mid in by_id:
            sys.exit(f"RULE5_ADD: {x['Player']} ({mid}) is on the list now; remove the hand entry. Nothing written.")
        if mid not in pool_ids:
            print(f"   RULE5_ADD: {x['Player']} ({mid}) has no Triple-A pool row; no Rule 5 row for him.")
            continue
        pos = x['Pos']
        is_p = pos in R5_PITCHER_POS
        by_id[mid] = {'tab': R5_TEAM.get(x['Team'], x['Team']), 'kind': 'Rule 5 eligible', 'date': None, 'pos': pos, 'level': x['Level'],
                      'isPitcher': is_p, 'role': pos.split('/')[0] if is_p else None, 'name': x['Player'],
                      'extra': {'fv': None, 'orgRank': None, 'acquired': None, 'listThrows': x.get('Throws'), 'listBats': x.get('Bats'),
                                'addedByHand': True}}
    if twice:
        sys.exit('Rule 5 list: two rows resolve to one MLB id: ' + ', '.join(x['Player'] for x in twice) + '. Nothing written.')
    return by_id, rows, no_pool, age_off, ref


def grade_new_tab(new_rows, tab='NEW', level='AAA'):
    """{mlbId: {'name', 'n', 'g': [[pitch type, Stuff+, Loc+ group, Loc+, velocity], ...]}} for each NEW-tab pitcher's Triple-A
    regular-season pitches, graded here on the tab's pitch types. Both grades are unrounded and on the MLB scale.
    A pitcher is identified through the game: (gamePk, name) in the corpus player table, never by name alone.
    `level` names another corpus level (build_rule5_misc.py grades the Single-A and Rookie rows this way)."""
    import csv
    import gzip
    from collections import defaultdict
    import pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'research', 'cards'))
    import aaa_pitcher_pool as AP
    import cards.pitcher as P
    import stuff_plus.train_stuff as TS
    from pipeline.utils import is_no_pitch
    man = pd.read_csv(os.path.join(DATA, '_milb2026', 'manifest.csv'), usecols=['game_pk', 'level', 'gameType'])
    aaa_reg = set(man[(man.level == level) & (man.gameType == 'R')].game_pk.astype(str))
    ids = {}
    with gzip.open(os.path.join(DATA, '_milb2026', 'players.csv.gz'), 'rt') as fh:
        for r in csv.DictReader(fh):
            ids.setdefault((r['game_pk'], r['name']), set()).add(r['mlbId'])
    seen, by = set(), defaultdict(list)
    for p in new_rows:
        if p['PitchID'] in seen:
            sys.exit(f"The {tab} tab lists PitchID {p['PitchID']} more than once ({p['Pitcher']}); a pitch would count twice. "
                     'Nothing written. Remove the repeated rows from the tab.')
        seen.add(p['PitchID'])
        pk = p['PitchID'].split('_')[0]
        m = ids.get((pk, p['Pitcher']))
        if pk not in aaa_reg or not m or len(m) != 1 or is_no_pitch(p):
            continue
        by[next(iter(m))].append(p)
    norm = {}
    for mid, rows in by.items():
        rows.sort(key=lambda r: (r['Game Date'], r['PitchID']))
        norm[mid] = [P._normalize_scratch_pitch(r) for r in rows]
    # Height by id, handed to train_stuff as a name map (it keys on the pitcher name), as the pool builder does.
    hid = AP.heights_by_id(norm)
    hmap = dict(AP._BASE_HEIGHTS or {})
    hmap.update({pl[-1]['Pitcher']: float(hid[str(mid)]) for mid, pl in norm.items() if hid.get(str(mid)) is not None})
    TS._HEIGHTS = hmap
    ctx = P._build_scratch_league_context(norm, stuff_k_shrink=P.K_SHRINK_DAILY, keep_cont=True)
    s_cont = ctx['stuff_cont_by_pid']
    out = {}
    for mid, pl in norm.items():
        g = []
        for p in pl:
            lc = ctx['loc_cont_fn'](p)
            g.append([p.get('Pitch Type'), s_cont.get(str(p.get('PitchID') or '')),
                      ctx['loc_group_fn'](p) if lc is not None else None, lc, P.sf(p.get('Velocity'))])
        out[mid] = {'name': pl[-1]['Pitcher'], 'n': len(pl), 'g': g}
    return out


def retag_means(grades, shift):
    """The pool builder's own aggregation, per NEW-tab pitcher: 'stuff' / 'loc' the mean of the whole-number grades on the
    MLB scale, 'stuffAAA' / 'locAAA' the same pitches on the Triple-A scale (each grade less the pool's shift for its
    pitch type or location group, then rounded), which is what Pitcher+ reads."""
    mean = lambda v: sum(v) / len(v) if v else None
    out = {}
    for mid, e in grades.items():
        s, sA, l, lA, fb = [], [], [], [], []
        for pt, sg, grp, lc, velo in e['g']:
            if pt in ('FF', 'SI') and velo is not None:
                fb.append(velo)
            if pt and sg is not None:
                s.append(int(round(sg))); sA.append(int(round(sg - shift['stuff'].get(pt, 0.0))))
            if grp is not None and lc is not None:
                l.append(int(round(lc))); lA.append(int(round(lc - shift['loc'].get(str(grp), 0.0))))
        if s:
            out[mid] = {'stuff': mean(s), 'stuffAAA': mean(sA), 'loc': round(mean(l), 1) if l else None,
                        'locAAA': round(mean(lA), 1) if lA else None,
                        # every FF and SI together, the rule of process_data and the cards (1 decimal, as the pool stores it)
                        'fbVelo': round(mean(fb), 1) if fb else None,
                        'hasVelo': any(x[4] is not None for x in e['g']), 'n': e['n'], 'graded': len(s), 'name': e['name']}
    return out


def refresh_retag_cache():
    """Read every scratch tab, grade its Triple-A regular-season pitches here and rewrite the re-tagged grade cache."""
    from pipeline.fetch import SCRATCH_TABS, read_scratch_tab_pitches
    if set(SCRATCH_TABS) != set(RETAG_TAB_ORDER):
        sys.exit(f'The scratch tabs are {SCRATCH_TABS} and RETAG_TAB_ORDER is {RETAG_TAB_ORDER}. Put the new tab in '
                 'RETAG_TAB_ORDER (the last tab wins for a pitcher on two). The cache is NOT rewritten.')
    with open(POOL_P) as f:
        pool = json.load(f)['pitchers']
    tabs, notes = {}, []
    for tab in RETAG_TAB_ORDER:
        rows = read_scratch_tab_pitches(tab)
        got = grade_new_tab(rows, tab)
        n = sum(e['n'] for e in got.values())
        ns = sum(1 for e in got.values() for x in e['g'] if x[1] is not None)
        # NEW is the large tab: a short read of it is a failed read. R5 can be small, or empty.
        if (tab == 'NEW' and len(got) < 20) or ns < 0.95 * n:
            sys.exit(f'Only {len(got)} {tab}-tab pitchers and {ns} of {n} pitches came back with a Stuff+; the cache is NOT rewritten. '
                     f'Check the {tab} tab and stuff_plus/stuff_models.pkl.')
        over = [(v['name'], v['n'], pool[m]['count']) for m, v in got.items() if m in pool and v['n'] > pool[m]['count']]
        if over:
            sys.exit(f'These pitchers have MORE Triple-A pitches in the {tab} tab than the season holds (name, {tab}, season): {over}. '
                     'A pitch is listed twice or under the wrong game. The cache is NOT rewritten.')
        tabs[tab] = got
        notes.append(f'{tab} tab read: {len(rows)} rows, {len(got)} pitchers and {n} Triple-A regular-season pitches graded here ({ns} with a Stuff+)')
    from pipeline.fetch import DIVISION_WORKBOOK_IDS, EXTRA_TABS_WORKBOOK, _gspread_client, read_pitches_from_sheet
    for label, want in RETAG_TEAM_TABS.items():
        rows = [p for p in read_pitches_from_sheet(_gspread_client(), DIVISION_WORKBOOK_IDS[EXTRA_TABS_WORKBOOK], only_tabs={'ROC', 'AAA'})
                if p.get('Pitcher') in set(want.values())]
        for p in rows:                       # tagged as read_scratch_tab_pitches tags a scratch row
            p['_source'] = 'NEW'
            p['_sheetPTeam'] = p.get('PTeam')
            p['PTeam'] = 'NEW'
        got = {m: e for m, e in grade_new_tab(rows, label).items() if m in want}
        lost = [n for m, n in want.items() if m not in got]
        if lost:
            sys.exit(f'RETAG_TEAM_TABS: no Triple-A regular-season pitch in the ROC / AAA tabs for {lost}. The cache is NOT rewritten.')
        over = [(v['name'], v['n'], pool[m]['count']) for m, v in got.items() if m in pool and v['n'] > pool[m]['count']]
        if over:
            sys.exit(f'RETAG_TEAM_TABS: more pitches in the ROC / AAA tabs than the season holds (name, tabs, season): {over}. The cache is NOT rewritten.')
        tabs[label] = got
        notes.append(f'{label} / AAA tabs read for {len(want)} named pitchers: ' + ', '.join(
            f"{e['name']} {e['n']} pitches ({sum(1 for x in e['g'] if x[1] is not None)} with a Stuff+)" for e in got.values()))
    notes += keep_removed(tabs)
    with open(RETAG_CACHE + '.tmp', 'w') as f:
        json.dump({'format': RETAG_FORMAT, 'read': date.today().isoformat(), 'tabs': tabs}, f, ensure_ascii=False)
    os.replace(RETAG_CACHE + '.tmp', RETAG_CACHE)
    for line in notes:
        print(line)
    print(f'   -> {os.path.relpath(RETAG_CACHE, ROOT)}')


def keep_removed(tabs):
    """Carry a pitcher who left the scratch tabs over from the old cache, into `tabs` (per Wally 2026-12-02: his hand-made pitch
    types stay). Only a pitcher on NO tab of this read is carried, so one who moved between tabs takes the new tab. His rows
    are gone, so his grades are those of the last read that had him; 'kept' is that date. Returns the lines to print."""
    if not os.path.exists(RETAG_CACHE):
        return []
    with open(RETAG_CACHE) as f:
        old = json.load(f)
    if old.get('format') != RETAG_FORMAT:
        return [f"WARNING: the old re-tag cache is format {old.get('format')}, not {RETAG_FORMAT}; pitchers removed from the scratch tabs are NOT kept"]
    here = {m for got in tabs.values() for m in got}
    kept = []
    for tab in RETAG_SOURCES:
        for mid, e in (old['tabs'].get(tab) or {}).items():
            if mid not in here:
                e = dict(e, kept=e.get('kept') or old['read'])
                tabs.setdefault(tab, {})[mid] = e
                kept.append(f"{e['name']} ({tab}, graded {e['kept']})")
    return [f'kept from the old cache, {len(kept)} pitchers no longer on a tab: ' + ', '.join(kept)] if kept else []


def merged_retag(tabs):
    """One {mlbId: grades} from the cache's per-tab grades; a pitcher on two tabs takes the last tab of RETAG_TAB_ORDER."""
    out, src = {}, {}
    for tab in RETAG_SOURCES:
        for mid, e in (tabs.get(tab) or {}).items():
            if mid in out:
                print(f"   re-tag: {e['name']} is on the {src[mid]} and {tab} tabs; the {tab} tab is used ({e['n']} pitches against {out[mid]['n']})")
            out[mid], src[mid] = e, tab
    return out, src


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
    args = [a for a in sys.argv[1:] if a != '--retag']
    r5_path = None
    if '--rule5' in args:
        i = args.index('--rule5')
        if i + 1 >= len(args):
            sys.exit('--rule5 needs the path of the list (a CSV). Nothing read, nothing written.')
        r5_path = os.path.expanduser(args[i + 1])
        if not os.path.exists(r5_path):
            sys.exit(f'No file at {r5_path}. Nothing read, nothing written.')
        del args[i:i + 2]
    elif os.path.exists(R5_COPY):
        r5_path = R5_COPY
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
    if '--retag' in sys.argv:
        refresh_retag_cache()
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
    n_rel = 0
    for mid, (name, org, pos, day) in SEASON_RELEASED.items():
        if mid in blocked or mid in by_id:
            continue
        by_id[mid] = {'tab': org, 'kind': 'released', 'date': day, 'pos': pos, 'name': name, 'level': 'AAA', 'raw': name}
        n_rel += 1
    print(f'SEASON_RELEASED: {n_rel} of {len(SEASON_RELEASED)} players added by hand (released during the season)')
    # Players who are not free agents, added by hand (B.LOCKOUT_LIMBO, per Wally 2026-12-02): designated for assignment
    # and held there by the lockout. They are not on the sheet's departure columns, so they have no date; the role comes
    # from the Triple-A line like every other row. A sheet row for the same player wins.
    n_limbo = 0
    for mid, (name, org, pos) in B.LOCKOUT_LIMBO.items():
        if mid in blocked or mid in by_id:
            continue
        by_id[mid] = {'tab': org, 'kind': 'DFA (lockout)', 'date': None, 'pos': pos, 'name': name, 'level': '',
                      'raw': name, 'isPitcher': pos in ('RHP', 'LHP'), 'role': None}
        n_limbo += 1
    print(f'LOCKOUT_LIMBO: {n_limbo} of {len(B.LOCKOUT_LIMBO)} players added by hand (not free agents)')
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
    hd_anchor = float(pool_p['hdera']['anchor'])
    # The third angle (2026-11-30, per Wally), two numbers from scripts/research/projection/aaa_to_mlb_era.py: the
    # chance that he throws an MLB pitch next season (mlbChance), and the MLB ERA to expect IF he does (mlbEraProj:
    # his forecast MLB K% and BB% at the MLB price of a strikeout and a walk, plus Stuff+ and Triple-A workload; fit on
    # 2023-2025 -> the next MLB season, held out by season; r .19, so the values sit close together). Both rank inside
    # the Triple-A pitchers on Savant's line, like every other outcome here. Under that script's 100-pitch floor a
    # pitcher has neither. A re-tagged pitcher's two numbers move by the script's own Stuff+ slopes (mlb_stuff).
    mlb_era, mlb_stuff = {}, None
    if os.path.exists(MLB_ERA):
        with open(MLB_ERA) as f:
            _me = json.load(f)
        mlb_era, mlb_stuff = _me['pitchers'], _me['stuff']
        if _me['built'] < pool_p['meta']['built']:
            print(f"   WARNING: {os.path.relpath(MLB_ERA, ROOT)} ({_me['built']}) is older than the pool ({pool_p['meta']['built']}). "
                  'Run: .venv/bin/python scripts/research/projection/aaa_to_mlb_era.py apply')
    else:
        print(f'MLB ERA expectation: NO file at {os.path.relpath(MLB_ERA, ROOT)}; the column is blank. '
              'Build it: .venv/bin/python scripts/research/projection/aaa_to_mlb_era.py apply')
    _qm = [m for m, r in pool_p['pitchers'].items()
           if m in mlb_era and tg.get(r['club']) and (r.get('tbf') or 0) >= PCTL_BF_PER_GAME_MLB * tg[r['club']]]
    sig = lambda x: 1.0 / (1.0 + float(np.exp(-x)))
    quant_mlb = [float(x) for x in np.percentile([mlb_era[m]['era'] for m in _qm], np.arange(101))] if len(_qm) >= 50 else None
    quant_chance = [float(x) for x in np.percentile([sig(mlb_era[m]['logit']) for m in _qm], np.arange(101))] if len(_qm) >= 50 else None
    inv_p = {k: low_is_good(mlb_p, k) for k in P_KEYS + list(MLB_RULED)}
    inv_p['hdERA'] = True if inv_p.get('hdERA') is None else inv_p['hdERA']
    retag, retag_src = {}, {}
    if os.path.exists(RETAG_CACHE):
        with open(RETAG_CACHE) as f:
            _rt = json.load(f)
        if _rt.get('format') != RETAG_FORMAT:
            print(f're-tagged Stuff+: {os.path.relpath(RETAG_CACHE, ROOT)} is in an old format; it is NOT used. '
                  'Every Stuff+ is the pool value. Build it with --retag.')
        else:
            _merged, retag_src = merged_retag(_rt['tabs'])
            retag = retag_means(_merged, pool_p['shift'])
            print(f"re-tagged Stuff+: cache of {len(retag)} pitchers ("
                  + ', '.join(f"{t} tab {sum(1 for m in retag if retag_src[m] == t)}" for t in RETAG_SOURCES)
                  + f"), graded here on {_rt['read']} (refresh with --retag)")
            if _rt['read'] < pool_p['meta']['built']:
                print(f"   WARNING: the cache ({_rt['read']}) is older than the pool ({pool_p['meta']['built']}). After a retrain or a "
                      'grade design change, run this with --retag so both use one model.')
            _old = [e['name'] for e in _merged.values() if e.get('kept') and e['kept'] < pool_p['meta']['built']]
            if _old:
                print(f"   WARNING: {len(_old)} pitchers removed from the scratch tabs carry grades older than the pool: {', '.join(_old)}. "
                      'A --retag cannot grade them again; put their rows back in a tab first.')
    else:
        print(f're-tagged Stuff+: NO cache at {os.path.relpath(RETAG_CACHE, ROOT)}; every Stuff+ is the pool value. Build it with --retag.')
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
        return dict({'mlbId': mid, 'team': d['tab'], 'faDate': d['date'], 'faAge': B.baseball_age(b, SEASON + 1) if b else None,
                     'sheetPos': d['pos'], 'sheetLevel': d['level'] or None, 'faStatus': d['kind']}, **(d.get('extra') or {}))

    def rows_for(by_id):
        """(pitcher rows, hitter rows, re-tagged count, pitchers the NEW tab covers too little) for {mlbId: list row}."""
        n_retag, retag_short = 0, []
        pitchers, hitters = [], []
        for mid, d in by_id.items():
            is_p = d['isPitcher'] if 'isPitcher' in d else bool(PITCHER_LABEL.match(d['pos']))
            if is_p and str(mid) in pool_p['pitchers']:
                s = pool_p['pitchers'][str(mid)]
                row = base(mid, d)
                row.update(pitcher=s['name'], aaaClub=s['club'], throws=s.get('throws'), count=s.get('count'),
                           faRole=d['role'] if 'role' in d else ('SP' if d['pos'].endswith('SP') else ('RP' if d['pos'].endswith('RP') else None)))
                ln = lines['pitching'].get(mid) or {}
                if (ln.get('gamesPitched') or 0) > 0:
                    row['faRole'] = 'SP' if (ln.get('gamesStarted') or 0) / ln['gamesPitched'] > SP_GS_RATIO else 'RP'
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
                    row.update(stuffScorePool=row['stuffScore'], stuffScore=rt['stuff'], stuffSource=retag_src[str(mid)] + ' tab', stuffPitches=rt['graded'])
                    # FB Velo follows the re-tagged pitch types too; no FF or SI there means no value. An entry that
                    # carries no velocity at all keeps the pool's FB Velo.
                    if rt['hasVelo']:
                        row.update(fbVeloPool=row['fbVelo'], fbVelo=rt['fbVelo'])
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
                # hdERA+ (2026-11-30, per Wally): the descriptive number beside Pitcher+, the predictive one. It is the
                # shipped construction (pipeline/eraplus.py: 200 - 100 x hdERA / anchor) on the Triple-A anchor of the
                # pool's hdera block, so 100 is the Triple-A average and a point is 1% of deserved run prevention. It
                # is hdERA on another scale, so it takes hdERA's rank. Stored unrounded; the site rounds it.
                if str(mid) in mlb_era:
                    me = mlb_era[str(mid)]
                    era_v, logit_v = me['era'], me['logit']
                    if rt and s.get('stuffScoreMLB') is not None:
                        # the re-tagged Stuff+ in place of the pool's, through the model's own shrink and slopes
                        n_ = s.get('count') or 0
                        dz = (rt['stuff'] - s['stuffScoreMLB']) / mlb_stuff['sd'] * n_ / (n_ + mlb_stuff['k'])
                        era_v += mlb_stuff['dEraPerZ'] * dz
                        logit_v += mlb_stuff['dLogitPerZ'] * dz
                    row.update(mlbEraProj=era_v, mlbChance=sig(logit_v), mlbKProj=me['k'], mlbBBProj=me['bb'])
                    if quant_mlb:
                        row['mlbEraProj_pctl'] = 100 - rank_in_quantiles(quant_mlb, era_v)     # a low ERA is good
                        row['mlbChance_pctl'] = rank_in_quantiles(quant_chance, row['mlbChance'])
                if row.get('hdERA') is not None:
                    row['hdERAPlus'] = 200.0 - 100.0 * row['hdERA'] / hd_anchor
                    if row.get('hdERA_pctl') is not None:
                        row['hdERAPlus_pctl'] = row['hdERA_pctl']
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
        return pitchers, hitters, n_retag, retag_short

    pitchers, hitters, n_retag, retag_short = rows_for(by_id)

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
    avg_p['hdERAPlus'] = 200.0 - 100.0 * avg_p['hdERA'] / hd_anchor if avg_p.get('hdERA') is not None else None
    _mv = [(mlb_era[m]['era'], sig(mlb_era[m]['logit']), r['count']) for m, r in pool_p['pitchers'].items() if m in mlb_era and r.get('count')]
    avg_p['mlbEraProj'] = sum(a * c for a, _b, c in _mv) / sum(c for _a, _b, c in _mv) if _mv else None
    avg_p['mlbChance'] = sum(b for _a, b, _c in _mv) / len(_mv) if _mv else None        # per pitcher: it is a count of pitchers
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
    print(f're-tagged Stuff+ applied to {n_retag} of {len(pitchers)} pitchers (the scratch-tab pitchers who are on these tabs)')
    if retag_short:
        print(f'   NOT re-tagged, the NEW tab holds under {RETAG_MIN_COVERAGE:.0%} of the Triple-A season: '
              + '; '.join(retag_short) + '. They keep the pool value.')
    print(f'wrote {os.path.relpath(OUT, ROOT)}: {len(pitchers)} pitchers, {len(hitters)} hitters '
          f'({n_fg} hitters on the FanGraphs Triple-A line, {len(hitters) - n_fg} on the corpus line; {os.path.getsize(OUT) // 1024} KB)')
    _got = {r['mlbId'] for r in pitchers + hitters}
    for mid, (name, _org, _pos) in B.LOCKOUT_LIMBO.items():
        if mid not in blocked and mid not in _got:
            print(f'   LOCKOUT_LIMBO {name} ({mid}) has no Triple-A pool row; he is not on the AAA tabs.')
    for d in no_id:
        print(f'   NO ID, left out: {d["tab"]} {d["kind"]} "{d["raw"]}"')
    if bad:
        print(f'   {len(bad)} undated cells have no id and were not read (most are DSL or complex-league releases).')

    # ---- the Rule 5 tabs: the same rows for the players of the Rule 5 list
    if r5_path is None:
        print(f'Rule 5: no list (no --rule5 path and no {os.path.relpath(R5_COPY, ROOT)}); {os.path.relpath(OUT_R5, ROOT)} not written.')
        return
    all_lines = {**lines['hitting'], **lines['pitching']}
    pool_ids = {int(k) for k in pool_p['pitchers']} | {int(k) for k in pool_h}
    r5, r5_rows, no_pool, age_off, r5_ref = rule5_players(r5_path, pool_ids, all_lines)
    # A player on a Free Agents tab is not on the Rule 5 tabs (per Wally 2026-11-30): the offseason sheet has him unsigned.
    with open(B.OUT) as f:
        on_fa = {e['mlbId'] for e in json.load(f)['players']}
    on_fa |= {r['mlbId'] for r in pitchers + hitters}
    r5_fa = {m: d for m, d in r5.items() if m in on_fa}
    r5 = {m: d for m, d in r5.items() if m not in on_fa}
    r5_p, r5_h, r5_retag, r5_short = rows_for(r5)
    # a pitcher on the list must throw with the hand the pool has; a wrong hand is a wrong person
    wrong = [f"{r['pitcher']} (list {r['listThrows']}, pool {r['throws']})" for r in r5_p if r.get('throws') and r.get('listThrows') and r['throws'] != r['listThrows']]
    if wrong:
        sys.exit('Rule 5: throwing hand differs between the list and the pool: ' + '; '.join(wrong) + '. Nothing written for Rule 5.')
    side = len(r5) - len(r5_p) - len(r5_h)
    print(f'Rule 5 list ({os.path.basename(r5_path)}, dated {r5_ref.isoformat()}): {len(r5_rows)} players, {len(r5) + len(r5_fa)} matched to a Triple-A pool player '
          f'({sum(1 for k in RULE5_IDS if RULE5_IDS[k] in r5 or RULE5_IDS[k] in r5_fa)} by RULE5_IDS), {len(no_pool)} with no pool player of that name, '
          f'{len(age_off)} with a pool player of that name and another birth date')
    print(f'   by the list Level of the {len(no_pool) + len(age_off)} left out: '
          + ', '.join(f'{lv or "blank"} {n}' for lv, n in sorted(__import__("collections").Counter(x['Level'] for x in no_pool + age_off).items())))
    print(f'   {len(r5_fa)} matched players are on a Free Agents tab and were left out: ' + ', '.join(sorted(d['name'] for d in r5_fa.values())))
    for x in age_off:
        print(f"   NOT the same person (name matches, birth date does not), left out: {x['Player']} ({x['Team']}, {x['Pos']}, age {x['Age']})")
    if side:
        print(f'   {side} matched players have no row: a pitcher with no pitcher-pool row, or a position player with no hitter-pool row')
    if len(r5_p) < 20 or len(r5_h) < 20:
        sys.exit(f'Rule 5: only {len(r5_p)} pitchers and {len(r5_h)} hitters; the list or the pools are short. Nothing written for Rule 5.')
    out5 = {'generatedAt': date.today().isoformat(), 'listDate': r5_ref.isoformat(), 'season': SEASON, 'ageSeason': SEASON + 1,
            'poolBuilt': pool_p['meta']['built'], 'averages': {'pitchers': avg_p, 'hitters': avg_h},
            'pitchers': sorted(r5_p, key=lambda r: r['mlbId']), 'hitters': sorted(r5_h, key=lambda r: r['mlbId'])}
    with open(OUT_R5 + '.tmp', 'w') as f:
        json.dump(out5, f, separators=(',', ':'), ensure_ascii=False)
    os.replace(OUT_R5 + '.tmp', OUT_R5)
    if r5_path != R5_COPY:
        import shutil
        shutil.copy2(r5_path, R5_COPY)          # copy2 keeps the mtime, which is the list's date
    print(f're-tagged Stuff+ applied to {r5_retag} of {len(r5_p)} Rule 5 pitchers')
    if r5_short:
        print(f'   NOT re-tagged, the NEW tab holds under {RETAG_MIN_COVERAGE:.0%} of the Triple-A season: ' + '; '.join(r5_short))
    print(f'wrote {os.path.relpath(OUT_R5, ROOT)}: {len(r5_p)} pitchers, {len(r5_h)} hitters ({os.path.getsize(OUT_R5) // 1024} KB)')


if __name__ == '__main__':
    main()

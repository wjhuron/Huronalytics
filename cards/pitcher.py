"""
Batch Pitcher Card Generator
Generates dark-themed pitcher stat cards for all pitchers on a team for a given date.

Usage:
    1. Edit the Settings block at the top of main()
    2. python3 Cards.py
"""

# Runnable as a file from any directory (IDE run buttons included):
# put the repo root on sys.path before the intra-repo package imports.
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)


import argparse
import math
import sys
import os
import json
import urllib.request
import urllib.parse
import time as time_module
from datetime import datetime
from collections import defaultdict
from math import atan2, sin, cos

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as mpe
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

# Register the bundled print-identity fonts (Bitter, IBM Plex Sans / Condensed)
# so cards render in the correct typefaces on any machine, independent of a
# system font install or a stale matplotlib cache. HitterCards.py imports from
# this module, so it inherits the registration too.
import os as _os
import matplotlib.font_manager as _fm
# assets/ lives at the REPO ROOT, one level above cards/ — this join lost a
# level in the 2026-08 reorg and pointed at cards/assets/fonts, which does
# not exist. The isdir() guard then skipped registration silently, so the
# bundle was never loaded; it only looked fine on machines that happen to
# have Bitter/IBM Plex installed system-wide, which is the exact situation
# this block exists to not depend on.
_FONT_DIR = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    'assets', 'fonts')
if not _os.path.isdir(_FONT_DIR):
    print(f"  WARNING: bundled font dir missing ({_FONT_DIR}) — cards will "
          f"render in whatever fonts the system provides, not the print "
          f"identity.")
else:
    for _fn in sorted(_os.listdir(_FONT_DIR)):
        if _fn.lower().endswith(('.ttf', '.otf')):
            try:
                _fm.fontManager.addfont(_os.path.join(_FONT_DIR, _fn))
            except Exception:
                pass
from PIL import Image
from io import BytesIO
import numpy as np
import gspread
from scrapers.sheets_append import _workbook_id_for_team

# ═══════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════
# Sheet routing comes from sheets_append._workbook_id_for_team (per team).

# League splits single-homed in scrapers.sheets_append (already imported above).
from scrapers.sheets_append import AL_TEAMS, NL_TEAMS  # noqa: E402

# MiLB teams — data lives as extra tabs in the NL spreadsheet
MILB_TEAMS = {
    'ROC': {
        'sheet_key': 'NL',
        'sport_id': 11,         # AAA = sportId 11
        'search_name': 'Rochester',
    },
    # The AAA tab is the OTHER side of the same Rochester games: the opposing
    # clubs' pitchers. Same schedule, same sport id; the boxscore filter keeps
    # every pitcher who is NOT on the opponent_of club (2026-08-21, per Wally).
    'AAA': {
        'sheet_key': 'NL',
        'sport_id': 11,
        'search_name': 'Rochester',
        'opponent_of': 'ROC',
    },
}


def _box_side_matches(pbox_team, team_abbrev):
    """Does a boxscore pitcher's club belong on this card's team tab?

    MLB tabs and ROC match on the abbreviation. The AAA tab has no club of its
    own, so it keeps every pitcher whose club is not the one it opposes.
    """
    opp = (MILB_TEAMS.get(team_abbrev) or {}).get('opponent_of')
    if opp is not None:
        return pbox_team != opp
    return pbox_team == team_abbrev
MILB_TEAM_NAME_TO_ABBREV = {
    'Rochester Red Wings': 'ROC',
}

TEAM_ABBREV_TO_ID = {
    'ARI':109,'ATL':144,'BAL':110,'BOS':111,'CHC':112,'CWS':145,'CIN':113,'CLE':114,
    'COL':115,'DET':116,'HOU':117,'KCR':118,'LAA':108,'LAD':119,'MIA':146,'MIL':158,
    'MIN':142,'NYM':121,'NYY':147,'ATH':133,'PHI':143,'PIT':134,'SDP':135,'SFG':137,
    'SEA':136,'STL':138,'TBR':139,'TEX':140,'TOR':141,'WSH':120,
    'ROC':120,  # Rochester Red Wings — parent org id (WSH), used for the
                # parentOrgId match in the player search. pipeline.utils maps
                # ROC to the CLUB id 534 instead; the two are intentionally
                # different, do not unify.
}

TEAM_NAME_TO_ABBREV = {
    'Arizona Diamondbacks':'ARI','Athletics':'ATH','Atlanta Braves':'ATL',
    'Baltimore Orioles':'BAL','Boston Red Sox':'BOS','Chicago Cubs':'CHC',
    'Chicago White Sox':'CWS','Cincinnati Reds':'CIN','Cleveland Guardians':'CLE',
    'Colorado Rockies':'COL','Detroit Tigers':'DET','Houston Astros':'HOU',
    'Kansas City Royals':'KCR','Los Angeles Angels':'LAA','Los Angeles Dodgers':'LAD',
    'Miami Marlins':'MIA','Milwaukee Brewers':'MIL','Minnesota Twins':'MIN',
    'New York Mets':'NYM','New York Yankees':'NYY','Philadelphia Phillies':'PHI',
    'Pittsburgh Pirates':'PIT','San Diego Padres':'SDP','San Francisco Giants':'SFG',
    'Seattle Mariners':'SEA','St. Louis Cardinals':'STL','Tampa Bay Rays':'TBR',
    'Texas Rangers':'TEX','Toronto Blue Jays':'TOR','Washington Nationals':'WSH',
}

# Pitch colors. The light hues (sinker, slider-gray, splitter-teal) are toned
# DOWN from pure Statcast brights so they're readable on the warm cream cards
# everywhere — the old #FFD700 sinker / #DDDDDD slider washed out. SI is a warm
# gold (not yellow/mustard); the dark hues keep their saturated brand values.
PITCH_COLORS = {
    'FF':'#0072B2','SI':'#E0A81E','FC':'#8B5A2B','SL':'#D55E00',
    'ST':'#56B4E9','CU':'#332288','SV':'#882255','CH':'#009E73','FS':'#CC79A7','KN':'#9A9A9A',
    'EP':'#888888'
}
PITCH_NAMES = {
    'FF':'Fastball','SI':'Sinker','FC':'Cutter','SL':'Slider',
    'ST':'Sweeper','CU':'Curveball','SV':'Slurve','CH':'Changeup','FS':'Splitter','KN':'Knuckleball',
    'EP':'Eephus'
}
PITCH_ORDER = ['FF','SI','FC','SL','ST','CU','SV','CH','FS','KN']
# Swing, whiff and CSW sets come from pipeline.utils, so card Whiff%/Chase%/Swing%
# use the leaderboard's sets: a missed bunt is a swing and a whiff (2026-11-06),
# a foul bunt and a bunt in play are not swings. STRIKE_DESC counts every bunt attempt.
from pipeline.utils import SWING_DESCRIPTIONS, WHIFF_DESCRIPTIONS, CSW_DESCRIPTIONS  # noqa: E402
SWING_DESC = sorted(SWING_DESCRIPTIONS)


def is_swing(p):
    """Swing test for every card rate denominator — the pipeline's own.

    'Foul Bunt' / 'Missed Bunt' are excluded by Description, but a bunt put
    IN PLAY reads Description='In Play' with a bunt BBType — so the
    Description test alone is not enough. pipeline.compute applies exactly
    this BBType guard (2026-08-15); without it here, 426 of 548 qualified
    pitchers showed a card Whiff% up to 1.03 points off the leaderboard the
    card is colored against.
    """
    from pipeline.utils import is_swing as _is_swing
    return _is_swing(p)

def _opponent_label(pitches):
    """Opposing team for a single-game card, off the pitches themselves.

    BTeam is the batting side on every pitch, so the modal value is the
    opponent. No extra API call, unlike the score/decision, which would need
    the linescore and is left off.
    """
    counts = defaultdict(int)
    for p in pitches:
        bt = str(p.get('BTeam', '') or '').strip()
        if bt:
            counts[bt] += 1
    return max(counts, key=counts.get) if counts else None


def _season_pitch_lb_for(pitcher_name, eff_team, pitch_lb_by_pitcher):
    """The pitcher's OWN season per-pitch-type row, for daily cards.

    MERGED ACROSS LEVELS per pitch type (2026-09-05, per Wally): a pitcher
    with MLB and ROC rows gets one count-weighted average of every pitch of
    that type at both levels. Before this the largest single row set won
    outright, which scored Cruz's ROC fastball against his MLB 99.8 (his ROC
    mean is 97.8) and left any type thrown at only the other level with no
    baseline at all (Kent SI, Varland CU, Schultz ST rendered unshaded).

    The MLB side is the combined nTM row when one exists, because that row
    already sums the club stints; otherwise every single-club MLB row. The
    minor side is every non-MLB row. Means are count-weighted, run-value
    totals sum, maxVelo takes the max, usagePct is re-derived as the type's
    share of the merged pitch total, and a percentile (pool-relative, so not
    mergeable) rides along from the largest contributing row.

    Cannot reuse config['pitch_lb']: on a daily card scratch_ctx overwrites it
    with values computed from THIS START's pitches, which would make every
    delta identically zero.

    Caveat: if the pipeline has already run today, the season row INCLUDES
    this start, which shrinks the delta slightly. Worst case is a fastball
    thrown 34 times against a 386-pitch season, so ~9% self-reference.
    """
    # AAA_TEAMS, not TEAM_ABBREV_TO_ID: the card's club map carries ROC as a
    # WSH alias for the player search, so it cannot tell the levels apart.
    from pipeline.utils import is_combined_team as _is_combined, AAA_TEAMS as _aaa
    sets = {tm: d for (nm, tm), d in pitch_lb_by_pitcher.items() if nm == pitcher_name}
    if not sets:
        return {}

    def _total(d):
        return sum((v or {}).get('count') or 0 for v in d.values())

    multi = [d for tm, d in sets.items() if _is_combined(tm)]
    mlb = [d for tm, d in sets.items() if tm not in _aaa and not _is_combined(tm)]
    minor = [d for tm, d in sets.items() if tm in _aaa]
    use = ([max(multi, key=_total)] if multi else mlb) + minor
    if not use:
        use = list(sets.values())
    if len(use) == 1:
        return use[0]

    _MEAN = ('velocity', 'nVAA', 'nHAA', 'xRv100', 'rv100', 'xwOBAcon',
             'stuffScore', 'xrvoe100', 'indVertBrk', 'horzBrk', 'spinRate',
             'relPosZ', 'relPosX', 'extension')
    _SUM = ('xRunValue', 'runValue')
    _PCTL = ('velocity_pctl', 'nVAA_pctl', 'stuffScore_pctl')
    totals = [_total(d) for d in use]
    out = {}
    for pt in set().union(*(d.keys() for d in use)):
        rows = [(d[pt], tot) for d, tot in zip(use, totals) if d.get(pt)]
        if len(rows) == 1:
            out[pt] = dict(rows[0][0])
            continue
        m = {'count': sum((r.get('count') or 0) for r, _ in rows)}
        for k in _MEAN:
            num = den = 0.0
            for r, _ in rows:
                v, c = r.get(k), r.get('count') or 0
                if v is not None and c > 0:
                    num += float(v) * c
                    den += c
            m[k] = num / den if den > 0 else None
        for k in _SUM:
            vals = [float(r[k]) for r, _ in rows if r.get(k) is not None]
            m[k] = sum(vals) if vals else None
        mv = [float(r['maxVelo']) for r, _ in rows if r.get('maxVelo') is not None]
        m['maxVelo'] = max(mv) if mv else None
        # usagePct * set total = this type's count in the row's own scale, so
        # the ratio of sums is the merged share in that same scale.
        num = den = 0.0
        for r, tot in rows:
            if r.get('usagePct') is not None and tot > 0:
                num += float(r['usagePct']) * tot
                den += tot
        m['usagePct'] = num / den if den > 0 else None
        big = max(rows, key=lambda rt: rt[0].get('count') or 0)[0]
        for k in _PCTL:
            m[k] = big.get(k)
        out[pt] = m
    return out

def _normalize_name(name):
    """Case-fold for name matching (handles 'de Oca' vs 'De Oca')."""
    return name.strip().lower()
# Missed Bunt joined 2026-11-06 (per Wally): a missed bunt is a strike, as in the
# pipeline's Strike% (every non-ball pitch) and Savant's type 'S'.
STRIKE_DESC = ['Called Strike','Swinging Strike','Foul','Foul Bunt','Missed Bunt','In Play']

# Batted ball type colors (for distribution chart)
BB_COLORS = {
    'ground_ball': '#2E8FA8',   # steel teal
    'line_drive':  '#FF6B6B',   # soft coral
    'fly_ball':    '#7B68EE',   # medium slate blue
    'popup':       '#FF9F43',   # warm amber
}
BB_LABELS = {
    'ground_ball': 'Ground Ball',
    'line_drive':  'Line Drive',
    'fly_ball':    'Fly Ball',
    'popup':       'Popup',
}
BB_TYPES = ['ground_ball', 'line_drive', 'fly_ball', 'popup']

# Layout constants (v30)
TABLE_LEFT_FIG=0.01; TABLE_RIGHT_FIG=0.99; PLOT_LEFT=0.585; PLOT_RIGHT=0.99
USAGE_SHIFT=0.18; DIVIDER_COL=14; PLATE_HALF=17/12/2
FIG_W=16; FIG_H=17.5; DPI=100; SAVE_DPI=150

# WARM PAPER THEME — matches the hitter cards (HitterCards.py). The pitcher
# card was historically a dark "command console"; this brings it into the same
# light, editorial identity. Constant NAMES are kept (BG/ACCENT/DARK_CELL/
# DARKER) so existing render_card references pick up the new values; the extra
# TEXT_*/border constants below replace the old hardcoded '#888'/'white'/
# '#333840' literals.
BG          = '#f0e8d8'   # warm cream paper background
DARK_CELL   = '#e2d8c4'   # slightly darker cream for cells / alt rows
DARKER      = '#d8ccb4'   # deepest tan for headers and Total row
ACCENT      = '#9f3026'   # deep terracotta red (borders, accents, dates)

TEXT_PRIMARY   = '#1a1612'  # warm near-black (name, headline values, table)
TEXT_SECONDARY = '#3a3530'  # deep warm gray (section titles, headers)
TEXT_MUTED     = '#6a5f55'  # mid warm gray (subtitle, annotations, axes)
TEXT_FAINT     = '#8a7f75'  # light warm gray (fine print, legend)
SUBTLE_BORDER  = '#c5b89f'  # light tan border (cell edges, grid)
ALT_ROW_BG     = '#e8dfcb'  # alternating table row / plot panel
PLOT_PANEL     = '#e8dfcb'  # light panel for movement / location plots
GRID_COLOR     = '#c5b89f'  # subtle grid on cream
PHOTO_BORDER   = '#6a5f55'  # photo edge

# Unified with the pipeline's cache 2026-08-15 (was a separate root-level
# mlb_id_cache.json with the same "Last, First|TEAM" -> id schema; the data/
# copy is CI-updated and carries a merge=theirs driver, so local writes
# never conflict on pull).
MLB_ID_CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'mlb_id_cache.json')
OUTPUT_DIR = os.path.join(os.path.expanduser('~'), 'Downloads', '')
METADATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'metadata_rs.json')


def _apply_runexp_currency(rows):
    """Rescale MiLB-sourced RunExp into MLB run currency, in place.

    Statcast builds delta_run_exp on each league's own run-expectancy matrix,
    so the identical event carries ~1.25x the magnitude at AAA/ROC. process_data
    corrects this for the site, but the correction is never written back to the
    sheets, so every card built straight from a worksheet inherited the raw
    MiLB values — inflating PitchRV/xPitchRV (and, through xRV/100, Pitcher+)
    on ROC/AAA and cross-level cards.

    LEVEL comes from bat tracking, not from a team label: BatSpeed/SwingLength
    are MLB-only, so a game with any tracked swing is MLB and everything else
    is MiLB. That matters because a cross-level card (--all-levels, or a
    scratch tab holding a full MLB+AAA season) mixes both currencies inside
    one pitcher, and its team columns cannot be trusted to say which is which.
    The ROC-vs-AAA factor set is picked off BTeam, which only chooses between
    two factors within ~2% of each other.

    Factors come from metadata (published by the pipeline run) rather than
    being re-derived here: deriving them needs an MLB reference set that a
    single card's pitches don't contain.
    """
    from pipeline.utils import runexp_factor, runexp_scale_from_json
    try:
        with open(METADATA_PATH) as f:
            scale = runexp_scale_from_json(json.load(f).get('runexpScale'))
    except (OSError, ValueError):
        scale = None
    if not scale:
        print("  [WARN] metadata has no runexpScale — MiLB RunExp stays in "
              "MiLB currency (RV/xRV/Pitcher+ will read high on ROC/AAA "
              "pitches). Re-run process_data.py to publish it.")
        return

    # Keyed per PITCHER-date, not per tab-date: a scratch tab pools arms who
    # pitched at different levels on the same day (24 such dates in the NEW
    # tab), so a tab-wide date key would inherit one MLB arm's bat tracking
    # and silently skip the correction for everyone else that day.
    SWINGS = ('Swinging Strike', 'Foul', 'In Play')
    mlb_outings, swings_seen, mlb_dates = set(), set(), set()
    for r in rows:
        key = (r.get('Pitcher'), r.get('Game Date'))
        if any(str(r.get('Description', '')).startswith(s) for s in SWINGS):
            swings_seen.add(key)
        if str(r.get('BatSpeed', '')).strip():
            mlb_outings.add(key)
            mlb_dates.add((r.get('_card_team'), r.get('Game Date')))

    n_fixed = 0
    for r in rows:
        key = (r.get('Pitcher'), r.get('Game Date'))
        if key in mlb_outings:
            continue
        # No swing in the outing means no bat tracking could appear either
        # way (a one-batter called-strike inning), so fall back to whether
        # anything else on that tab-date was tracked.
        if key not in swings_seen and (r.get('_card_team'), r.get('Game Date')) in mlb_dates:
            continue
        src = r.get('BTeam') if r.get('BTeam') in scale else None
        sc = scale.get(src) or scale.get('AAA') or scale.get('ROC')
        if not sc:
            continue
        v = sf(r.get('RunExp'))
        if v is None:
            continue
        f = runexp_factor(sc, r.get('Description'), r.get('Count'))
        if f:
            r['RunExp'] = v / f
            n_fixed += 1
    if n_fixed:
        print(f"  RunExp -> MLB currency: {n_fixed} MiLB pitches rescaled "
              f"({len(mlb_outings)} MLB outings left as-is)")

# Guts constants for xRV computation. Read live from metadata_rs.json so the
# values match whatever process_data.py used on its last run; otherwise a
# Cards-vs-leaderboard mismatch creeps back in as FanGraphs updates Guts.
def _load_guts():
    try:
        with open(METADATA_PATH) as _f:
            g = json.load(_f).get('gutsConstants') or {}
        lg, sc = g.get('lgWOBA'), g.get('wOBAScale')
        if lg and sc:
            return float(lg), float(sc)
    except Exception:
        pass
    # Fallback only if metadata is missing/incomplete (first run, network issue).
    return 0.320, 1.252

GUTS_LG_WOBA, GUTS_WOBA_SCALE = _load_guts()

# Mapping: card column header → metadata league average key
PCT_COLOR_COLS = {
    'CSW%': 'cswPct',
    'Zone%':   'izPct',
    'Whiff%':  'swStrPct',
    'Chase%':  'chasePct',
}

# Raw-value columns that get percentile coloring (not percentages)
# Maps column header → (metadata key, scale, higher_is_better)
# scale = deviation in raw units that maps to full color intensity
RAW_COLOR_COLS = {
    'Ext': ('extension', 0.5, True),
}

# DAILY CARDS — minimum season pitches of a type before that type gets a
# baseline at all. Deliberately LOW, because the standard error below already
# prices a thin baseline: se = sd * sqrt(1/n_today + 1/n_season), so a 14-pitch
# season sample widens the error bar and shrinks the z on its own. A hard floor
# on top of that double-penalises, and at 50 it silently blanked every
# secondary pitch of every reliever (Cosgrove's fastball at 29, Cruz's at 42).
# This floor now only guards against a baseline built on a handful of pitches.
SEASON_DELTA_MIN = 10
# Pitch types where extra RIDE works against the pitch, so more IVB than his
# own norm reads as worse. Sinkers included (2026-08-13, Wally): a sinker's job
# is to stay down, so extra ride cuts against it exactly as it does on a
# changeup, even though the sinker is not a separation pitch.
LOW_IVB_PITCH_TYPES = {'CH', 'FS', 'SI'}
# Narrower set: pitches that also want LESS spin than his norm. Changeups and
# splitters work by separating from the fastball and extra spin fights that;
# a sinker's raw spin rate is not the same lever (efficiency is), so it is
# deliberately NOT in here.
LOW_SPIN_PITCH_TYPES = {'CH', 'FS'}
# Approach-angle direction. On a four-seamer or cutter a FLATTER angle (closer
# to zero) plays; on everything else steeper does. Same set as process_data's
# VAA_NO_INVERT_TYPES so the card and the site agree on which pitches are the
# flat-is-better ones — note that excludes sinkers, which want steep.
FLAT_APPROACH_TYPES = {'FF', 'FC'}
# Shading scale for the self-baseline block (Usage, Avg Velo). The z the
# tint ramps on is the delta in SDs of the OBSERVED start-vs-season delta:
# sqrt(day-to-day component + this start's own sampling noise). The original
# scale was sampling SE alone — (within-start SD)/sqrt(n) — which answers
# "is this delta measurable?", not "is this start unusual for him?": past
# n≈20 the SE is so small that perfectly ordinary starts saturate (+0.3 mph
# on 44 four-seamers rendered full red, Gausman 2026-08-13, per Wally).
# Day-to-day components measured on 2021-2025, 187k pitcher-game-pitchtype
# starts (scripts/research/cards/daily_delta_scale.py), stable within ±0.05 mph / ±0.005 c
# across all five seasons as independent replicates:
#   velo: SD_day in mph, the sampling-free spread of a start's true mean
#         around his season mean;
#   usage: game-plan variance modeled as c*u(1-u) — strategic mix choice is
#         overdispersed ~2-5x vs the binomial term u(1-u)/tc, and c genuinely
#         differs by type, so per-type constants.
DAILY_VELO_SD_DAY = {'FF': 0.67, 'SI': 0.65, 'FC': 0.81, 'SL': 0.92,
                     'ST': 0.80, 'CU': 0.80, 'CH': 0.77, 'FS': 0.80}
DAILY_VELO_SD_DAY_DEFAULT = 0.80   # unlisted types: median of the measured 8
DAILY_USAGE_C = {'FF': 0.0215, 'SI': 0.0301, 'FC': 0.0279, 'SL': 0.0241,
                 'ST': 0.0266, 'CU': 0.0155, 'CH': 0.0160, 'FS': 0.0213}
DAILY_USAGE_C_DEFAULT = 0.0227     # pooled across types
# Full colour at 2 SD of that observed-delta scale = his own ~5% tails
# (measured share of real starts with |z|>=2: 4.7-4.9% by type). NOT a
# cutoff — smaller gaps still tint faintly, which is what makes
# "faint = inside normal game-to-game noise" readable.
DELTA_MIN_SE = 2.0
# Deltas render inside the parent cell — "92.7 (-0.9)" — so there are no
# separate delta columns and the table gains no width.

# Stat-line coloring for multi-game cards
# Maps header → (pitcherLeagueAverages key, type, higher_is_better)
# type: 'pct' = stored as decimal (0.23), displayed as '23.0%'; 'raw' = displayed as raw number
STAT_LINE_COLOR = {
    'ERA':    ('era',      'raw', False, 1.5),
    'FIP':    ('fip',      'raw', False, 1.5),
    'SIERA':  ('siera',    'raw', False, 1.5),
    'xFIP':   ('xFIP',     'raw', False, 1.5),   # FG minors stand-in for SIERA on scratch MiLB cards; anchor from _league_xfip_anchor
    # hdERA/hpERA tint scales match ERA's visual intensity per SD: their
    # spreads are compressed (SD ~0.95 and ~0.75 runs vs ERA ~1.4), so the
    # full-color distance shrinks proportionally. Convention, not a fit.
    'hdERA':  ('hdera',    'raw', False, 1.0),
    'hpERA':  ('hpera',    'raw', False, 0.8),
    'K%':     ('kPct',     'pct', True),
    'BB%':    ('bbPct',    'pct', False),
    'Zone%':  ('izPct',    'pct', True),
    'Whiff%': ('swStrPct', 'pct', True),
    'GB%':    ('gbPct',    'pct', True),
}


# ═══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════
def sf(v):
    if v is None or v == '': return None
    try: return float(v)
    except Exception: return None

def _compute_pitch_xrv(pitches_list):
    """Per-pitch xRV in pitcher perspective (positive = good for pitcher).

    BIP w/ xwOBA: -(xwOBA-lgWOBA)/scale  — flip from hitter to pitcher view.
    Else: RunExp                         — already pitcher perspective in the sheet.

    Matches pipeline_compute.compute_xrv (web leaderboard).
    """
    vals = []
    for p in pitches_list:
        is_bip = p.get('Description') == 'In Play'
        xw = sf(p.get('xwOBA')) if is_bip else None
        if is_bip and xw is not None:
            vals.append(-(xw - GUTS_LG_WOBA) / GUTS_WOBA_SCALE)
        else:
            rv = sf(p.get('RunExp'))
            if rv is not None:
                vals.append(rv)
    return vals

# wOBA weights (FanGraphs Guts 2026, matching pipeline_fetch fallback) for the
# actual-outcome run value. Outs / SF / etc. map to 0.
_EVENT_WOBA = {'Single': 0.884, 'Double': 1.256, 'Triple': 1.591, 'Home Run': 2.048}

# Pitch-type qualification minimum (matches MIN_PITCH_TYPE_OUTCOME in
# process_data.py): per-pitch RV needs >= 25 pitches of that type. Below it the
# per-100 rate is noise (e.g. a 1-pitch changeup), so the RV cells show '—'.
PITCH_QUAL_MIN = 25

# ── Season-card coloring gates (2026-07-30, Wally's package) ──────────────
# Values ALWAYS render; these gate only the percentile tint, season and
# date-range cards only (daily cards keep their historical behavior).
#
# Flat 50 for the outcome row (Zone%, Whiff%, Chase%, RV pair): measured as
# the optimal single compromise over real arsenal row sizes — the
# misclassification curve vs per-metric measured gates bottoms at 50-55
# (flat 45-60). 50 IS Whiff%'s measured constant; Zone% k=29, Chase% k=96;
# the RV pair colors as a ledger convention (its own k would be 359/1234).
CARD_COLOR_MIN_PITCHES = 50
# Widest a split-table grade chip may get, as a ratio of the NOMINAL box the
# code asks for. Not the ratio you measure on the PNG: rrect() draws through
# FancyBboxPatch with mutation_aspect=0.8 and a fixed corner radius, which
# inflates the drawn height 1.25x on a tall row and 1.33x on a short one, so a
# nominal 4.0 renders about 3.1. Measured 2026-09-01 on Gallen (102x45px) and
# Lugo (102x20px). Binds only on 15+ line tables, i.e. 7+ pitch types.
CHIP_MAX_ASPECT = 4.0
# Social card table geometry (fig fractions). One row rhythm for every card;
# the daily card's plot bottom is DERIVED from these so seven pitch types plus
# the header and TOTAL rows fit at full size (2026-09-10, per Wally: fixed
# plot and row sizes, an arsenal never resizes the card). The x-label stack
# is the fixed distance from the plot bottom to the table's header baseline
# (ticks, axis label, rule), measured from the 2026-08-28 layout
# (0.4355 - 0.366).
SOCIAL_ROW_H = 0.034
SOCIAL_DAILY_MAX_TYPES = 7
SOCIAL_XLABEL_STACK = 0.0695
# Minimum clear gap between a centroid label and any chip or other label,
# in points. A display convention, not a measured constant.
SOCIAL_LABEL_GAP_PT = 4.0
# Usage-sized centroid discs on the social movement plot (2026-09-16, per
# Wally: the rule on every social card, daily and season, not an option).
# Marker area (pt^2) = S30 x (share / 0.30) ^ EXP, where share is the type's
# share of the plotted pitches: ONE scale on every card, so a 30% pitch
# draws the same disc on every arm (a per-card max anchor made every card
# its own ruler, the window-percentile trap). EXP 0.5 compresses the top
# smoothly: a linear map (EXP 1) with a cap drew a reliever's 69-83% pitch
# at 2.3-2.4x a starter's primary and "way too big" (Tolman/Lord 09-15,
# per Wally), and a cap is a cliff that collapses 53% and 41% to the same
# disc (Lovelady). Under the square root 83% draws 1.7x, 53% 1.3x, 12%
# 0.6x and 2% 0.26x of the 30% disc, ordering strict everywhere, so no
# cap is needed; S_MIN floors a one-pitch type. No count inside: the
# table discs carry it. Area, not diameter, carries the share.
# S30 and EXP are display conventions, not optima: the disc-touch rate
# across 18,876 2026 MLB outings rises monotonically with disc size
# (scripts/research/cards/bubble_overlap.py, linear K sweep), so no
# interior optimum exists; S30 500 matched the retired fixed 320 pt^2
# disc's touch rate on the linear map (4.9% vs 4.7%). Exponents 0.4-0.5
# keep the dominant disc under ~1.5-1.7x the primary with strict ordering;
# 0.5 is the standard compression.
SOCIAL_BUBBLE_S30 = 500.0         # pt^2 at a 30% share
SOCIAL_BUBBLE_EXP = 0.5
SOCIAL_BUBBLE_S_MIN = 90.0
SOCIAL_BUBBLE_SIDE_GAP_PT = 6.0   # label offset past a usage disc's edge (R/L slots)
# Stuff+ is shape-family: measured per-type k = 13 (seeds 12.9-13.8), so 15
# colors only cells that are >=half signal without hiding real information.
STUFF_COLOR_MIN_PITCHES = 15
# Loc+ rides the site's measured per-group gates (re-measured 2026-11-18 on the
# location value at 2.0 in / 0.12, median of 2024-2026) — keeps
# card/Arsenal-leaderboard parity.
# Mirrors js/aggregator.js QUAL.MIN_PITCH_LOCPLUS + LOCPLUS_GROUP and
# pipeline/locplus.py STABILIZE_N_PT; the three move together.
LOCPLUS_COLOR_MIN = {'FF': 198, 'SI': 182, 'FC': 205, 'SL': 133, 'CU': 160, 'CH': 97}   # shape classes and the far-miss rule, 2026-11-19
LOCPLUS_COLOR_GROUP = {
    'FF': 'FF', 'FA': 'FF', 'SI': 'SI', 'FC': 'FC', 'CF': 'FC',
    'SL': 'SL', 'ST': 'SL', 'SW': 'SL', 'SV': 'SL',
    'CU': 'CU', 'KC': 'CU', 'CS': 'CU',
    'CH': 'CH', 'FS': 'CH', 'KN': 'CH', 'SC': 'CH'}
LOCPLUS_COLOR_DEFAULT = float('inf')   # unmapped types stay uncolored —
                                       # matches pipeline_locplus
                                       # STABILIZE_N_UNVALIDATED ("don't
                                       # color what we can't validate");
                                       # the old 135 fallback was the
                                       # retired overall crossing

# BIP-denominated coloring gates: GB% 25 BIP is the measured reliability-0.5
# crossing (== site MIN_BIP_PCTL); xwOBAcon 25 BIP is an accepted convention
# (its measured k is ~175 BIP — the tint describes the sample, not stable skill).
GB_COLOR_MIN_BIP = 25
XWC_COLOR_MIN_BIP = 25


def _locplus_color_min(pt):
    g = LOCPLUS_COLOR_GROUP.get(pt)
    return LOCPLUS_COLOR_MIN.get(g, LOCPLUS_COLOR_DEFAULT)

def _compute_pitch_rv(pitches_list):
    """Per-pitch ACTUAL run value, pitcher perspective. The actual-outcome twin of
    _compute_pitch_xrv: for each BIP use the outcome's wOBA weight (hit value, else
    0 for outs) in place of xwOBA. Non-BIP fall back to RunExp (empty for ROC, so
    ROC is contact-only — apples-to-apples with the BIP-only xPitchRV)."""
    vals = []
    for p in pitches_list:
        is_bip = p.get('Description') == 'In Play'
        if is_bip:
            w = _EVENT_WOBA.get(p.get('Event'), 0.0)
            vals.append(-(w - GUTS_LG_WOBA) / GUTS_WOBA_SCALE)
        else:
            rv = sf(p.get('RunExp'))
            if rv is not None:
                vals.append(rv)
    return vals

# ── Pitching+ — the OUTING grade (2026-08-28, per Wally) ─────────────────
# Replaces the retired 0.72/0.28 Stuff+/Loc+ season blend as the meaning of
# "Pitching+": one 100±10 number for how well the pitcher pitched THIS
# outing. Composite of the outing's Stuff+ atoms, Loc+ atoms, CSW% and
# xRV/100, each z-scored against this season's league pool of single MLB
# outings and shrunk by its measured outing-grain stabilization constant.
#
# Weights are FROZEN from the 2021-2025 odd/even-PA split-half search
# (scripts/research/stuff/pitcherplus_outing_grade.py + _pick.py: fit
# components on one half of an outing to the xRV/100 of the other half,
# OOF by season; the chosen set sits in a flat top region and beat a
# stuff-only grade in 5/5 seasons, and in the never-fitted 2026 sheets
# replicate, r .109 vs .087). k are the measured outing-grain stabilization
# constants for loc/csw/xrv.
# RE-TESTED 2026-09-02 WITH TRUE PER-HALF STUFF ATOMS (the original search
# reused the full-game stuff value on both halves; pitcherplus_outing_refit.py,
# data/_pplus_outing_refit_2026_09.md): the frozen weights still win (pooled
# r .0788 vs .0779 for the out-of-fold refit at k 42; the leaked stuff weight
# was high by 1.3 SE, .205 vs .165), the PAIRED 1-SE rule now selects this
# 4-term set, and the composite objective is FLAT in stuff k from ~20 to
# ~150 (peak 30-50). Stuff's outing-grain reliability crossing is only 5,
# but shrinkage here acts as an n-weighting device (the slope of unshrunk
# stuff on the other half grows .15 -> .39 from 20-pitch to 80-pitch
# outings), so 42 is a CONVENTION inside the flat region, not a reliability
# constant. xRV rides the sheet supplement; before the morning backfill the
# slot takes the league-table fill the social table uses (see the tile's
# call site in main), mean gap 0.10 pts to the next-day rerun, p95 0.30,
# against 0.53 / 1.54 with the slot at league average (2026-09-21).
PP_OUTING_W = {'stuff': 0.205, 'loc': 0.169, 'csw': 0.252, 'xrv100': 0.374}
# Loc k re-swept 2026-11-18 for the Loc+ release (location value; scripts/research/stuff/
# pitcherplus_outing_location.py `lock`, 2021-2025, frozen weights): the composite's r
# to the other half peaks at k 150-185 (.0781; 236 reads .0779, 100 .0773, 450 .0770),
# an interior optimum bracketed on 30-5,000, with every season's peak at 150-236. The
# reliability crossing moved 185 -> 236, but the composite's curve decides, so 185 stays.
PP_OUTING_K = {'stuff': 42.0, 'loc': 185.0, 'csw': 398.0, 'xrv100': 1581.0}
# Two floors, deliberately different (2026-08-28, per Wally):
#   POOL_MIN 20 — the standardization pool keeps the research analysis floor,
#     so every existing grade is unchanged and the ruler stays the measured one.
#   MIN_N 10 — the render floor (5 until 2026-09-02, raised per Wally). The
#     n/(n+k) shrinkage prices a short outing continuously, so a hard 20 on
#     top double-guarded — the same argument as SEASON_DELTA_MIN above. But
#     the true-half refit (data/_pplus_outing_refit_2026_09.md) measured the
#     5-9 pitch bin at r .052 to the next outing with 59% of grades printed
#     within 3 points of 100: a measurement-shaped number carrying almost
#     none. From 10 pitches the bin predicts like a 20-29 pitch outing
#     (r .076 vs .077). Below 10, the dash.
PP_OUTING_POOL_MIN = 20
PP_OUTING_MIN_N = 10
_PP_CSW_DESCRIPTIONS = tuple(sorted(CSW_DESCRIPTIONS))   # a missed bunt is a whiff (2026-11-06)


def _ordinal(n):
    n = int(n)
    if 10 <= n % 100 <= 20:
        return f'{n}th'
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _outing_components(ps, stuff_of=None, loc_of=None):
    """Outing components in card units (Stuff+/Loc+ atom means, CSW%,
    xRV/100). stuff_of/loc_of resolve a pitch's atom — sheet cell first,
    computed fallback — so a fresh game before the pipeline ran still
    grades; default is the sheet cell alone (the pool path)."""
    n = len(ps)
    if not n:
        return None
    if stuff_of is None:
        stuff_of = lambda q: sf(q.get('Stuff+'))
    if loc_of is None:
        loc_of = lambda q: sf(q.get('Loc+'))
    s_at = [v for v in (stuff_of(p) for p in ps) if v is not None]
    l_at = [v for v in (loc_of(p) for p in ps) if v is not None]
    xv = _compute_pitch_xrv(ps)
    return {'n': n,
            'stuff': sum(s_at) / len(s_at) if s_at else None,
            'loc': sum(l_at) / len(l_at) if l_at else None,
            'csw': sum(1 for p in ps
                       if p.get('Description') in _PP_CSW_DESCRIPTIONS) / n,
            'xrv100': (sum(xv) / n * 100) if xv else None}


def _outing_raw(c, params):
    """Weighted shrunk-z composite. A missing component contributes 0 —
    under shrinkage logic no evidence = league average (same convention as
    pipeline/pitcherplus.py)."""
    tot = 0.0
    for f, w in PP_OUTING_W.items():
        v = c.get(f)
        if v is None:
            continue
        mu, sd = params[f]
        tot += w * ((v - mu) / sd) * (c['n'] / (c['n'] + PP_OUTING_K[f]))
    return tot


def _build_outing_pool(mlb_pitches):
    """Season pool of single MLB outings from the pitch pickle: per-component
    (mu, sd), the composite (mu, sd), and the sorted composite values for the
    percentile. None when the pool is too thin to standardize (early season);
    the grade then does not render, it never falls back to a stale scale."""
    outings = defaultdict(list)
    for p in mlb_pitches:
        outings[(p.get('Pitcher'), p.get('Game Date'))].append(p)
    comps = [c for ps in outings.values() if len(ps) >= PP_OUTING_POOL_MIN
             for c in (_outing_components(ps),) if c is not None]
    params = {}
    for f in PP_OUTING_K:
        vals = [c[f] for c in comps if c[f] is not None]
        if len(vals) < 100:
            return None
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
        if var <= 0:
            return None
        params[f] = (mu, var ** 0.5)
    raws = sorted(_outing_raw(c, params) for c in comps)
    rmu = sum(raws) / len(raws)
    rsd = (sum((x - rmu) ** 2 for x in raws) / (len(raws) - 1)) ** 0.5
    if not rsd:
        return None
    return {'params': params, 'mu': rmu, 'sd': rsd, 'pool': raws}


def _outing_pitching_plus(ps, pool, stuff_of=None, loc_of=None):
    """(value, percentile) of one outing's Pitching+, or (None, None) when
    the outing is under the floor or the pool is unavailable."""
    import bisect
    if not pool or len(ps) < PP_OUTING_MIN_N:
        return None, None
    c = _outing_components(ps, stuff_of, loc_of)
    if c is None:
        return None, None
    raw = _outing_raw(c, pool['params'])
    val = round(100.0 + 10.0 * (raw - pool['mu']) / pool['sd'])
    pct = int(round(bisect.bisect_left(pool['pool'], raw)
                    / len(pool['pool']) * 100))
    return val, min(pct, 99)


def pct_cell_color(value_str, league_avg, row_bg_hex, higher_is_better=True):
    """Return cell background color based on how a percentage compares to league average.
    value_str: cell text like '65.3%'
    league_avg: league average as decimal (e.g. 0.6587)
    row_bg_hex: base row background color (e.g. '#1e2127')
    higher_is_better: if False, above-average is red (bad) instead of green
    """
    if league_avg is None or not value_str or value_str == '—':
        return None
    try:
        val = float(value_str.replace('%', ''))
    except (ValueError, AttributeError):
        return None
    avg_pct = league_avg * 100
    diff = val - avg_pct  # positive = above average
    if not higher_is_better:
        diff = -diff
    # Scale: ±8 pp maps to full intensity
    intensity = max(-1.0, min(1.0, diff / 8.0))
    rb = int(row_bg_hex[1:3], 16)
    rg = int(row_bg_hex[3:5], 16)
    rbb = int(row_bg_hex[5:7], 16)
    if intensity >= 0:
        target = (0, 180, 0)
    else:
        target = (180, 0, 0)
        intensity = abs(intensity)
    alpha = intensity * 0.55
    r = int(rb * (1 - alpha) + target[0] * alpha)
    g = int(rg * (1 - alpha) + target[1] * alpha)
    b = int(rbb * (1 - alpha) + target[2] * alpha)
    return f'#{r:02x}{g:02x}{b:02x}'

def _parse_fi(s):
    """Parse feet-inches string like 6'3\" to float (6.25). Returns None on failure."""
    import re
    m = re.match(r"(-?)(\d+)'(\d+)\"", s)
    if not m:
        return None
    sign = -1 if m.group(1) == '-' else 1
    return sign * (int(m.group(2)) + int(m.group(3)) / 12.0)

def raw_cell_color(value_str, league_avg, scale, higher_is_better, row_bg_hex):
    """Return cell background color for a raw (non-percentage) value vs league average.
    scale: deviation in raw units that maps to full color intensity (e.g. 0.5 ft for extension).
    higher_is_better: True if above-average is green, False if below-average is green.
    """
    if league_avg is None or not value_str or value_str == '—':
        return None
    val = _parse_fi(value_str)
    if val is None:
        try:
            val = float(value_str)
        except (ValueError, AttributeError):
            return None
    diff = val - league_avg
    if not higher_is_better:
        diff = -diff
    intensity = max(-1.0, min(1.0, diff / scale))
    rb = int(row_bg_hex[1:3], 16)
    rg = int(row_bg_hex[3:5], 16)
    rbb = int(row_bg_hex[5:7], 16)
    if intensity >= 0:
        target = (0, 180, 0)
    else:
        target = (180, 0, 0)
        intensity = abs(intensity)
    alpha = intensity * 0.55
    r = int(rb * (1 - alpha) + target[0] * alpha)
    g = int(rg * (1 - alpha) + target[1] * alpha)
    b = int(rbb * (1 - alpha) + target[2] * alpha)
    return f'#{r:02x}{g:02x}{b:02x}'

def avg_tilt(tilts):
    valid = [t for t in tilts if t and t != '']
    if not valid: return '—'
    sins, coss = [], []
    for t in valid:
        parts = str(t).split(':')
        if len(parts) != 2: continue
        h, m = int(parts[0]), int(parts[1])
        if h == 12: h = 0
        a = (h*60+m)/720*2*3.14159
        sins.append(sin(a)); coss.append(cos(a))
    if not sins: return '—'
    am = (atan2(sum(sins)/len(sins), sum(coss)/len(coss))*720/(2*3.14159)) % 720
    h, m = int(am//60), int(am%60)
    if h == 0: h = 12
    return f'{h}:{m:02d}'

def load_xmove_models():
    """Expected-movement models (pipeline/xmove.py) from metadata_rs.json.
    The card no longer scores them (the ghost markers left the card
    2026-08-27); a non-empty dict is the season-layout switch."""
    try:
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        return meta.get('xmoveModels', {})
    except (OSError, ValueError) as e:
        print(f"  WARNING: Could not load expected-movement models from {METADATA_PATH}: {e}")
        return {}

XMOVE_PHYSICS_PATH = os.path.join(os.path.dirname(METADATA_PATH), 'xmove_physics_rs.json')


def load_xmove_physics():
    """Per-pitch physics expected-movement trees (pipeline/xmove.py), written by
    the pipeline. {} when the file is absent or unreadable; the caller then
    falls back to the hitter basis and says so."""
    try:
        with open(XMOVE_PHYSICS_PATH) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        print(f"  WARNING: Could not load the physics expected-movement model from {XMOVE_PHYSICS_PATH}: {e}")
        return {}


def fmt_fi(v):
    if v is None: return '—'
    neg = v < 0; av = abs(v); ft = int(av); inc = round((av-ft)*12)
    if inc == 12: ft += 1; inc = 0
    s = f"{ft}'{inc}\""; return f"-{s}" if neg else s

def compute_iz(p):
    # Exact Savant geometry via the pipeline's single home (2026-08-27 audit):
    # the old rectangle (|px| <= 0.83, independent vertical margins) over-
    # included ~0.2% of pitches and made the card tables disagree with the
    # card's own bubbles, which already went through compute_in_zone.
    from pipeline.utils import compute_in_zone as _ciz
    iz = _ciz(p)
    return None if iz is None else iz == 'Yes'

def luminance(hc):
    if len(hc) == 4:   # the '#999' fallback for a pitch type with no palette entry
        hc = '#' + ''.join(c * 2 for c in hc[1:])
    r, g, b = int(hc[1:3],16)/255, int(hc[3:5],16)/255, int(hc[5:7],16)/255
    r = r/12.92 if r<=0.03928 else ((r+0.055)/1.055)**2.4
    g = g/12.92 if g<=0.03928 else ((g+0.055)/1.055)**2.4
    b = b/12.92 if b<=0.03928 else ((b+0.055)/1.055)**2.4
    return 0.2126*r + 0.7152*g + 0.0722*b

def badge_text_color(hc):
    return 'black' if luminance(hc) > 0.25 else 'white'

def _darken(hexc, factor):
    """Multiply an #rrggbb color's channels by factor (<1 = darker)."""
    r = int(int(hexc[1:3], 16) * factor)
    g = int(int(hexc[3:5], 16) * factor)
    b = int(int(hexc[5:7], 16) * factor)
    return f'#{max(0,min(255,r)):02x}{max(0,min(255,g)):02x}{max(0,min(255,b)):02x}'

def _rgba(hexc, a):
    """#rrggbb -> (r,g,b,a) float tuple for independent fill/edge alphas."""
    return (int(hexc[1:3],16)/255.0, int(hexc[3:5],16)/255.0, int(hexc[5:7],16)/255.0, a)

# Barrel + IP formatting come from the pipeline's single home so the
# definitions can never drift between cards and leaderboard.
from pipeline.utils import is_barrel, outs_to_ip_str  # noqa: E402

def compute_siera(so, bb, tbf, gb_count, fb_count, gs, g, siera_constant):
    """Compute SIERA for a single pitcher. Returns rounded value or None."""
    if tbf <= 0 or g <= 0:
        return None
    so_pa = so / tbf
    bb_pa = bb / tbf
    net_gb_pa = (gb_count - fb_count) / tbf
    ip_sp_ratio = min(gs / g, 1.0)
    sign_4920 = -1.0 if gb_count >= fb_count else 1.0
    raw = (
        - 15.518 * so_pa
        + 9.146 * (so_pa ** 2)
        + 8.648 * bb_pa
        + 27.252 * (bb_pa ** 2)
        - 2.298 * net_gb_pa
        + sign_4920 * 4.920 * (net_gb_pa ** 2)
        - 4.036 * so_pa * bb_pa
        + 5.155 * so_pa * net_gb_pa
        + 4.546 * bb_pa * net_gb_pa
        + 0.367 * ip_sp_ratio
    )
    return round(raw + siera_constant, 2)

def _fullname_to_lastfirst(full_name):
    parts = full_name.strip().split()
    if len(parts) <= 1:
        return full_name
    suffixes = {'jr.', 'jr', 'sr.', 'sr', 'ii', 'iii', 'iv', 'v'}
    suffix = ''
    if len(parts) > 2 and parts[-1].lower().rstrip('.') in {s.rstrip('.') for s in suffixes}:
        suffix = ' ' + parts.pop()
    # Handle surname particles (de, del, la, van, von, etc.)
    surname_particles = {'de', 'del', 'la', 'las', 'los', 'van', 'von', 'der', 'den', 'di', 'da', 'do', 'dos', 'das'}
    last_name_start = len(parts) - 1
    for i in range(len(parts) - 2, 0, -1):
        if parts[i].lower() in surname_particles:
            last_name_start = i
        else:
            break
    last_name = ' '.join(parts[last_name_start:]) + suffix
    first_name = ' '.join(parts[:last_name_start])
    if not first_name or not last_name:
        return full_name
    return f"{last_name}, {first_name}"


# ═══════════════════════════════════════════════════════════════
# MLB API FUNCTIONS
# ═══════════════════════════════════════════════════════════════
def load_mlb_id_cache():
    if os.path.exists(MLB_ID_CACHE_PATH):
        with open(MLB_ID_CACHE_PATH) as f:
            return json.load(f)
    return {}

def save_mlb_id_cache(cache):
    # Same rule and format as pipeline.fetch.save_mlb_id_cache: a failed lookup
    # (None) is never saved, or no later run would try it again.
    with open(MLB_ID_CACHE_PATH, 'w') as f:
        json.dump({k: v for k, v in cache.items() if v is not None}, f, indent=2)

def lookup_mlb_id(player_name, team_abbrev, cache):
    cache_key = f"{player_name}|{team_abbrev}"
    if cache_key in cache:
        return cache[cache_key]
    parts = player_name.split(', ')
    search_name = f"{parts[1]} {parts[0]}" if len(parts) == 2 else player_name
    try:
        url = f"https://statsapi.mlb.com/api/v1/people/search?names={urllib.parse.quote(search_name)}&sportIds=1,11,12,13,14&hydrate=currentTeam&limit=25"
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        # One rule for both writers of the shared cache; no id beats a wrong id.
        from pipeline.fetch import pick_person_id
        mlb_id = pick_person_id(data.get('people', []), player_name,
                                TEAM_ABBREV_TO_ID.get(team_abbrev))
        if mlb_id:
            cache[cache_key] = mlb_id
            return mlb_id
        print(f"  Warning: MLB ID lookup found no single match for {player_name} ({team_abbrev})")
    except Exception as e:
        print(f"  Warning: MLB ID lookup failed for {player_name}: {e}")
    cache[cache_key] = None
    return None

def fetch_player_metadata(mlb_id):
    """Fetch age and hand from MLB API."""
    if not mlb_id: return {'age': '??', 'hand': 'R'}
    try:
        url = f"https://statsapi.mlb.com/api/v1/people/{mlb_id}"
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        p = data.get('people', [{}])[0]
        return {
            'age': str(p.get('currentAge', '??')),
            'hand': p.get('pitchHand', {}).get('code', 'R'),
            'position': p.get('primaryPosition', {}).get('abbreviation'),
        }
    except Exception:
        return {'age': '??', 'hand': 'R'}

def fetch_headshot(mlb_id):
    """Fetch and process MLB headshot."""
    try:
        url = f'https://img.mlbstatic.com/mlb-photos/image/upload/d_people:generic:headshot:67:current.png/w_426,q_auto:best/v1/people/{mlb_id}/headshot/67/current'
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        img = Image.open(BytesIO(urllib.request.urlopen(req, timeout=10).read()))
        ha = np.array(img.convert('RGBA'))
        gm = ((np.abs(ha[:,:,0].astype(int)-ha[:,:,1].astype(int))<15) &
              (np.abs(ha[:,:,1].astype(int)-ha[:,:,2].astype(int))<15) &
              (ha[:,:,0]>170) & (ha[:,:,0]<230))
        ha[gm] = [255,255,255,255]
        return Image.fromarray(ha)
    except Exception:
        # Return a placeholder
        img = Image.new('RGBA', (213, 320), (50, 50, 50, 255))
        return img

def fetch_game_pks_for_date(date_str, include_live=False, sport_id=1, team_filter=None):
    url = f"https://statsapi.mlb.com/api/v1/schedule?date={date_str}&sportId={sport_id}&gameType=R,F,D,L,W"
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        game_pks = []
        for date_data in data.get('dates', []):
            for game in date_data.get('games', []):
                state = game.get('status', {}).get('abstractGameState', '')
                # A postponed game reads abstract 'Final' on its original date and the
                # makeup reuses the gamePk, so the coded state decides (_game_is_completed).
                if (state == 'Final' and game.get('status', {}).get('codedGameState') == 'F') or (include_live and state == 'Live'):
                    if team_filter:
                        away = game.get('teams',{}).get('away',{}).get('team',{}).get('name','')
                        home = game.get('teams',{}).get('home',{}).get('team',{}).get('name','')
                        if team_filter not in away and team_filter not in home:
                            continue
                    game_pks.append(game['gamePk'])
        return game_pks
    except Exception as e:
        print(f"  Error fetching schedule: {e}")
        return []

_person_name_cache = {}

def _lookup_person_lastfirst(person_id):
    """Fetch canonical lastFirstName from MLB people API (cached)."""
    if person_id in _person_name_cache:
        return _person_name_cache[person_id]
    try:
        url = f"https://statsapi.mlb.com/api/v1/people/{person_id}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            people = data.get('people', [])
            if people:
                name = people[0].get('lastFirstName', '')
                _person_name_cache[person_id] = name
                return name
    except Exception:
        pass
    _person_name_cache[person_id] = None
    return None

def _game_sport_ids(game_pks):
    """{gamePk: sport id} from the MLB schedule (11 = Triple-A, 14 = Single-A, 1 = MLB).
    Fails closed: a card must not render with games of unknown level, so a failed pull
    or a gamePk the schedule does not return stops the run."""
    from pipeline.fetch import _fetch_with_retry
    pks = sorted(game_pks)
    out = {}
    for i in range(0, len(pks), 100):
        url = ('https://statsapi.mlb.com/api/v1/schedule?hydrate=team&gamePks='
               + ','.join(pks[i:i + 100]))
        try:
            data = json.loads(_fetch_with_retry(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=20))
        except (OSError, ValueError) as e:
            sys.exit(f'Game-level lookup failed ({e}). The NEW card keeps Triple-A games '
                     f'only and cannot tell the level without it. Rerun when the MLB API answers.')
        for d in data.get('dates', []):
            for g in d.get('games', []):
                out[str(g['gamePk'])] = g['teams']['home']['team'].get('sport', {}).get('id')
    missing = [pk for pk in pks if out.get(pk) is None]
    if missing:
        sys.exit(f'Game-level lookup: the schedule returned no level for {", ".join(missing)}. '
                 f'Check those PitchID prefixes on the tab.')
    return out


def fetch_boxscore(game_pk):
    url = f"https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            box = json.loads(resp.read())
    except Exception as e:
        print(f"  Error fetching boxscore for {game_pk}: {e}")
        return None
    result = {'pitchers': []}
    for side in ['away', 'home']:
        team_data = box.get('teams', {}).get(side, {})
        team_name = team_data.get('team', {}).get('name', '')
        team_abbrev = TEAM_NAME_TO_ABBREV.get(team_name) or MILB_TEAM_NAME_TO_ABBREV.get(team_name, team_name)
        pitcher_ids = team_data.get('pitchers', [])
        players = team_data.get('players', {})
        for idx, pid in enumerate(pitcher_ids):
            p = players.get(f'ID{pid}', {})
            person = p.get('person', {})
            full_name = person.get('fullName', '')
            stats = p.get('stats', {}).get('pitching', {})
            if not stats: continue
            last_first = person.get('lastFirstName', '')
            if not last_first:
                # MiLB boxscores omit lastFirstName — fetch from people API
                person_id = person.get('id')
                if person_id:
                    last_first = _lookup_person_lastfirst(person_id) or ''
                if not last_first and full_name:
                    last_first = _fullname_to_lastfirst(full_name)
            result['pitchers'].append({
                'name': last_first, 'team': team_abbrev,
                'outs': stats.get('outs', 0),
                'r': stats.get('runs', 0), 'er': stats.get('earnedRuns', 0),
                'h': stats.get('hits', 0), 'hr': stats.get('homeRuns', 0),
                'so': stats.get('strikeOuts', 0), 'bb': stats.get('baseOnBalls', 0),
                'tbf': stats.get('battersFaced', 0),
                'wins': stats.get('wins', 0), 'losses': stats.get('losses', 0),
                'saves': stats.get('saves', 0), 'holds': stats.get('holds', 0),
                'is_starter': idx == 0,
            })
    return result

def fetch_boxscores_for_team(date_str, team_abbrev, include_live=False, game_pk=None, per_game=False):
    """Fetch boxscore stats for all pitchers on a team for a given date.

    per_game=True returns a LIST of per-game {name: pbox} dicts (so a
    reliever pitching both ends of a doubleheader counts twice); the default
    merged dict is kept for the single-game (game_pk) caller."""
    milb_config = MILB_TEAMS.get(team_abbrev)
    if game_pk:
        game_pks = [int(game_pk)]
        print(f"  Using game PK: {game_pk}")
    else:
        print(f"  Fetching boxscores for {date_str}...")
        sport_id = milb_config['sport_id'] if milb_config else 1
        team_filter = milb_config['search_name'] if milb_config else None
        game_pks = fetch_game_pks_for_date(date_str, include_live=include_live,
                                            sport_id=sport_id, team_filter=team_filter)
        status = "games (including live)" if include_live else "completed games"
        print(f"  Found {len(game_pks)} {status}")
    pitcher_stats = {}
    games = []
    for gpk in game_pks:
        box = fetch_boxscore(gpk)
        if not box: continue
        game = {}
        for p in box['pitchers']:
            if _box_side_matches(p['team'], team_abbrev):
                game[p['name']] = p
        games.append(game)
        pitcher_stats.update(game)
        time_module.sleep(0.1)
    return games if per_game else pitcher_stats


# ── Fast multi-date boxscore path (2026-07-30) ────────────────────────────
# The per-date loop above fetches the day's FULL league schedule and every
# boxscore in it (~16 requests/date, one team kept) — a season card burned
# ~1,700 sequential requests. This path is request-minimal with identical
# aggregation semantics: ONE ranged schedule call filtered to the team, a
# disk cache of parsed boxscores (Final games are immutable), and a small
# thread pool for the misses. Returns a LIST of per-GAME {name: pbox} dicts —
# per game, not per date, so a reliever pitching both ends of a doubleheader
# counts both appearances (the old per-date merge dropped one).

BOXSCORE_CACHE_PATH = os.path.join(os.path.dirname(METADATA_PATH), '_boxscore_cache.pkl')


def _load_boxscore_cache():
    try:
        import pickle
        with open(BOXSCORE_CACHE_PATH, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return {}


def _save_boxscore_cache(cache):
    try:
        import pickle
        with open(BOXSCORE_CACHE_PATH, 'wb') as f:
            pickle.dump(cache, f)
    except Exception as e:
        print(f"  WARNING: could not save boxscore cache: {e}")


def fetch_boxscores_for_team_dates(dates, team_abbrev, include_live=False):
    """Boxscores for a team across many dates: one schedule request, cached +
    parallel boxscore fetches. Only dates in `dates` are used (parity with the
    sheet-driven per-date loop)."""
    milb_config = MILB_TEAMS.get(team_abbrev)
    sport_id = milb_config['sport_id'] if milb_config else 1
    date_set = set(dates)
    lo, hi = min(date_set), max(date_set)
    url = (f"https://statsapi.mlb.com/api/v1/schedule?startDate={lo}&endDate={hi}"
           f"&sportId={sport_id}&gameType=R,F,D,L,W")
    if not milb_config:
        team_id = TEAM_ABBREV_TO_ID.get(team_abbrev)
        if team_id:
            url += f"&teamId={team_id}"
    print(f"  Fetching {team_abbrev} schedule {lo} → {hi} (one request)...")
    games_by_date = {}   # date -> [(game_pk, is_final), ...] in schedule order
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
        for date_data in data.get('dates', []):
            gd = date_data.get('date', '')
            if gd not in date_set:
                continue
            for game in date_data.get('games', []):
                state = game.get('status', {}).get('abstractGameState', '')
                # Coded 'F' only: a postponed game is abstract 'Final' on its original
                # date and its makeup reuses the gamePk, so one game counted twice
                # (T. Rogers read 75 G, 72.0 IP against an official 74, 71.0, 2026-11-04).
                _played = state == 'Final' and game.get('status', {}).get('codedGameState') == 'F'
                if not _played and not (include_live and state == 'Live'):
                    continue
                if milb_config:
                    away = game.get('teams', {}).get('away', {}).get('team', {}).get('name', '')
                    home = game.get('teams', {}).get('home', {}).get('team', {}).get('name', '')
                    if milb_config['search_name'] not in away and milb_config['search_name'] not in home:
                        continue
                games_by_date.setdefault(gd, []).append(
                    (game['gamePk'], _played))
    except Exception as e:
        print(f"  Error fetching ranged schedule: {e} — falling back to per-date fetch")
        return [g for gd in sorted(date_set)
                for g in fetch_boxscores_for_team(gd, team_abbrev,
                                                  include_live=include_live, per_game=True)]

    cache = _load_boxscore_cache()
    # Live games always refetch; Final games come from / land in the cache.
    # A cached entry from before the decision fields existed (wins/losses/
    # saves/holds, 2026-08-27) refetches once and re-caches with them.
    def _cache_ok(e):
        return bool(e) and all('wins' in q for q in e.get('pitchers', []))
    to_fetch = sorted({pk for pks in games_by_date.values()
                       for (pk, final) in pks
                       if not (final and _cache_ok(cache.get(str(pk))))})
    fetched = {}
    if to_fetch:
        print(f"  Fetching {len(to_fetch)} boxscores "
              f"({sum(len(v) for v in games_by_date.values()) - len(to_fetch)} cached)...")
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            for pk, box in zip(to_fetch, ex.map(fetch_boxscore, to_fetch)):
                fetched[pk] = box
    else:
        print(f"  All {sum(len(v) for v in games_by_date.values())} boxscores cached")
    cache_dirty = False
    for pks in games_by_date.values():
        for (pk, final) in pks:
            if final and pk in fetched and fetched[pk] is not None:
                cache[str(pk)] = fetched[pk]
                cache_dirty = True
    if cache_dirty:
        _save_boxscore_cache(cache)

    out = []
    for gd in sorted(games_by_date):
        for (pk, final) in games_by_date[gd]:
            box = fetched.get(pk) if pk in fetched else cache.get(str(pk))
            if box is not None and not _cache_ok(box) and pk not in fetched:
                continue  # stale pre-decision-field entry that failed refetch
            if not box:
                continue
            game = {}
            for p in box['pitchers']:
                if _box_side_matches(p['team'], team_abbrev):
                    game[p['name']] = p
            if game:
                out.append(game)
    return out


# ═══════════════════════════════════════════════════════════════
# CARD RENDERING (v30)
# ═══════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════
# PERCENTILE BUBBLE PANEL — ported from HitterCards.py so the pitcher
# card speaks the same visual language: a left-column stack of titled
# sections, each row a label + pill-bar-with-bubble + value. Bubbles are
# colored on the website's blue(bad)→red(good) percentile gradient. The
# ranks come from the pitcher leaderboard row (config['pctl_row']).
# ═══════════════════════════════════════════════════════════════
# (label, value_key, pctl_key, format_spec). Organized GM-style:
# outcome → swing-and-miss → contact suppression → stuff & command.
BUBBLE_COLUMNS = [
    ('RESULT', [
        # xRV (cumulative) above xRV/100 (rate): volume then efficiency, so a
        # reliever's strong rate and a starter's larger total both read.
        ('xRV',           'xRunValue', 'xRunValue_pctl', 'dec1+'),
        ('xRV/100',       'xRv100',    'xRv100_pctl',   'dec1+'),
        # Pitcher+ (2026-07-30): flagship composite right after the outcome
        # stat — mirrors the hitter card, where Hitter+ sits second in RESULT.
        ('Pitcher+',      'pitcherPlus', 'pitcherPlus_pctl', 'int'),
        # xwOBA dropped 2026-08-12 (scripts/research/cards/bubble_redundancy.py): r = -0.98
        # with xRV/100 across 842 arms, so it was the same row twice in a
        # currency the card does not lead with.
        ('K%',            'kPct',      'kPct_pctl',     'pct1'),
        ('BB%',           'bbPct',     'bbPct_pctl',    'pct1'),
        ('K-BB%',         'kbbPct',    'kbbPct_pctl',   'pct1'),
    ]),
    # 2026-07-20 bubble prune (page-card parity, battery-backed): dropped
    # Z-Whiff% (r=.83 w/ Whiff%), 2K Whiff% (r=.86), xwOBAcon (pitcher-side
    # rel .26), Zone% (pred ~0), FPS% (pred ~0) — all still in page tables.
    ('SWING & MISS', [
        ('Whiff%',     'swStrPct',          'swStrPct_pctl',          'pct1'),
        # Z-Whiff% (2026-07-30, scripts/research/hitter/zwhiff_incremental.py): predicts
        # next-season xwOBA-against beyond Whiff%+Chase%+K% in 8/8 replicates
        # (mean partial r .14); the unique bat-missing signal lives in-zone.
        ('Z-Whiff%',   'izWhiffPct',        'izWhiffPct_pctl',        'pct1'),
        ('Chase%',     'chasePct',          'chasePct_pctl',          'pct1'),
    ]),
    ('CONTACT MGMT', [
        ('xwOBAcon',   'xwOBAcon',         'xwOBAcon_pctl',         '3dec'),
        # BABIP directly under xwOBAcon (2026-08-03, per Wally): the pair
        # reads realized-vs-expected on contact — a BABIP tint that fights
        # the xwOBAcon tint flags batted-ball fortune at a glance. Pctl is
        # pipeline-inverted (PITCHER_INVERT_PCTL): lower BABIP = red.
        ('BABIP',      'babip',            'babip_pctl',            '3dec'),
        ('Hard-Hit%',  'hardHitPct',       'hardHitPct_pctl',       'pct1'),
        ('Barrel%',    'barrelPctAgainst', 'barrelPctAgainst_pctl', 'pct1'),
        # HR/FB% under Barrel% (2026-08-14, per Wally): damage quality vs
        # damage REALIZED — the pair reads HR fortune the way xwOBAcon/BABIP
        # reads batted-ball fortune. Measured split-half reliability in 2026
        # is ~0 (r=-0.09 at 20+ FB/half; the xFIP thesis), so this bubble is
        # a fortune flag by design, never a skill grade. Lower = better.
        ('HR/FB%',     'hrFbPct',          'hrFbPct_pctl',          'pct1'),
        ('GB%',        'gbPct',            'gbPct_pctl',            'pct1'),
        # PU% under GB% (2026-08-14, per Wally): the other free out. Real
        # skill: split-half r=0.43-0.45 vs GB%'s 0.59 on the same protocol.
        # Higher = better. (FanGraphs calls the cousin stat IFFB%; this is
        # popups per BIP, matching the sheets' BBType currency.)
        ('PU%',        'puPct',            'puPct_pctl',            'pct1'),
    ]),
    ('COMMAND & SHAPE', [
        ('Velocity',   'fbVelo',    'fbVelo_pctl',    'mph'),
        # Extension bubble REMOVED 2026-08-31 (per Wally). The per-pitch
        # table keeps its Ext column; only the percentile bubble is gone.
        ('Stuff+',     'stuffScore', 'stuffScore_pctl', 'int'),
        ('Loc+',       'locPlus',   'locPlus_pctl',   'int'),
        # Season Pitching+ (the Stuff+/Loc+ blend) RETIRED 2026-08-28; the
        # name now means the per-outing grade on daily cards.
    ]),
]


def _measure_text_axis_w(fig, strings, fontsize, weight, family='IBM Plex Sans'):
    """Width of the widest string, as a fraction of figure width.

    Measured off the real renderer rather than guessed as a fraction of the
    column, so the label and value gutters are sized to the text actually
    drawn and the pill bar can claim everything left over. Returns None if the
    backend can't measure yet, in which case callers keep their fixed
    fallback fractions.
    """
    try:
        renderer = fig.canvas.get_renderer()
    except Exception:
        return None
    widest = 0.0
    for s in strings:
        if not s:
            continue
        t = fig.text(0, 0, s, fontsize=fontsize, fontfamily=family,
                     fontweight=weight)
        try:
            widest = max(widest, t.get_window_extent(renderer=renderer).width)
        except Exception:
            t.remove()
            return None
        t.remove()
    fig_px = fig.get_size_inches()[0] * fig.dpi
    return (widest / fig_px) if fig_px else None


def _ink_left_pad(fig, s, size, weight, family='IBM Plex Sans'):
    """Gap from a ha='left' anchor to the string's first INK, as a fraction of
    figure width.

    matplotlib anchors a left-aligned string on its ADVANCE box, whose leading
    edge sits a side bearing short of the first painted pixel. That bearing
    differs by font, size and first glyph, so one constant cannot make three
    header lines flush with the same hard edge. Subtract this from a target x
    and the ink lands ON that x. TextPath reports real ink extents in points;
    dpi cancels, so only the figure width matters.
    """
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    if not s:
        return 0.0
    try:
        tp = TextPath((0, 0), s,
                      prop=FontProperties(family=family, weight=weight, size=size))
        x0 = tp.get_extents().x0
    except Exception:
        return 0.0          # unmeasurable: fall back to the raw anchor
    fw = fig.get_size_inches()[0]
    return (x0 / (72.0 * fw)) if fw else 0.0


def _format_bubble_value(v, spec):
    if v is None:
        return '—'
    try:
        v = float(v)
    except (TypeError, ValueError):
        return '—'
    if spec == '3dec':
        s = f'{v:.3f}'
        # Site convention: no leading 0 on rate stats like .425
        return s[1:] if s.startswith('0.') else (f'-{s[2:]}' if s.startswith('-0.') else s)
    if spec == 'dec2':
        return f'{v:.2f}'           # ERA/SIERA/xFIP keep the leading number
    if spec == 'pct1':
        return f'{v * 100:.1f}%' if abs(v) <= 1 else f'{v:.1f}%'
    if spec == 'int':
        return f'{half_up(v)}'
    if spec == 'dec1':
        v = v + 0.0 if abs(v) >= 0.05 else 0.0   # avoid '-0.0'
        return f'{v:.1f}'
    if spec == 'dec1+':
        # Per memory: never prefix positives with '+'. Negatives still get '-'.
        v = v if abs(v) >= 0.05 else 0.0          # avoid '-0.0'
        return f'{v:.1f}'
    if spec == 'mph':
        return f'{v:.1f} mph'
    if spec == 'ft':
        return f'{v:.1f} ft'
    if spec == 'ftin':
        # Feet and inches (6'10"), same as the pitch table's Ext column, so the
        # bubble and the table below it read in the same units.
        return fmt_fi(v)
    if spec == 'deg':
        return f'{v:.1f}°'
    return str(v)


def _percentile_color(pctl):
    """PRINT-IDENTITY percentile scale — matches the redesigned website's BUBBLE
    scale (Utils.percentileBubbleColor) and the hitter cards. Blends from a
    VISIBLE warm-greige floor at the 50th percentile toward slate (low) or brick
    (high), so mid-percentile bubbles read as filled discs on cream instead of
    vanishing into the paper. Endpoints kept light enough for ink text.
    pctl is 0-100, already directionally normalized (high = good for pitcher).
    Returns (fill_rgb01, ring_rgb01)."""
    if pctl is None:
        return (0.796, 0.722, 0.612), (0.757, 0.682, 0.573)  # greige neutral
    p = max(0, min(100, pctl))
    neutral = (203 / 255, 184 / 255, 156 / 255)       # warm greige, visible on cream
    target = (168 / 255, 54 / 255, 40 / 255) if p >= 50 else (86 / 255, 118 / 255, 152 / 255)
    t = (abs(p - 50) / 50.0) ** 0.72
    fill = tuple(neutral[i] + (target[i] - neutral[i]) * t for i in range(3))
    # Ring: a touch deeper so the circle reads distinct from the bar fill.
    tr = min(1.0, t * 1.10 + 0.05)
    ring = tuple(neutral[i] + (target[i] - neutral[i]) * tr for i in range(3))
    return fill, ring


def _pitcher_stat_cell_color(value_str, league_avg, scale, higher_is_better,
                             row_bg_hex, is_pct):
    """Headline-strip / table cell tint in the SAME blue→red hue family as the
    percentile bubbles: red = better than league avg (good for pitcher), blue =
    worse. Ported from HitterCards._hitter_stat_cell_color so the whole pitcher
    card speaks one color language (replaces the old green/red pct_cell_color).
    """
    if league_avg is None or not value_str or value_str == '—':
        return None
    try:
        if is_pct:
            val = float(value_str.replace('%', ''))
            diff = val - league_avg * 100
            denom = 8.0                      # ±8 pp → full intensity
        else:
            # Handle feet-inches (Ext, e.g. 6'3"), then plain numbers with any
            # trailing unit glyphs (", °, ' ft').
            val = _parse_fi(str(value_str))
            if val is None:
                val = float(str(value_str).replace('"', '').replace('°', '').replace(' ft', ''))
            diff = val - league_avg
            denom = scale
    except (ValueError, AttributeError):
        return None
    if not higher_is_better:
        diff = -diff
    intensity = max(-1.0, min(1.0, diff / denom))
    anchor = _percentile_color(100 if intensity >= 0 else 0)[0]
    target = tuple(int(round(ch * 255)) for ch in anchor)
    alpha = abs(intensity) * 0.72
    rb = int(row_bg_hex[1:3], 16)
    rg = int(row_bg_hex[3:5], 16)
    rbb = int(row_bg_hex[5:7], 16)
    r = int(rb * (1 - alpha) + target[0] * alpha)
    g = int(rg * (1 - alpha) + target[1] * alpha)
    b = int(rbb * (1 - alpha) + target[2] * alpha)
    return f'#{r:02x}{g:02x}{b:02x}'


def _z_cell_color(z, row_bg_hex, full_at=2.0):
    """Cell tint from a SIGNED z-score, same blue->red family as the rest of
    the card. Used only on daily cards, where the comparison is the pitcher's
    OWN season baseline rather than the league. z>0 (better/more) -> red.

    full_at is in standard errors: the ramp saturates at 2 SE, so a faint cell
    is a gap inside normal game-to-game noise and a saturated one is not.
    """
    if z is None:
        return None
    intensity = max(-1.0, min(1.0, z / full_at))
    anchor = _percentile_color(100 if intensity >= 0 else 0)[0]
    target = tuple(int(round(ch * 255)) for ch in anchor)
    alpha = abs(intensity) * 0.72
    rb, rg, rbb = (int(row_bg_hex[1:3], 16), int(row_bg_hex[3:5], 16),
                   int(row_bg_hex[5:7], 16))
    r = int(rb * (1 - alpha) + target[0] * alpha)
    g = int(rg * (1 - alpha) + target[1] * alpha)
    b = int(rbb * (1 - alpha) + target[2] * alpha)
    return f'#{r:02x}{g:02x}{b:02x}'


def _blom_expected_max(n):
    """E[max of n standard normals], Blom's approximation.

    A max is not a mean. The max of 34 pitches sits systematically BELOW the
    max of 386 purely from sample size (~0.75 mph on a fastball), so comparing
    a start's Max Velo to a season Max Velo without this correction paints
    almost every start blue. Bisects Phi rather than pulling in scipy for the
    one call: math has erf but no erfinv.
    """
    if n is None or n < 2:
        return None
    q = (n - 0.375) / (n + 0.25)
    lo, hi = -6.0, 6.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _pctl_cell_color(pctl, row_bg_hex):
    """Table-cell tint driven directly by an already-directional percentile
    (0-100, high = good), in the same blue→red family as _pitcher_stat_cell_color.
    Used for nVAA, whose 'good' direction flips by pitch type and is baked into
    the precomputed nVAA_pctl (FF: flatter/closer-to-zero better; SI: steeper)."""
    if pctl is None:
        return None
    intensity = max(-1.0, min(1.0, (pctl - 50) / 50.0))
    anchor = _percentile_color(100 if intensity >= 0 else 0)[0]
    target = tuple(int(round(ch * 255)) for ch in anchor)
    alpha = abs(intensity) * 0.72
    rb = int(row_bg_hex[1:3], 16); rg = int(row_bg_hex[3:5], 16); rbb = int(row_bg_hex[5:7], 16)
    r = int(rb * (1 - alpha) + target[0] * alpha)
    g = int(rg * (1 - alpha) + target[1] * alpha)
    b = int(rbb * (1 - alpha) + target[2] * alpha)
    return f'#{r:02x}{g:02x}{b:02x}'


def _velo_pctl_vs_ff(velo, config):
    """Approximate percentile of a velo vs the league FF velo distribution. Used
    only for the rare FC-only fallback bubble (a pitcher with no FF and no SI).
    Normal-CDF approx with the league FF mean and an assumed ~2.2 mph SD."""
    import math
    la = (config.get('league_avgs') or {}).get('FF') or {}
    mean = la.get('velocity')
    if mean is None or velo is None:
        return None
    sd = 2.2
    z = (velo - mean) / (sd * math.sqrt(2))
    return max(0.0, min(100.0, 100 * 0.5 * (1 + math.erf(z))))


def _bubble_columns_base(config, p_row):
    """Split the single 'Velocity' bubble into Fastball/Sinker velo bubbles
    (graded vs MLB same-pitch-type velo). A pitcher with neither falls back to a
    Cutter velo bubble graded vs league FF velo. Applies to MLB and ROC."""
    pitch_lb = config.get('pitch_lb') or {}
    def _vel(pt):
        d = pitch_lb.get(pt) or {}
        return d.get('velocity'), d.get('velocity_pctl')
    velo_rows = []
    # ONE fastball bubble (2026-07-28, per Wally): count-weighted average velo
    # across every fastball variant (FF/FA/SI) instead of separate FF and SI
    # rows that almost always read within half a tick of each other. The
    # percentile is the leaderboard's fbVelo rank (primary-fastball
    # definition) — the combined average differs by <0.2 mph in practice and
    # keeps the bubble on the same pool as the site. Falls back to the plain
    # per-type value when counts are missing (older leaderboard JSONs).
    _fbs = []
    for _t in ('FF', 'SI'):
        _d = pitch_lb.get(_t) or {}
        if _d.get('velocity') is not None:
            _fbs.append((_d['velocity'], _d.get('count') or 0, _d.get('velocity_pctl')))
    if _fbs:
        _wsum = sum(n for _v, n, _p in _fbs)
        if _wsum > 0:
            p_row['fbCombVelo'] = round(sum(v * n for v, n, _p in _fbs) / _wsum, 1)
        else:
            p_row['fbCombVelo'] = round(sum(v for v, _n, _p in _fbs) / len(_fbs), 1)
        p_row['fbCombVelo_pctl'] = (p_row.get('fbVelo_pctl')
                                    if p_row.get('fbVelo_pctl') is not None
                                    else _fbs[0][2])
        velo_rows.append(('Fastball Velo', 'fbCombVelo', 'fbCombVelo_pctl', 'mph'))
    if not velo_rows:
        fc_v, _ = _vel('FC')
        if fc_v is not None:
            p_row['fcVelo'] = fc_v
            p_row['fcVelo_pctl'] = _velo_pctl_vs_ff(fc_v, config)
            velo_rows.append(('Cutter Velo', 'fcVelo', 'fcVelo_pctl', 'mph'))
    if not velo_rows:
        return BUBBLE_COLUMNS
    # Rebuild columns, swapping the single 'Velocity' row for the velo rows.
    new_cols = []
    for name, metrics in BUBBLE_COLUMNS:
        new_metrics = []
        for m in metrics:
            if m[1] == 'fbVelo':
                new_metrics.extend(velo_rows)
            else:
                new_metrics.append(m)
        new_cols.append((name, new_metrics))
    return new_cols


def _bubble_columns_for(config, p_row):
    """Bubble columns for this card. Scratch-tab cards drop any bubble with no
    value instead of drawing a dash (per Wally, 2026-09-07); team cards keep the
    fixed layout, where every value is present anyway."""
    cols = _bubble_columns_base(config, p_row)
    if config.get('drop_empty_bubbles'):
        # A bubble needs BOTH a value and a rank here: HR/FB% and PU% carry
        # real values below their ranking floors (10 FB, 25 BIP) and would
        # otherwise draw a dash where the rank belongs (per Wally, 2026-09-07).
        cols = [(name, [m for m in metrics
                        if p_row.get(m[1]) is not None and p_row.get(m[2]) is not None])
                for name, metrics in cols]
        cols = [(name, metrics) for name, metrics in cols if metrics]
    return cols


_LEAGUE_XFIP_ANCHOR = {}
def _league_xfip_anchor():
    """League xFIP for the strip tint: count-weighted mean over MLB leaderboard
    rows, the same rule process_data uses for pitcherLeagueAverages['fip'].
    Cached per process. None when the leaderboard is unreadable."""
    if 'v' in _LEAGUE_XFIP_ANCHOR:
        return _LEAGUE_XFIP_ANCHOR['v']
    val = None
    lb = os.path.join(os.path.dirname(METADATA_PATH), 'pitcher_leaderboard_rs.json')
    try:
        with open(lb) as f:
            rows = json.load(f)
        pairs = [(r['xFIP'], r.get('count', 0)) for r in rows
                 if r.get('xFIP') is not None and r.get('count', 0) > 0
                 and r.get('team') in (AL_TEAMS | NL_TEAMS)]
        if pairs:
            val = round(sum(v * w for v, w in pairs) / sum(w for _, w in pairs), 4)
    except (OSError, ValueError, KeyError) as e:
        print(f"  WARNING: league xFIP anchor unavailable ({e}); xFIP tile untinted")
    _LEAGUE_XFIP_ANCHOR['v'] = val
    return val


def _render_percentile_bubbles(fig, p_row, grid_left, grid_right, grid_top, grid_bot, columns=None):
    """Left-column percentile panel (mirrors the website PERCENTILE RANKINGS
    sidebar). Vertical stack of section sub-headers + pill-bar rows. Grid bounds
    are passed in (fig coords) so the layout can be tuned from the call site.
    ROC pitchers: sections whose every metric is missing are dropped."""
    from matplotlib.patches import Rectangle, Ellipse, FancyBboxPatch

    col_w = grid_right - grid_left

    # Drop a section if the pitcher has no data for ANY metric in it (ROC/AAA
    # pitchers are missing the Statcast-derived bubbles — show nothing rather
    # than a column of dashes).
    _columns = []
    for name, metrics in (columns or BUBBLE_COLUMNS):
        if any(p_row.get(vk) is not None for _l, vk, _pk, _f in metrics):
            _columns.append((name, metrics))
    total_rows = sum(len(m) for _h, m in _columns)
    n_sections = len(_columns)
    if total_rows == 0:
        return

    grid_h = grid_top - grid_bot
    # Vertical spacing is fixed in INCHES (converted to fig fractions here) so
    # the rail renders identically whatever the figure's total height (the
    # season card grew 0.7in for the velo sparkline). Inch values = the
    # original fractions x the classic 17.5in frame.
    _fh_in = fig.get_size_inches()[1]
    SECTION_HEADER_H = 0.350 / _fh_in   # 0.020 * 17.5
    SECTION_TOP_GAP  = 0.105 / _fh_in   # 0.006 * 17.5
    SECTION_GAP      = 0.280 / _fh_in   # 0.016 * 17.5
    fixed_overhead = (n_sections * (SECTION_HEADER_H + SECTION_TOP_GAP)
                       + (n_sections - 1) * SECTION_GAP)
    row_h = (grid_h - fixed_overhead) / total_rows

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis('off'); ax.set_zorder(5)

    # Label and value gutters MEASURED from the strings this card will actually
    # draw, rather than reserved as a fixed fraction of the column. The old
    # 0.34/0.17 split left a large dead margin on every row; reclaiming it
    # lengthens the bar, and bar length is what makes percentiles legible —
    # travel per percentile point is (effective_bar_w - MIN_VISIBLE) / 100.
    ROW_FS = 12.5
    _labels = [m[0] for _s, ms in _columns for m in ms]
    _values = [_format_bubble_value(p_row.get(m[1]), m[3])
               for _s, ms in _columns for m in ms]
    _lw = _measure_text_axis_w(fig, _labels, ROW_FS, '500')
    _vw = _measure_text_axis_w(fig, _values, ROW_FS, '600')
    LABEL_W = _lw if _lw else col_w * 0.34
    VALUE_W = _vw if _vw else col_w * 0.17
    # Breathing room so the bar never crowds the text on either side.
    LABEL_BAR_GAP = 0.012
    BAR_VALUE_GAP = 0.012

    BAR_HEIGHT_IN  = 0.34
    bar_h_axis     = BAR_HEIGHT_IN / fig.get_size_inches()[1]
    CIRCLE_DIAM_IN = 0.40
    ellipse_w = CIRCLE_DIAM_IN / fig.get_size_inches()[0]
    ellipse_h = CIRCLE_DIAM_IN / fig.get_size_inches()[1]
    CIRCLE_CLEARANCE_AXIS_X = (CIRCLE_DIAM_IN / fig.get_size_inches()[0]) * 0.55

    x_label_left  = grid_left
    x_label_right = grid_left + LABEL_W
    x_bar_left    = x_label_right + LABEL_BAR_GAP
    x_bar_zone_right = grid_right - VALUE_W - BAR_VALUE_GAP
    x_bar_right   = x_bar_zone_right - CIRCLE_CLEARANCE_AXIS_X
    x_value_right = grid_right
    bar_total_w   = x_bar_right - x_bar_left
    rounding = bar_h_axis / 2

    y_cursor = grid_top
    for sec_idx, (section, metrics) in enumerate(_columns):
        if sec_idx > 0:
            y_cursor -= SECTION_GAP
        header_y = y_cursor
        ax.text(grid_left, header_y, section, ha='left', va='top',
                fontsize=12.5, fontfamily='IBM Plex Sans Condensed', fontweight='700',
                color=TEXT_SECONDARY)
        rule_y = header_y - SECTION_HEADER_H + 0.035 / _fh_in   # 0.002 * 17.5
        ax.add_patch(Rectangle((grid_left, rule_y), col_w, 0.0175 / _fh_in,
                                facecolor=TEXT_FAINT, edgecolor='none', alpha=0.5))
        y_cursor = header_y - SECTION_HEADER_H - SECTION_TOP_GAP

        for label, val_key, pctl_key, fmt_spec in metrics:
            row_top = y_cursor
            row_bot = y_cursor - row_h
            row_mid = (row_top + row_bot) / 2
            y_cursor = row_bot

            val = p_row.get(val_key)
            pctl = p_row.get(pctl_key)
            val_str = _format_bubble_value(val, fmt_spec)
            fill_color, ring_color = _percentile_color(pctl)

            ax.text(x_label_left, row_mid, label, ha='left', va='center',
                    fontsize=12.5, fontfamily='IBM Plex Sans', fontweight='500',
                    color=TEXT_PRIMARY)

            track_y = row_mid - bar_h_axis / 2
            track = FancyBboxPatch(
                (x_bar_left + rounding, track_y),
                bar_total_w - 2 * rounding, bar_h_axis,
                boxstyle=f'round,pad=0,rounding_size={rounding}',
                facecolor=TEXT_FAINT, edgecolor='none', alpha=0.20,
                linewidth=0, zorder=8)
            ax.add_patch(track)

            radius_x = ellipse_w / 2
            effective_bar_w = bar_total_w - 2 * radius_x
            p = max(0, min(100, pctl)) / 100.0 if pctl is not None else 0
            MIN_VISIBLE = radius_x * 1.5
            visible_fill_w = MIN_VISIBLE + p * (effective_bar_w - MIN_VISIBLE)
            FILL_INTO_CIRCLE = radius_x * 0.85
            fill_render_w = visible_fill_w + FILL_INTO_CIRCLE
            if pctl is not None and fill_render_w > 0:
                fill = Rectangle((x_bar_left, track_y), fill_render_w, bar_h_axis,
                                 facecolor=fill_color, edgecolor='none',
                                 alpha=0.95, zorder=9)
                ax.add_patch(fill)
                fill.set_clip_path(track)

            circle_x = x_bar_left + visible_fill_w + radius_x
            ell = Ellipse((circle_x, row_mid), ellipse_w, ellipse_h,
                           facecolor=ring_color, edgecolor='none',
                           linewidth=0, zorder=12)
            ax.add_patch(ell)
            label_pctl = f'{int(round(pctl))}' if pctl is not None else '—'
            ax.text(circle_x, row_mid, label_pctl, ha='center', va='center',
                    fontsize=10.5, fontfamily='IBM Plex Sans', fontweight='700',
                    color=TEXT_PRIMARY, zorder=13)

            ax.text(x_value_right, row_mid, val_str, ha='right', va='center',
                    fontsize=12.5, fontfamily='IBM Plex Sans', fontweight='600',
                    color=TEXT_PRIMARY)


# Batted-ball palette tuned for the warm-paper theme.
_BB_TYPES = ['ground_ball', 'line_drive', 'fly_ball', 'popup']
_BB_COLORS = {'ground_ball': '#2E8FA8', 'line_drive': '#FF6B6B',
              'fly_ball': '#7B68EE', 'popup': '#FF9F43'}
_BB_LABELS = {'ground_ball': 'Ground Ball', 'line_drive': 'Line Drive',
              'fly_ball': 'Fly Ball', 'popup': 'Popup'}


def _render_single_game_panel(fig, pitches, config=None):
    """Single-game extras in the old layout (warm-paper palette): a batted-ball
    donut + per-pitch stacked bars top-left (below the stat strip), and per-hand
    usage bars on the right (below the movement plot). Location plots are placed
    on the left by render_card; the percentile-bubble panel is skipped."""
    from matplotlib.patches import Rectangle, FancyBboxPatch
    import matplotlib.patches as mpatches
    TRACK = '#d8ccb4'   # warm bar track

    # ── VELOCITY BY PITCH ──────────────────────────────────────────────
    # Replaces the batted-ball donut AND the per-pitch-type stacked bars. Both
    # described 8 batted balls across 2 categories, which is closer to
    # decoration than information; the freed width is spent on the one thing a
    # 78-pitch sample supports, which is the shape of his velocity through the
    # start. Dashed lines are his own season average for that pitch, so a tired
    # start is visible rather than inferred.
    #
    # ORDER MATTERS. `pitches` arrives grouped by pitch type, not
    # chronological, so plotting it as received produced a tidy monotonic slide
    # that was an artifact of the sort and not of his arm. PitchID is
    # game_pk_atbat_pitch, zero-padded, so a lexicographic sort is exact game
    # order.
    _sl = (config or {}).get('season_pitch_lb') or {}
    ax_v = fig.add_axes([0.012, 0.596, 0.458, 0.140]); ax_v.set_facecolor(PLOT_PANEL)
    _ord = sorted(pitches, key=lambda q: str(q.get('PitchID') or ''))
    _seq = [(i2 + 1, sf(q.get('Velocity')), q.get('Pitch Type', ''))
            for i2, q in enumerate(_ord)]
    _seq = [(i2, v, pt) for i2, v, pt in _seq if v is not None and pt]
    if _seq:
        _n_by_pt = defaultdict(int)
        for _, _, pt in _seq:
            _n_by_pt[pt] += 1
        _xmax = max(i2 for i2, _, _ in _seq) + 1
        # Reference line for every pitch type he threw today whose SEASON
        # sample supports a baseline. There is deliberately no floor on today's
        # count: an 8-pitch curveball still has a real season average, and
        # suppressing the line just left the reader wondering where it went.
        _dashed_drawn = False
        for pt, cnt in _n_by_pt.items():
            _sb = _sl.get(pt) or {}
            if (_sb.get('count') or 0) < SEASON_DELTA_MIN:
                continue
            if _sb.get('velocity') is None:
                continue
            ax_v.axhline(_sb['velocity'], color=PITCH_COLORS.get(pt, '#999'),
                         linewidth=1.1, linestyle='--', alpha=0.6, zorder=1)
            _dashed_drawn = True
        for pt in PITCH_ORDER:
            _pp2 = [(i2, v) for i2, v, q in _seq if q == pt]
            if not _pp2:
                continue
            ax_v.scatter([i2 for i2, _ in _pp2], [v for _, v in _pp2],
                         c=PITCH_COLORS.get(pt, '#999'), s=30, alpha=1.0,
                         edgecolors=PLOT_PANEL, linewidths=0.4, zorder=3)
        ax_v.set_xlim(0, _xmax)
        ax_v.tick_params(labelsize=8, colors=TEXT_MUTED, length=2.5, pad=2)
        ax_v.grid(True, alpha=0.4, color=GRID_COLOR, linewidth=0.6)
        for _sp in ax_v.spines.values():
            _sp.set_color(TEXT_FAINT)
        ax_v.set_xlabel('pitch number', fontsize=8.5, color=TEXT_MUTED,
                        fontweight='bold', fontfamily='IBM Plex Sans', labelpad=1.5)
        ax_v.set_ylabel('MPH', fontsize=8.5, color=TEXT_MUTED, fontweight='bold',
                        fontfamily='IBM Plex Sans', labelpad=2)
        # Above the axes: inside, the pitch dots ran straight through it.
        fig.text(0.012, 0.742, 'VELOCITY BY PITCH', fontsize=11,
                 fontweight='bold', color=TEXT_SECONDARY,
                 fontfamily='IBM Plex Sans', va='bottom', ha='left')
        # Notes render BLACK on every layout (2026-08-13, per Wally — the
        # muted gray read too faint at card scale).
        # Only when a line exists. AAA-tab pitchers have no leaderboard row,
        # so the note described a line that was never drawn (2026-08-21).
        if _dashed_drawn:
            ax_v.text(0.992, 0.04, 'dashed = his season average',
                      transform=ax_v.transAxes, fontsize=7.5, color='#000000',
                      fontfamily='IBM Plex Sans', va='bottom', ha='right', zorder=6)
    else:
        ax_v.axis('off')

    # ── usage bars (right, below the movement plot) ──
    usage = {'L': defaultdict(int), 'R': defaultdict(int)}
    tot = {'L': 0, 'R': 0}
    for p in pitches:
        bh, pt = p.get('Bats', ''), p.get('Pitch Type', '')
        if bh in ('L', 'R') and pt:
            usage[bh][pt] += 1; tot[bh] += 1

    # Season per-hand usage for the bar ticks (config['season_hand_usage'],
    # computed in main from ALL of this pitcher's rows in the tabs read this
    # run). Empty dict → no ticks, no note.
    _season_u = (config or {}).get('season_hand_usage') or {}

    def _usage(rect, data, total, title, hand):
        ax = fig.add_axes(rect); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axis('off'); ax.set_facecolor(BG)
        # Pitch count in the title: the bars are percentages, so without it a
        # 55.6% slider off 18 pitches looks the same as one off 180.
        _ttl = title if not total else f'{title} ({total} pitch{"" if total == 1 else "es"})'
        ax.text(0.5, 0.99, _ttl, fontsize=12, fontweight='bold', ha='center', va='top',
                color=TEXT_SECONDARY, fontfamily='IBM Plex Sans')
        spts = sorted(data, key=lambda x: (-data[x], PITCH_ORDER.index(x) if x in PITCH_ORDER else 99))
        if not spts:
            return
        n = len(spts); rh = min(0.13, 0.78 / n); gap = 0.02
        _up = usage_pcts({pt: data[pt] for pt in spts}, 1, total)
        for i, pt in enumerate(spts):
            y = 0.80 - i * (rh + gap); pct = data[pt] / total if total else 0
            color = PITCH_COLORS.get(pt, '#999'); tcb = badge_text_color(color)
            ax.add_patch(FancyBboxPatch((0.04, y - rh * 0.4), 0.10, rh * 0.8,
                         boxstyle="round,pad=0.006", facecolor=color, edgecolor='none'))
            ax.text(0.09, y, pt, fontsize=8, ha='center', va='center', color=tcb, fontweight='bold')
            ax.add_patch(Rectangle((0.17, y - rh * 0.28), 0.58, rh * 0.56, facecolor=TRACK, edgecolor='none'))
            if pct > 0:
                ax.add_patch(Rectangle((0.17, y - rh * 0.28), 0.58 * pct, rh * 0.56, facecolor=color, edgecolor='none'))
            ax.text(0.78, y, ("< 1%" if 0 < pct*100 < 1 else f'{_up[pt]:.1f}%'), fontsize=10, va='center', ha='left',
                    color=TEXT_PRIMARY, fontweight='bold', fontfamily='IBM Plex Sans')
            # Season-usage tick: the track is a 0-100% ruler, so the tick
            # rides the TRACK, not the colored fill — an under-average night
            # puts it on empty tan past the fill. Paper halo under dark ink
            # keeps it legible on both the fill and the track.
            _sp = _season_u.get(hand, {}).get(pt)
            if _sp is not None:
                _tx = 0.17 + 0.58 * _sp
                ax.plot([_tx, _tx], [y - rh * 0.34, y + rh * 0.34], color=BG,
                        linewidth=3.2, solid_capstyle='butt', zorder=4)
                ax.plot([_tx, _tx], [y - rh * 0.34, y + rh * 0.34],
                        color=TEXT_PRIMARY, linewidth=1.3,
                        solid_capstyle='butt', zorder=5)

    # Anchor y=0.25 bottom-aligns a full six-row block with the location
    # panels' bottom edge (2026-08-20, per Wally; was 0.32). One fixed
    # geometry for every card — smaller arsenals keep this title height and
    # end higher, which real 2-3 pitch reliever cards render fine.
    _usage([0.55, 0.25, 0.22, 0.17], usage['R'], tot['R'], 'VS RHH', 'R')
    _usage([0.77, 0.25, 0.22, 0.17], usage['L'], tot['L'], 'VS LHH', 'L')
    # Tick key — same style as the W/B/H key, centered under the pair of
    # usage groups (axes span 0.55-0.99, midpoint 0.77) and vertically
    # centered between a full six-row block's bottom track edge and the
    # table's top border, equal gaps both ways (per Wally 2026-08-20).
    # y calibrated on the RENDERED output, not raw figure fractions —
    # savefig runs bbox_inches='tight', which shifts the pixel mapping.
    if _season_u.get('R') or _season_u.get('L'):
        fig.text(0.77, 0.234, '| = his season usage vs. that handedness',
                 fontsize=8, color='#000000', va='center', ha='center',
                 fontfamily='IBM Plex Sans', fontweight='bold')



# Per-type league pools for the season social table's Strike% and Whiff% tints:
# (pitcher hand, batter hand, pitch type) -> sorted MLB cell values, read once per run.
# Season-card color gates (2026-11-03, per Wally), set near the k where half the visible
# spread is signal (scripts/research/cards/social_stabilize.py): Strike% k 106 pitches,
# Whiff% k 40 swings, Loc+ k 44 pitches (134 since the 2026-11-18 grade change, see SOCIAL_LOC_MIN_PITCHES). Stuff+ (k 1-2) has no gate. The .50 point is a
# convention, not an optimum. xwOBAcon (k about 336 BIP) never reaches it: its tint gates at
# the card's 25 BIP convention so the column matches the others (2026-11-05, per Wally), about
# 7% signal at the gate, so read that color as description of the sample, not as skill.
SOCIAL_STRIKE_MIN_PITCHES = 100
SOCIAL_WHIFF_MIN_SWINGS = 40
# Where the arm-angle ray stops, in inches of horizontal break on the arm side (a display
# convention, per Wally 2026-11-06: the frame is 25, the ray read too long).
_AA_RAY_HB = 20.0
# Loc+ on the social table's cell (pitcher x batter hand x type): k 134 pitches on the location
# value (132 / 142 / 134 on 2024-2026, scripts/research/locplus/locplus_location_gates.py social;
# the same run reads 43-44 on the old grade, whose gate was 50). 135 is that k at a round number.
# 125 with the far-miss rule on (2026-11-19, locplus_shape_gates.py: 134 with the rule off, 125 on).
SOCIAL_LOC_MIN_PITCHES = 125

# Captions under the Stuff+ chips of the SEASON social card (2026-11-23, per Wally). A
# four-seam and a sinker always show nVAA, coloured by the leaderboard's own percentile
# (flatter is better for a four-seam, steeper for a sinker, as on the site). Another pitch
# type shows a note only when a metric that adds information for THAT type is far from
# normal. The list is measured (scripts/research/cards/pitch_type_metric_importance.py:
# next-season run value with Whiff%, Strike% and xwOBAcon held equal, 2021-2025): cutter spin
# rate; curveball two-strike whiff% and chase%; changeup chase% and velocity gap to the
# fastball. No slider, sweeper or splitter metric passed, so those chips carry no note.
# A note always ranks against MLB, on an AAA card too.
# The changeup's velocity gap is no longer a caption (2026-11-24, per Wally): it ran into the
# next chip's caption, and on Stuff+'s fastball rule it adds little beyond the results
# (-.04, SE .03, 3 of 4 pairs). _social_note_stats still measures it ('dvelo').
SOCIAL_NOTE_RULES = {'FC': ('spin',), 'CU': ('k2', 'chase'), 'KC': ('k2', 'chase'), 'CH': ('chase',)}
SOCIAL_NOTE_POOL_TYPE = {'KC': 'CU'}     # the curveball metrics were measured on CU and KC together
SOCIAL_NOTE_PCTL = 10                    # a note prints at or beyond the 10th / 90th MLB percentile: a display convention
# Minimum denominator. k2 (two-strike swings) and chase (pitches out of the zone): the
# split-half .50 point on the widest 2026 pool (scripts/research/cards/social_note_gates.py:
# 52 and 36-38; both rise with the pool's floor, so each is a convention at that reading).
# Spin, velocity and nVAA repeat at once (k under 1); 25 pitches only keeps a stray type out.
SOCIAL_NOTE_MIN = {'k2': 52, 'chase': 38, 'spin': 25, 'dvelo': 25, 'nvaa': 25}
SOCIAL_NOTE_HIGH_GOOD = {'k2': True, 'chase': True, 'spin': True, 'dvelo': False}   # dvelo is negative: a larger gap is better
SOCIAL_NOTE_LABEL = {'k2': '2K WHIFF', 'chase': 'CHASE', 'spin': 'SPIN', 'dvelo': 'VELO GAP'}
_SOCIAL_NOTE_POOLS = None


def _social_note_stats(plist):
    """{pitch type: {metric: (value, denominator)}} for the caption metrics of ONE pitcher's
    pitches. Definitions follow pipeline/compute.py: chase is swings at pitches out of the
    zone; two-strike whiff is whiffs over two-strike swings with bunt contact out."""
    from pipeline.utils import BUNT_BB_TYPES
    by = defaultdict(list)
    for p in plist:
        if p.get('Pitch Type'):
            by[p['Pitch Type']].append(p)

    def mean(pp, k):
        v = [x for x in (sf(q.get(k)) for q in pp) if x is not None]
        return (sum(v) / len(v), len(v)) if v else (None, 0)

    def out_of_zone(q):
        iz = q.get('InZone')
        return iz == 'No' if iz in ('Yes', 'No') else compute_iz(q) is False

    # The fastball of the velocity gap is Stuff+'s reference (build_df in train_stuff.py): the
    # most-thrown of four-seam and sinker; the cutter only for a pitcher with neither, or on
    # the cutter-anchor list. Until 2026-11-23 a cutter thrown more than both was the reference,
    # and Herget's changeup read a 0.8 mph gap against his 86 mph cutter.
    from stuff_plus.train_stuff import FC_ANCHOR_PITCHERS
    _who = next((q.get('Pitcher') for q in plist if q.get('Pitcher')), None)
    _cand = ('FC',) if _who in FC_ANCHOR_PITCHERS and 'FC' in by else (tuple(t for t in ('FF', 'SI') if t in by) or ('FC',))
    fb = max((t for t in _cand if t in by), key=lambda t: len(by[t]), default=None)
    fb_v = mean(by[fb], 'Velocity')[0] if fb else None
    out = {}
    for pt, pp in by.items():
        v, n = mean(pp, 'Velocity')
        ooz = [q for q in pp if out_of_zone(q)]
        two = [q for q in pp if '-' in (q.get('Count') or '') and q['Count'].split('-')[1] == '2'
               and q.get('Description') in SWING_DESCRIPTIONS and q.get('BBType') not in BUNT_BB_TYPES]
        out[pt] = {
            'spin': mean(pp, 'Spin Rate'),
            'dvelo': (v - fb_v, n) if v is not None and fb_v is not None and pt != fb else (None, 0),
            'chase': (sum(1 for q in ooz if q.get('Description') in SWING_DESCRIPTIONS) / len(ooz), len(ooz)) if ooz else (None, 0),
            'k2': (sum(1 for q in two if q.get('Description') in WHIFF_DESCRIPTIONS) / len(two), len(two)) if two else (None, 0),
        }
    return out


def _social_note_pools():
    """{(pitch type, metric): sorted MLB values}, one value per pitcher with the metric's
    minimum sample, from the season pickle. Loaded once per process."""
    global _SOCIAL_NOTE_POOLS
    if _SOCIAL_NOTE_POOLS is None:
        need = set(SOCIAL_NOTE_RULES) | {'FF', 'SI', 'FC'}     # the fastballs set the velocity gap
        by = defaultdict(list)
        for p in _load_mlb_pickle() or []:
            if p.get('Pitch Type') in need:
                by[p.get('Pitcher')].append(p)
        pools = defaultdict(list)
        for pl in by.values():
            for pt, d in _social_note_stats(pl).items():
                for m in SOCIAL_NOTE_RULES.get(pt, ()):
                    v, n = d[m]
                    if v is not None and n >= SOCIAL_NOTE_MIN[m]:
                        pools[(SOCIAL_NOTE_POOL_TYPE.get(pt, pt), m)].append(v)
        _SOCIAL_NOTE_POOLS = {k: sorted(v) for k, v in pools.items()}
        print("  Social note pools: " + ', '.join(f"{k[0]} {k[1]} {len(v)}" for k, v in sorted(_SOCIAL_NOTE_POOLS.items())))
    return _SOCIAL_NOTE_POOLS


def _social_captions(config, pitches, types):
    """{pitch type: (label, value text, percentile with high = good or None)} for the chips
    of the season social card: nVAA for FF and SI, a standout note for the types in
    SOCIAL_NOTE_RULES, nothing for the rest."""
    import bisect
    lb = config.get('pitch_lb') or {}
    counts = defaultdict(int)
    for p in pitches:
        counts[p.get('Pitch Type')] += 1
    caps, stats, pools = {}, None, None
    for pt in types:
        if pt in ('FF', 'SI'):
            r = lb.get(pt) or {}
            if r.get('nVAA') is not None and counts[pt] >= SOCIAL_NOTE_MIN['nvaa']:
                caps[pt] = ('nVAA', f"{r['nVAA']:.1f}\u00b0", r.get('nVAA_pctl'))
            continue
        if pt not in SOCIAL_NOTE_RULES:
            continue
        if stats is None:
            stats, pools = _social_note_stats(pitches), _social_note_pools()
        best = None
        for m in SOCIAL_NOTE_RULES[pt]:
            v, n = (stats.get(pt) or {}).get(m, (None, 0))
            pool = pools.get((SOCIAL_NOTE_POOL_TYPE.get(pt, pt), m)) or []
            if v is None or n < SOCIAL_NOTE_MIN[m] or len(pool) < 30:
                continue
            pc = 100.0 * (bisect.bisect_left(pool, v) + bisect.bisect_right(pool, v)) / (2 * len(pool))
            if SOCIAL_NOTE_PCTL < pc < 100 - SOCIAL_NOTE_PCTL:
                continue
            if best is None or abs(pc - 50) > best[0]:
                text = (f"{half_up(v)}" if m == 'spin' else f"{abs(v):.1f} mph" if m == 'dvelo'
                        else f"{half_up(100 * v)}%")
                best = (abs(pc - 50), SOCIAL_NOTE_LABEL[m], text, pc if SOCIAL_NOTE_HIGH_GOOD[m] else 100 - pc)
        if best:
            caps[pt] = best[1:]
    return caps
# Evidence tint for Strike%, Whiff% and the per-hand Loc+ chip of the season social card
# (2026-11-23, per Wally), the rule the xRV/100 column already uses: the colour is where the
# cell's value, shrunk by n / (n + K), sits on the SD of real differences of its group
# (pitcher hand, batter hand, pitch type). The printed number stays the cell's own, and a cell
# under its gate still fades. K is the interior optimum of a sweep (half of a cell, shrunk,
# scored against the other half; scripts/research/cards/social_evidence_tint.py): Strike% 110
# pitches (flat 90-150, 100-120 by season, 2021-2026), Whiff% 40 swings (flat 35-50, 40-45 by
# season). Chosen on five seasons, the rule beats the raw value over a gate on the sixth in
# 6/6 for both. Loc+ 130 pitches (flat 100-170) is measured on 2026 ONLY, the one season with
# per-pitch Loc+: it has no replicate. The spread is measured on the cells at each gate.
SOCIAL_STRIKE_SHRINK_K = 110.0
SOCIAL_WHIFF_SHRINK_K = 40.0
SOCIAL_LOC_SHRINK_K = 130.0


def _evid_groups(cells, k, min_n):
    """cells: ((throws, bats, pitch type), denominator, summed value). Returns {group: {'mu':
    the group mean over every event, 'sd': the SD of real differences between cells, 'cells',
    'own'}}, the estimator of _xrv_pools_from_cells: sd^2 is the mean of deviation^2 x
    n / (n + k) over the cells at min_n; a group under 30 such cells borrows the spread of its
    pitch type, then of all pitches (30 is a floor on the estimate, a convention)."""
    tot = defaultdict(lambda: [0.0, 0])
    for key, n, x in cells:
        if x is not None and n:
            tot[key][0] += x
            tot[key][1] += n
    out = {key: {'mu': t[0] / t[1], 'sd': None, 'cells': 0, '_ss': 0.0} for key, t in tot.items() if t[1]}
    for key, n, x in cells:
        if x is not None and n >= min_n:
            g = out[key]
            g['_ss'] += (x / n - g['mu']) ** 2 * n / (n + k)
            g['cells'] += 1
    by_pt, every = defaultdict(lambda: [0.0, 0]), [0.0, 0]
    for key, g in out.items():
        for acc in (by_pt[key[2]], every):
            acc[0] += g['_ss']
            acc[1] += g['cells']
    for key, g in out.items():
        ss, c = next(((a, b) for a, b in ((g['_ss'], g['cells']), tuple(by_pt[key[2]]), tuple(every)) if b >= 30), (0.0, 0))
        g['sd'] = math.sqrt(ss / c) if c else None
        g['own'] = g['cells'] >= 30
        del g['_ss']
    return out


def _evid_pctl(v, n, g, k):
    """0-100, high = a higher value: where the cell's shrunk value sits on the normal spread of
    real differences of its group. None when the group has no measured spread."""
    if v is None or not n or not g or not g.get('sd'):
        return None
    z = (v - g['mu']) * n / (n + k) / g['sd']
    return 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _attach_evid(pools, cells):
    """Add the Strike% and Whiff% evidence groups ('strike_g', 'whiff_g') to the tint pools.
    cells: (throws, bats, pitch type, pitches, strikes, swings, whiffs)."""
    sg = _evid_groups([((th, bh, pt), n, st) for th, bh, pt, n, st, sw, wh in cells],
                      SOCIAL_STRIKE_SHRINK_K, SOCIAL_STRIKE_MIN_PITCHES)
    wg = _evid_groups([((th, bh, pt), sw, wh) for th, bh, pt, n, st, sw, wh in cells],
                      SOCIAL_WHIFF_SHRINK_K, SOCIAL_WHIFF_MIN_SWINGS)
    for key in set(sg) | set(wg):
        q = pools.setdefault(key, {'strike': [], 'whiff': []})
        q['strike_g'], q['whiff_g'] = sg.get(key), wg.get(key)
    print(f"  Evidence tint groups: Strike% {sum(1 for g in sg.values() if g['own'])} of {len(sg)} with their own spread, "
          f"Whiff% {sum(1 for g in wg.values() if g['own'])} of {len(wg)} (the rest borrow)")


_SOCIAL_TINT_POOLS = None


def _social_tint_pools():
    global _SOCIAL_TINT_POOLS
    if _SOCIAL_TINT_POOLS is not None:
        return _SOCIAL_TINT_POOLS
    cells = defaultdict(lambda: [0, 0, 0, 0])   # pitches, strikes, swings, whiffs
    for p in _load_mlb_pickle() or []:
        if p.get('_source') != 'MLB' or not p.get('Pitch Type'):
            continue
        c = cells[(p.get('Pitcher'), p.get('PTeam'), p.get('Throws'), p.get('Bats'), p.get('Pitch Type'))]
        d = p.get('Description')
        c[0] += 1
        c[1] += d in STRIKE_DESC
        c[2] += d in SWING_DESC
        c[3] += d in WHIFF_DESCRIPTIONS
    pools = {}
    for (_nm, _tm, th, bh, pt), (n, st, sw, wh) in cells.items():
        q = pools.setdefault((th, bh, pt), {'strike': [], 'whiff': []})
        if n >= SOCIAL_STRIKE_MIN_PITCHES:
            q['strike'].append(st / n)
        if sw >= SOCIAL_WHIFF_MIN_SWINGS:
            q['whiff'].append(wh / sw)
    for q in pools.values():
        q['strike'].sort()
        q['whiff'].sort()
    _attach_evid(pools, [(th, bh, pt, n, st, sw, wh) for (_nm, _tm, th, bh, pt), (n, st, sw, wh) in cells.items()])
    _SOCIAL_TINT_POOLS = pools
    print(f"  Social tint pools: {len(pools)} type x hand groups")
    return pools


_SOCIAL_LOC_POOLS = None


def _social_loc_pools():
    """{(pitcher hand, batter hand, pitch type): evidence group} for the per-hand Loc+ chip,
    one cell per pitcher and club (_evid_groups). Always MLB: Loc+ is a pitch metric
    (AAA_MLB_RULED), so the AAA ruler never swaps this pool."""
    global _SOCIAL_LOC_POOLS
    if _SOCIAL_LOC_POOLS is None:
        cells = defaultdict(lambda: [0.0, 0])
        for p in _load_mlb_pickle() or []:
            if p.get('_source', 'MLB') != 'MLB' or not p.get('Pitch Type'):
                continue
            v = sf(p.get('Loc+'))
            if v is not None:
                c = cells[(p.get('Pitcher'), p.get('PTeam'), p.get('Throws'), p.get('Bats'), p.get('Pitch Type'))]
                c[0] += v
                c[1] += 1
        _SOCIAL_LOC_POOLS = _evid_groups([((th, bh, pt), k, tot) for (_nm, _tm, th, bh, pt), (tot, k) in cells.items()],
                                         SOCIAL_LOC_SHRINK_K, SOCIAL_LOC_MIN_PITCHES)
        print(f"  Social Loc+ groups: {sum(g['cells'] for g in _SOCIAL_LOC_POOLS.values())} cells at "
              f"{SOCIAL_LOC_MIN_PITCHES}+ pitches, {sum(1 for g in _SOCIAL_LOC_POOLS.values() if g['own'])} of "
              f"{len(_SOCIAL_LOC_POOLS)} groups with their own spread")
    return _SOCIAL_LOC_POOLS


# Season extension of every pitcher in the Savant percentile pool (pctl_pool_rows), for
# the social card's extension tint. Loaded once per process.
_SOCIAL_EXT_POOL = None


def _social_ext_pool():
    global _SOCIAL_EXT_POOL
    if _SOCIAL_EXT_POOL is None and _SEASON_POOL:
        _SOCIAL_EXT_POOL = sorted(v for v in (_SEASON_POOL['pitchers'][str(k)].get('extension')
                                              for k in _SEASON_POOL['qualified']) if v is not None)
    if _SOCIAL_EXT_POOL is None:
        from pipeline.utils import pctl_pool_rows
        _d = os.path.dirname(METADATA_PATH)
        with open(os.path.join(_d, 'pitcher_leaderboard_rs.json')) as f:
            _rows = json.load(f)
        with open(METADATA_PATH) as f:
            _tg = json.load(f).get('teamGamesPlayed')
        _SOCIAL_EXT_POOL = sorted(r['extension'] for r in pctl_pool_rows(_rows, 'pitcher', _tg, True)
                                  if r.get('extension') is not None)
    return _SOCIAL_EXT_POOL


# xwOBAcon pools on the same cells, gated at XWC_COLOR_MIN_BIP.
_SOCIAL_XWC_POOLS = None


def _social_xwc_pools():
    global _SOCIAL_XWC_POOLS
    if _SOCIAL_XWC_POOLS is not None:
        return _SOCIAL_XWC_POOLS
    from pipeline.compute import compute_expected_stats
    cells = defaultdict(list)
    for p in _load_mlb_pickle() or []:
        if p.get('_source') == 'MLB' and p.get('Pitch Type') and p.get('Description') == 'In Play':
            cells[(p.get('Pitcher'), p.get('PTeam'), p.get('Throws'), p.get('Bats'), p.get('Pitch Type'))].append(p)
    pools, sizes = defaultdict(list), []
    for (_nm, _tm, th, bh, pt), pl in cells.items():
        sizes.append(len(pl))
        if len(pl) >= XWC_COLOR_MIN_BIP:
            v = compute_expected_stats(pl, None).get('xwOBAcon')
            if v is not None:
                pools[(th, bh, pt)].append(v)
    for v in pools.values():
        v.sort()
    _SOCIAL_XWC_POOLS = pools
    sizes.sort()
    print(f"  xwOBAcon pools: {len(sizes)} cells, median {sizes[len(sizes) // 2]} BIP, "
          f"{sum(1 for n in sizes if n >= XWC_COLOR_MIN_BIP)} at {XWC_COLOR_MIN_BIP}+ BIP, "
          f"{sum(1 for n in sizes if n >= 100)} at 100+ BIP")
    return pools


# xRV/100 on the season social table's cell (pitcher x batter hand x type). The NUMBER is the
# cell's own value. The TINT reads the value shrunk toward the mean of its group (pitcher hand,
# batter hand, type) by the evidence behind it, n / (n + SOCIAL_XRV_SHRINK_K), and places it on
# the spread of REAL differences between cells of that group (2026-11-23, per Wally): a large
# cell shows a strong colour, a small one a pale colour, with no hard gate on the colour. A
# rank among the shrunk values of other cells would not do that: most cells are small, so a
# small cell would still rank at an extreme among its equals.
# SOCIAL_XRV_SHRINK_K: the cell size at which split-half reliability is .50, measured on
# 2021-2026 (scripts/research/cards/social_xrv_gate.py: 525 pitches pooled, a bracketed
# crossing; k is about flat across cell-size bands, 419-618; 431-611 in the four seasons whose
# bands cross). Under SOCIAL_XRV_MIN_PITCHES the number fades like Strike% does: the Strike%
# gate, a CONVENTION chosen so one row fades its two rate cells together (reliability at 100
# pitches is .16).
SOCIAL_XRV_SHRINK_K = 525.0
SOCIAL_XRV_MIN_PITCHES = SOCIAL_STRIKE_MIN_PITCHES
_SOCIAL_XRV_POOLS = None


def _xrv_shrunk(v100, n, mu):
    """A cell's xRV/100 pulled toward its group mean by its evidence."""
    return mu + (v100 - mu) * n / (n + SOCIAL_XRV_SHRINK_K)


def _xrv_pools_from_cells(cells):
    """cells: (throws, bats, pitch type, pitches, summed xRV in runs). Returns
    {(throws, bats, pitch type): {'mu': group mean per 100, 'sd': the SD of real differences
    between cells, 'cells': how many cells set it}}. The mean counts every pitch of the group.
    With reliability n / (n + K), a cell's squared deviation is on average sd^2 x (1 + K / n),
    so sd^2 is the mean of deviation^2 x n / (n + K) over the cells at SOCIAL_XRV_MIN_PITCHES."""
    tot = defaultdict(lambda: [0.0, 0])
    for th, bh, pt, n, x in cells:
        if x is not None and n:
            t = tot[(th, bh, pt)]
            t[0] += x
            t[1] += n
    out = {k: {'mu': t[0] / t[1] * 100, 'sd': None, 'cells': 0, '_ss': 0.0} for k, t in tot.items() if t[1]}
    for th, bh, pt, n, x in cells:
        if x is not None and n >= SOCIAL_XRV_MIN_PITCHES:
            g = out[(th, bh, pt)]
            g['_ss'] += (x / n * 100 - g['mu']) ** 2 * n / (n + SOCIAL_XRV_SHRINK_K)
            g['cells'] += 1
    # A group under 30 cells (a left-hander's changeup to left-handed batters) has no spread of
    # its own: it borrows the spread of its pitch type over all hands, then of all pitches.
    # 30 is a floor on the estimate, a convention. The group keeps its own mean.
    by_pt, every = defaultdict(lambda: [0.0, 0]), [0.0, 0]
    for (th, bh, pt), g in out.items():
        for acc in (by_pt[pt], every):
            acc[0] += g['_ss']
            acc[1] += g['cells']
    for (th, bh, pt), g in out.items():
        ss, c = next(((a, b) for a, b in ((g['_ss'], g['cells']), tuple(by_pt[pt]), tuple(every)) if b >= 30), (0.0, 0))
        g['sd'] = math.sqrt(ss / c) if c else None
        g['own'] = g['cells'] >= 30
        del g['_ss']
    return out


def _xrv_tint_pctl(v100, n, g):
    """0-100, high = good for the pitcher: where the cell's shrunk value sits on the normal
    spread of real differences of its group. None when the group has no measured spread."""
    if not g or not g.get('sd'):
        return None
    z = (_xrv_shrunk(v100, n, g['mu']) - g['mu']) / g['sd']
    return 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _social_xrv_pools():
    """The MLB groups of _xrv_pools_from_cells, through the same _social_xrv the card's own
    cells use. Loaded once per process; the AAA ruler replaces it (_install_aaa_pools)."""
    global _SOCIAL_XRV_POOLS
    if _SOCIAL_XRV_POOLS is None:
        by = defaultdict(list)
        for p in _load_mlb_pickle() or []:
            if p.get('_source') == 'MLB' and p.get('Pitch Type'):
                by[(p.get('Pitcher'), p.get('PTeam'), p.get('Throws'), p.get('Bats'), p.get('Pitch Type'))].append(p)
        _SOCIAL_XRV_POOLS = _xrv_pools_from_cells(
            [(th, bh, pt, len(pl), _social_xrv(pl)[0]) for (_nm, _tm, th, bh, pt), pl in by.items()])
        print(f"  xRV/100 pools: {sum(g['cells'] for g in _SOCIAL_XRV_POOLS.values())} cells at "
              f"{SOCIAL_XRV_MIN_PITCHES}+ pitches, {sum(1 for g in _SOCIAL_XRV_POOLS.values() if g['own'])} of "
              f"{len(_SOCIAL_XRV_POOLS)} type x hand groups with their own spread (the rest borrow); tint on the value "
              f"shrunk with k {SOCIAL_XRV_SHRINK_K:.0f}")
    return _SOCIAL_XRV_POOLS


def render_social_card(config, pitches, output_file):
    """Consolidated 1080-wide social card (2026-08-27, per Wally; 1350 tall on a daily card,
    height follows the rows on a season card). The full
    card stays on the website; this is the feed variant, one question per
    card — daily: "how did the start go"; season: "how good is he".

    Pitching+ on the daily strip is the OUTING grade (2026-08-28, per
    Wally): the frozen stuff/loc/csw/xRV composite scored against the
    season's single-outing pool — NOT the retired 0.72/0.28 blend of the
    two tiles beside it. Value only, same tile format as STUFF+/LOC+; the
    percentile-of-outings lives in the tint. Hero order per Wally: FB Velo | Whiffs |
    CSW%. Movement axes tick every 5 inches. Usage renders as one stacked
    horizontal bar between the plot and the grades. No insight notes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from pipeline.compute import compute_expected_stats

    is_season = (config.get('stat_headers') or [''])[0] == 'G'
    _tbl = _spl = False

    fig = plt.figure(figsize=(8, 10), dpi=135)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis('off'); fig.patch.set_facecolor(BG)

    def rrect(x, y, w, h, fc, ec=SUBTLE_BORDER, lw=0.9, r=0.012):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                    facecolor=fc, edgecolor=ec, linewidth=lw,
                                    mutation_aspect=0.8))

    def txt(x, y, t, size, color=TEXT_PRIMARY, weight='bold', family='IBM Plex Sans',
            ha='center', va='center', style='normal'):
        ax.text(x, y, t, fontsize=size, color=color, fontweight=weight,
                fontfamily=family, ha=ha, va=va, fontstyle=style)

    def ink_txt(x, y, t, size, color, weight='bold', family='IBM Plex Sans',
                zorder=5, ax_=None, skew=0.0):
        # Center a string on its GLYPH INK, not on the layout box. matplotlib's
        # ha/va='center' centers the advance box, which carries side bearings
        # and full font ascent/descent, so '1' and digits with no descender sit
        # visibly off inside a small disc. TextPath gives the real ink extents
        # in points; the offset converts to the TARGET axes' data units by
        # asking that axes what one point is worth, so the same call works on
        # the card's 0-1 canvas and inside the movement plot's inch scale.
        # It draws the glyphs as PATHS, not as text: Agg grid-fits a text
        # object's glyph origin to a whole device pixel, which at this size
        # throws the ink up to a pixel off center and by a different amount
        # per string ('5' and '26' land differently). A path goes through the
        # same subpixel renderer as the disc itself, so the ink lands where
        # the math puts it on every row.
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        from matplotlib.patches import PathPatch
        from matplotlib.transforms import Affine2D
        a = ax if ax_ is None else ax_
        fp = FontProperties(family=family, weight=weight, size=size)
        tp = TextPath((0, 0), t, prop=fp)
        bb = tp.get_extents()
        ppd = fig.dpi / 72.0
        inv = a.transData.inverted()
        d0 = inv.transform((0.0, 0.0))
        d1 = inv.transform((ppd, ppd))
        # Signed on purpose: an inverted axis gives a negative factor, which is
        # what keeps the glyphs reading forward on screen.
        sx, sy = d1[0] - d0[0], d1[1] - d0[1]
        tr = (Affine2D()
              .translate(-0.5 * (bb.x0 + bb.x1), -0.5 * (bb.y0 + bb.y1))
              # The card's fonts have no italic files, so a slant is a sheared path.
              .skew_deg(skew, 0).scale(sx, sy).translate(x, y))
        a.add_patch(PathPatch(tr.transform_path(tp), facecolor=color,
                              edgecolor='none', zorder=zorder,
                              transform=a.transData, clip_on=False))

    def gtint(g, kind='stuff', mix=None):
        # Grade tint on the print scale. The 4-points-per-percentile map is a
        # display convention (a +/-12.5 grade spans the full ramp), not a
        # measured constant. The centre is 100, the MLB average, at every level
        # (2026-11-23, per Wally): the grade is on the MLB scale, so its colour is too.
        if g is None:
            return DARK_CELL
        f, _ = _percentile_color(max(0, min(100, 50 + (g - 100.0) * 4)))
        return f

    # usage from the card's own pitches, largest first
    from collections import Counter
    mix = Counter(p.get('Pitch Type') for p in pitches if p.get('Pitch Type'))
    total = sum(mix.values()) or 1
    usage = mix.most_common()

    # top stripes in usage order
    xcur = 0.0
    for pt_, n_ in usage:
        w_ = n_ / total
        ax.add_patch(Rectangle((xcur, 0.994), w_, 0.006, facecolor=PITCH_COLORS.get(pt_, '#777'),
                               edgecolor='none'))
        xcur += w_

    # header
    L, R = 0.055, 0.945
    # The card's LEFT RAIL. rrect() strokes lw=0.9pt centred on the path, so a
    # tile's PAINTED edge sits half a stroke left of L. Text anchored at L would
    # read ~1px inside the tiles, so every left-aligned element on the rail backs
    # off that half stroke and then subtracts its own ink bearing.
    _rail = L - (0.9 / 2.0) / (72.0 * fig.get_size_inches()[0])
    # The social header carries no Through date (2026-11-03, per Wally).
    kick = ('%s' % config.get('game_date', '')).split('  ·  Through')[0].upper()
    opp = config.get('opponent')
    if not is_season and opp:
        kick += '  ·  VS %s' % opp
    # Header lines sit on the card's LEFT RAIL: the same edge the tile row, the
    # section labels and the footer already use. They were stem-aligned to the
    # y-tick numbers (px 39) until 2026-08-31; per Wally they now align to the
    # leftmost tile's left face.
    #
    # Two corrections make that flush to the PIXEL rather than to the maths:
    #  1. Each line subtracts its OWN ink bearing. The bearing differs by font,
    #     size and first glyph, so one constant leaves only one line flush.
    #  2. The rail backs off half the tile's border stroke. rrect() strokes
    #     lw=0.9pt centred on the path, so the tile's PAINTED edge sits ~0.84px
    #     left of L while text ink starts at L. The eye compares painted edges,
    #     so without this the header reads 1px inside the tiles.
    _hx_kick = _rail - _ink_left_pad(fig, kick, 11.5, 'bold')
    txt(_hx_kick, 0.970, kick, 11.5, ACCENT, 'bold', ha='left')
    _nm = config['display_name'].upper()
    _nsz = 27 if len(_nm) <= 16 else (23 if len(_nm) <= 20 else 20)
    _hx_name = _rail - _ink_left_pad(fig, _nm, _nsz, 'black', 'Bitter')
    ax.text(_hx_name, 0.961, _nm, fontsize=_nsz, color=TEXT_PRIMARY,
            fontweight='black', fontfamily='Bitter', ha='left', va='top')
    hand_code = 'LHP' if config.get('hand') == 'L' else 'RHP'
    _club = config.get('team', '')
    # A combined label names its clubs in the order he played for them
    # (2026-11-03, per Wally): STL/MIL, not 2TM.
    from pipeline.utils import is_combined_team as _is_combined_label
    if _is_combined_label(_club):
        _order = list(dict.fromkeys(
            p.get('PTeam') for p in sorted(pitches, key=lambda q: str(q.get('Game Date') or ''))
            if p.get('PTeam')))
        if _order:
            _club = '/'.join(_order)
    meta = f"{hand_code}  |  {_club}"
    if is_season:
        sh, sv = config['stat_headers'], config['stat_values']

        def _sval(k):
            return sv[sh.index(k)] if k in sh else None

        # Appearances beside the team (2026-09-01, per Wally). GS only shows
        # when he actually started: a pure reliever reads '61 G', not
        # '61 G · 0 GS'. IP follows them; its tile went to ERA (2026-11-03, per Wally).
        _bits = []
        _g, _gs = _sval('G'), _sval('GS')
        if _g is not None:
            _bits.append(f"{_g} G")
        try:
            _started = int(str(_gs)) > 0
        except (TypeError, ValueError):
            _started = False
        if _started:
            _bits.append(f"{_gs} GS")
        if _sval('IP') is not None:
            _bits.append(f"{_sval('IP')} IP")
        if _bits:
            meta += "  |  " + "  |  ".join(_bits)
    else:
        meta += f"  |  {len(pitches)} pitches"
        _bx = config.get('social_box') or {}
        if _bx.get('wins'):      _dec, _dc = 'W',  ACCENT
        elif _bx.get('losses'):  _dec, _dc = 'L',  '#567698'
        elif _bx.get('saves'):   _dec, _dc = 'SV', ACCENT
        elif _bx.get('holds'):   _dec, _dc = 'H',  TEXT_MUTED
        else:                    _dec, _dc = '',   TEXT_MUTED   # no decision:
                                                               # nothing renders
        if _dec:
            meta += '  |  '
    _hx_meta = _rail - _ink_left_pad(fig, meta, 11, 'bold')
    _mw = _measure_text_axis_w(fig, [meta], 11, 'bold') if not is_season else None
    if not is_season and _mw is None:
        # No renderer yet: one draw, decision inline uncolored.
        txt(_hx_meta, 0.913, meta + _dec, 11, TEXT_MUTED, 'bold', ha='left')
    else:
        txt(_hx_meta, 0.913, meta, 11, TEXT_MUTED, 'bold', ha='left')
        if not is_season:
            txt(_hx_meta + _mw, 0.913, _dec, 11, _dc, 'black', ha='left')

    # Percentile text under each season tile (2026-11-23, per Wally): the percentile that sets
    # the tile's colour. The table and the chips carry none: their colour is the read there.
    _pc_on = bool(config.get('social_pctl')) and is_season

    def _ord(p):
        n = int(max(1, min(100, half_up(p))))
        sfx = 'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
        return f'{n}{sfx} pctl'

    def _ink_on(fc):
        # White text unless it falls under the usual 3:1 minimum for a large mark on
        # this fill (2026-11-03, per Wally): white failed on the pale near-league tints.
        from matplotlib.colors import to_rgb
        v = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in to_rgb(fc)]
        lum = .2126 * v[0] + .7152 * v[1] + .0722 * v[2]
        return '#ffffff' if 1.05 / (lum + .05) >= 3.0 else TEXT_PRIMARY

    def tile_row(y, h, cells, vsize=17, ksize=8.2, ssize=7.2, gap=0.012,
                 ggap=None, glabels=None):
        # Ink follows _ink_on: the tile's own tint decides it.
        # OPTICAL right margin: the rounded last tile overshoots the plot
        # spine's extreme by ~3px so its flat face reads flush (rounded
        # shapes look short of a straight edge they mathematically touch).
        # A cell's 'g' names its group; with ggap set, a change of group
        # opens the wider gap, and glabels {g: text} prints a small label
        # over that group. Cells with no 'g' lay out as before.
        _R_opt = R + 0.0028
        n = len(cells)
        _brk = [i > 0 and ggap is not None and c.get('g') != cells[i - 1].get('g')
                for i, c in enumerate(cells)]
        nb = sum(_brk)
        w = (_R_opt - L - gap * (n - 1 - nb) - (ggap or 0) * nb) / n
        _gx = {}
        x = L - w - gap
        for i, c in enumerate(cells):
            x += w + (ggap if _brk[i] else gap)
            if c.get('g') is not None:
                _gx.setdefault(c['g'], [x, x + w])[1] = x + w
            fc = c.get('fc', DARK_CELL)
            ink = _ink_on(fc)
            rrect(x, y, w, h, fc)
            cy = y + h / 2
            # A sub-line ('per 180 IP') sits UNDER the tile, so every value and key
            # keeps one position across the row (2026-11-17, per Wally).
            txt(x + w / 2, cy + 0.006, c['v'], vsize, ink, weight='black', family='Bitter')
            txt(x + w / 2, cy - 0.015, c['k'], ksize, ink)
            if c.get('sub'):
                txt(x + w / 2, y - 0.0075, c['sub'], ssize, TEXT_SECONDARY, 'normal')
            elif _pc_on and c.get('p') is not None:
                txt(x + w / 2, y - 0.0075, _ord(c['p']), ssize, TEXT_SECONDARY, 'normal')
        for g, lab in (glabels or {}).items():
            if g not in _gx:
                continue
            x0, x1 = _gx[g]
            txt((x0 + x1) / 2, y + h + 0.009, lab, 7.4, TEXT_SECONDARY)
            ax.plot([x0 + 0.004, x1 - 0.004], [y + h + 0.0035] * 2, color=SUBTLE_BORDER,
                    lw=1.0, transform=ax.transAxes, solid_capstyle='round')

    # Per-pitch grade atoms. Defined for BOTH card types since 2026-09-01:
    # the split table reads them, and season/range cards now render that table.
    _satoms = config.get('social_atoms') or {}

    def _atom_of(p, col, kind):
        # Sheet grade cell first; computed fallback for a live-scraped game
        # whose cells are still blank (2026-08-28, parity with the full card).
        v = sf(p.get(col))
        if v is not None:
            return int(round(v))
        return (_satoms.get(kind) or {}).get(str(p.get('PitchID') or ''))

    if not is_season:
        box = config.get('social_box') or {}
        ip_str = config['stat_values'][config['stat_headers'].index('IP')]
        # One row: the official line plus the tinted verdict tiles (Whiffs
        # dropped for room per Wally 2026-08-28; whiff detail lives in the
        # per-type table). The freed second row goes to the plot.
        s_at = [v for v in (_atom_of(p, 'Stuff+', 'stuff') for p in pitches)
                if v is not None]
        l_at = [v for v in (_atom_of(p, 'Loc+', 'loc') for p in pitches)
                if v is not None]
        sg = (sum(s_at) / len(s_at)) if s_at else None
        lg_ = (sum(l_at) / len(l_at)) if l_at else None
        _mix_all = Counter(p.get('Pitch Type') for p in pitches if p.get('Pitch Type'))
        # Tile order per Wally 2026-09-05: IP | H | ER | K | BB, then the
        # grades — the line reads what happened (hits, runs) before how
        # (strikeouts, walks).
        line = [
            {'v': ip_str, 'k': 'IP'},
            {'v': str(box.get('h', '—')), 'k': 'H'},
            {'v': str(box.get('er', '—')), 'k': 'ER'},
            {'v': str(box.get('so', '—')), 'k': 'K'},
            {'v': str(box.get('bb', '—')), 'k': 'BB'},
            {'v': '—' if sg is None else f"{half_up(sg)}", 'k': 'STUFF+', 'fc': gtint(sg, 'stuff', _mix_all)},
            {'v': '—' if lg_ is None else f"{half_up(lg_)}", 'k': 'LOC+', 'fc': gtint(lg_, 'loc', _mix_all)},
        ]
        # Same two-line format as the STUFF+/LOC+ tiles (per Wally): value
        # over key, no sub-line — the percentile lives only in the tint.
        _opp = config.get('outing_pitching') or (None, None)
        line.append({
            'v': '—' if _opp[0] is None else f"{half_up(_opp[0])}",
            'k': 'PITCHING+',
            'fc': (_percentile_color(_opp[1])[0] if _opp[1] is not None
                   else DARK_CELL)})
        tile_row(0.835, 0.052, line, vsize=19)
        # The split per-hand table IS the daily social card (2026-08-28,
        # per Wally — the --table/--split prototype toggles are gone).
        _tbl = _spl = True
        # Plot shifted up by HALF the former tile-to-plot gap (0.035/2,
        # 2026-08-28 per Wally) — same height, more air under the x-label.
        # FIXED geometry (2026-09-10, per Wally): the plot and the rows keep
        # one size on every daily card, so a seven-type arsenal and a
        # three-type one share a frame. The table is sized for the biggest
        # arsenal that happens: header + 7 types + TOTAL at the 0.034 row
        # rhythm, last baseline at the 0.040 footer clearance. Measured on
        # 20,033 2026 outings: 98.1% throw <= 6 types, 1.7% throw 7, 0.2%
        # throw 8-9 (those alone shrink their rows; the plot never moves).
        # The plot bottom follows from that: header baseline + the fixed
        # 0.0695 x-label stack, i.e. 0.3815 against the season card's
        # 0.4355 (which keeps two hand sections and its adaptive rows).
        mv_top = 0.8175
        mv_bot = (0.040 + (SOCIAL_DAILY_MAX_TYPES + 1) * SOCIAL_ROW_H
                  + SOCIAL_XLABEL_STACK)
    else:
        # Season / date-range social cards use the DAILY layout (2026-09-01,
        # per Wally): same tile row shape, same centroid movement plot, same
        # per-hand split table. Only the tile CONTENTS differ, because a season
        # has no single box score to show. The old layout — an ERA trio, a row
        # of six percentile discs and arsenal chips — is gone.
        sh, sv = config['stat_headers'], config['stat_values']
        prow = config.get('pctl_row') or {}

        def _tint(p):
            f, _ = _percentile_color(p)
            return f

        def _num(key, fmt, pctl_key=None):
            v = prow.get(key)
            return {'v': '—' if v is None else fmt(v), 'k': None,
                    'fc': _tint(prow.get(pctl_key or (key + '_pctl'))),
                    'p': prow.get(pctl_key or (key + '_pctl'))}

        # Two tile groups: 2026 (ERA, hdERA, K%, BB%, hdWAR), then the grades
        # of what he throws (STUFF+, LOC+). A third group, 2027 PROJ (hpERA
        # and hpWAR), was on the card from 2026-11-17 to 2026-12-01 and left
        # every card per Wally. IP moved to the header on 2026-11-03.
        #
        # K% and BB% rather than K-BB% and Whiff% (2026-09-01, per Wally, and
        # the data agrees): K% and Whiff% correlate +0.830 across 412 arms at
        # 30+ IP, so that pair is 83% one number, while K% and BB% correlate
        # +0.085 and are effectively independent. It costs nothing to split
        # them — R^2 against hpERA is .447 for K%+BB% and .455 for
        # K-BB%+Whiff%. The card already carries four derived numbers; these
        # two are raw inputs, which is what it was short of.
        #
        # No percentile inversion here. bbPct_pctl and era_pctl already put the
        # GOOD end high (a 3.4% walk rate scores 96), so _percentile_color
        # tints them the right way round — verified 2026-09-01.
        _erav = sv[sh.index('ERA')] if 'ERA' in sh else '—'
        line = [{'v': _erav, 'k': 'ERA', 'fc': _tint(prow.get('era_pctl')), 'p': prow.get('era_pctl')}]
        # hdERA -> xFIP when the row has no hdERA. Gated on the DATA, never on
        # team == ROC: the bat-speed bubble and the rocHide arm angle both
        # encoded "this can never happen" and went stale silently, so if hdERA
        # ever becomes scoreable for AAA this reverts with no code change.
        #
        # WHY hdERA is absent for AAA, and why xFIP is the stand-in: measured on
        # ~800 pitcher-seasons at both levels 2023-2025, the AAA->MLB shift is
        # +0.077 ERA for hpERA and +0.765 for hdERA, because hdERA is nearly
        # pure xwOBA and contact outcomes do not translate across levels. xFIP
        # normalises HR/FB, the most level- and park-sensitive component, so it
        # travels better than FIP or SIERA. It still rests on K and BB, which do
        # blend AAA hitters, so it is the least-bad ERA-family stand-in rather
        # than a clean translation.
        _mid = (('hdERA', 'hdERA') if prow.get('hdERA') is not None
                else ('xFIP', 'xFIP'))
        line[0]['g'] = 0
        for g, key, lab, fmt in (
                (0, _mid[0],      _mid[1],  lambda v: f"{v:.2f}"),
                (0, 'kPct',       'K%',     lambda v: f"{v*100:.1f}%"),
                (0, 'bbPct',      'BB%',    lambda v: f"{v*100:.1f}%"),
                (0, 'hWAR',       'hdWAR',  lambda v: f"{v:.1f}"),
                (1, 'stuffScore', 'STUFF+', lambda v: f"{half_up(v)}"),
                (1, 'locPlus',    'LOC+',   lambda v: f"{half_up(v)}")):
            cell = _num(key, fmt)
            # Under the AAA ruler the two grades are on the MLB scale, so their tile takes
            # the MLB value tint (gtint), not the AAA percentile (2026-11-23, per Wally).
            if key in ('stuffScore', 'locPlus') and config.get('aaa_ruler') and prow.get(key) is not None:
                cell['fc'] = gtint(prow[key])
            cell['k'] = lab
            cell['g'] = g
            line.append(cell)
        # A stat with no value leaves the row, as on an AFL card (2026-11-03, per Wally).
        line = [c for c in line if c['v'] != '—']
        # '23.2%' touches the edge above 16 (measured at nine tiles). 0.026
        # between groups is a display convention.
        tile_row(0.835, 0.052, line, vsize=16, ksize=7.6, ssize=6.2, gap=0.010,
                 ggap=0.026)
        _tbl = _spl = True
        mv_top, mv_bot = 0.8175, 0.4355
        # The season plot gives the Stuff+ strip its height back (2026-11-05, per Wally).
        if config.get('stuff_place') == 'strip':
            mv_bot += 0.025
    # card_height "fit" (2026-11-05, per Wally) keeps every element at one size on a season
    # card and lets the card's height follow the row count. The canvas axes stay a 1350 px
    # box anchored at the top, so y below 0 is below that box. Rows use May's size, the
    # 13-line table that fills 1350 px exactly; a display convention, not a measured value.
    # Captions under the Stuff+ chips (season card). Built here because the fit height reads them.
    _caps = (_social_captions(config, pitches, [t_ for t_ in mix if t_])
             if is_season and config.get('stuff_place') == 'strip' else {})
    _cap_h = 0.018 if _caps else 0.0    # the caption line's height, a display convention
    _fit_rh, _fit_vb = None, 0.0
    if is_season and config.get('card_height') == 'fit' and config.get('stuff_place') == 'strip':
        _fit_rh = 0.325 / 12.0
        _fit_lines = 0
        for _b in ('L', 'R'):
            _c = Counter(p.get('Pitch Type') for p in pitches
                         if p.get('Bats') == _b and p.get('Pitch Type'))
            if _c:
                _n = sum(_c.values())
                _fit_lines += 1 + sum(1 for v in _c.values() if v / _n >= 0.01)
        _fit_vb = (mv_bot - SOCIAL_XLABEL_STACK + 0.010 - 0.036 - _cap_h) - (_fit_lines - 1) * _fit_rh - 0.040
        _fit_in = round(1350 * (1 - _fit_vb)) / 135.0
        fig.set_size_inches(8, _fit_in)
        ax.set_position([0, 1 - 10.0 / _fit_in, 1, 10.0 / _fit_in])
    _fig_b, _fig_h = ax.get_position().y0, ax.get_position().height

    # movement plot (faded cloud + labeled centroids; ticks every 5)
    # Inset from the left card edge so the y-axis label ('INDUCED
    # VERTICAL BREAK') renders fully instead of pressing the border.
    mv = fig.add_axes([L + 0.018, _fig_b + mv_bot * _fig_h, R - L - 0.018,
                       (mv_top - mv_bot) * _fig_h])
    mv.set_facecolor(PLOT_PANEL)
    _lim = 25   # one frame for daily + season (daily was 20 until
                # 2026-08-28, per Wally: big-run arsenals clipped at the edge)
    mv.set_xlim(-_lim, _lim); mv.set_ylim(-_lim, _lim)
    for s_ in mv.spines.values():
        s_.set_color(SUBTLE_BORDER)
    tks = list(range(-_lim, _lim + 1, 5))
    mv.set_xticks(tks); mv.set_yticks(tks)
    mv.tick_params(labelsize=7.5, colors=TEXT_PRIMARY, length=2.5)
    mv.set_xlabel('HORIZONTAL BREAK (in)', fontsize=8, color=TEXT_PRIMARY, fontweight='bold', labelpad=4)
    mv.set_ylabel('INDUCED VERTICAL BREAK (in)', fontsize=8, color=TEXT_PRIMARY, fontweight='bold', labelpad=5)
    # Dashed gridlines every 5" on both axes (2026-08-28, per Wally;
    # alpha 0.7 chosen from an A/B against 0.9 — reads when queried,
    # recedes otherwise). The zero lines keep a heavier weight so the
    # origin still anchors the frame.
    for _t in tks:
        if _t == 0 or abs(_t) == _lim:
            continue
        mv.axhline(_t, color=GRID_COLOR, lw=0.75, ls=(0, (3, 4)), alpha=0.7)
        mv.axvline(_t, color=GRID_COLOR, lw=0.75, ls=(0, (3, 4)), alpha=0.7)
    mv.axhline(0, color=GRID_COLOR, lw=1.2, ls=(0, (4, 4)))
    mv.axvline(0, color=GRID_COLOR, lw=1.2, ls=(0, (4, 4)))
    groups = {}
    _velo_acc = {}
    for p in pitches:
        _pt, _v = p.get('Pitch Type'), sf(p.get('Velocity'))
        if _pt and _v is not None:
            _velo_acc.setdefault(_pt, []).append(_v)
    velo_by_type = {k: sum(v) / len(v) for k, v in _velo_acc.items()}
    for p in pitches:
        pt_, iv, hb = p.get('Pitch Type'), sf(p.get('xIndVrtBrk', p.get('IndVertBrk'))), \
            sf(p.get('xHorzBrk', p.get('HorzBrk')))
        if pt_ and iv is not None and hb is not None:
            groups.setdefault(pt_, []).append((hb, iv))
    # DAILY: centroids only — the pitch cloud is gone (2026-08-28, per
    # Wally, after cloud/alpha prototypes): one big labeled chip per type
    # reads instantly at feed size. Season social cards keep their faded
    # cloud (a different question: season shape consistency).
    # Label placement (rebuilt 2026-08-30, per Wally). The previous version
    # scored a label only against labels already placed, so it never saw the
    # DOTS: every real failure was a label running through a chip, not through
    # another label (Van Scoyoc FC into FF, Ribalta CH into SI, Lord ST into
    # SL). Two changes fix that class. Chips all exist before any label is
    # placed, so a label is scored against every chip, not just the drawn
    # ones. And the side is chosen by LEAST overlap rather than by first-clear,
    # so a label with both sides blocked still takes the better one.
    _pinv = mv.transData.inverted()
    _org = _pinv.transform((0.0, 0.0))

    def _pts(n):
        """n typographic points as (dx, dy) in this axes' data units."""
        p = _pinv.transform((n * fig.dpi / 72.0, n * fig.dpi / 72.0))
        return abs(p[0] - _org[0]), abs(p[1] - _org[1])

    def _ink_size(t, size, weight='bold', family='IBM Plex Sans'):
        """Rendered ink extents of a string, in data units."""
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        bb = TextPath((0, 0), t, prop=FontProperties(
            family=family, weight=weight, size=size)).get_extents()
        ux, uy = _pts(1.0)
        return (bb.x1 - bb.x0) * ux, (bb.y1 - bb.y0) * uy

    def _overlap(b, c):
        return (max(0.0, min(b[1], c[1]) - max(b[0], c[0]))
                * max(0.0, min(b[3], c[3]) - max(b[2], c[2])))

    _cents = [(pt_, sum(q[0] for q in pl) / len(pl),
               sum(q[1] for q in pl) / len(pl), len(pl))
              for pt_, pl in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
    # Disc area = K x the type's share of the plotted pitches (see
    # SOCIAL_BUBBLE_*), no count inside; the table discs carry the counts
    # (2026-09-16, per Wally). Marker area s is a squared diameter in
    # points, so the radius is sqrt(s)/2.
    _nmax = max((n_ for _p, _h, _v, n_ in _cents), default=1)
    _ntot = sum(n_ for _p, _h, _v, n_ in _cents) or 1

    # PROTOTYPE (2026-09-16): with the velo inside the disc the floor rises
    # to 200 pt^2 (14 pt across) so '93.0' fits at the smallest digit size.
    _s_min = 200.0 if config.get('velo_in_plot') else SOCIAL_BUBBLE_S_MIN

    def _disc_s(n_):
        return max(_s_min,
                   SOCIAL_BUBBLE_S30 * ((n_ / _ntot) / 0.30) ** SOCIAL_BUBBLE_EXP)

    _chip_boxes = []
    for _p, mh, mvv, n_ in _cents:
        _rx, _ry = _pts(0.5 * math.sqrt(_disc_s(n_)))
        _chip_boxes.append((mh - _rx, mh + _rx, mvv - _ry, mvv + _ry))

    # Arm-angle ray (2026-11-03, per Wally): one dotted line at the pitcher's average
    # arm angle, from the origin to the frame, on the arm side. One ray per type was
    # tried the same day: neighbors sit a median 1.4 deg apart, so they read as a bundle.
    # Hand comes from Throws, never from the sign of RelPosX. No arm angle (feed-only
    # games, a game before the backfill) draws no ray and no label.
    _aa_all = [v for v in (sf(p.get('ArmAngle')) for p in pitches) if v is not None]
    _aa_sign = -1.0 if (pitches[0].get('Throws') == 'L') else 1.0
    if _aa_all:
        _a = math.radians(sum(_aa_all) / len(_aa_all))
        # The ray stops at 20 in of horizontal break on the arm side (2026-11-06, per Wally),
        # short of the frame; a steep angle still leaves through the top, where the axes clip it.
        _c = math.cos(_a)
        _t = (_AA_RAY_HB / _c) if _c > 1e-6 else 2 * _lim
        mv.plot([0, _aa_sign * _t * _c], [0, _t * math.sin(_a)],
                color=TEXT_PRIMARY, lw=1.1, ls=(0, (1.0, 2.6)), alpha=0.75, zorder=2.2,
                solid_capstyle='round')

    # Average arm angle over every pitch on the card, in the top corner on the ray's side
    # (2026-11-03, per Wally). The ray crosses this spot at about 42-55 deg, so the text
    # takes the same cream halo as the pitch labels and the ray passes behind it.
    # Average extension sits on the line below it (2026-11-06, per Wally), over every pitch
    # on the card with a measured value; none measured drops the line.
    _ext_all = [v for v in (sf(p.get('Extension')) for p in pitches) if v is not None]
    _corner = []
    if _aa_all:
        _corner.append(f'ARM ANGLE {sum(_aa_all) / len(_aa_all):.1f}°')
    if _ext_all:
        _corner.append(f'EXTENSION {sum(_ext_all) / len(_ext_all):.1f} FT')
    if _corner:
        from matplotlib.patheffects import withStroke as _aa_stroke
        _cx = 0.015 if _aa_sign < 0 else 0.985
        _ckw = dict(transform=mv.transAxes, va='top', fontsize=9, fontweight='bold',
                    color=TEXT_PRIMARY, fontfamily='IBM Plex Sans', zorder=7)
        _halo = [_aa_stroke(linewidth=3.0, foreground=PLOT_PANEL)]
        for _i, _line in enumerate(_corner):
            _cy = 0.975 - 0.042 * _i
            if not _line.startswith('EXTENSION'):
                mv.text(_cx, _cy, _line, ha='left' if _aa_sign < 0 else 'right',
                        path_effects=_halo, **_ckw)
                continue
            # The extension NUMBER is drawn in its percentile colour, higher is better
            # (2026-11-06, per Wally: the number itself, no chip), ranked against the
            # season extensions of the Savant percentile pool. The deeper ring shade of
            # the scale keeps a mid-pool value legible on the plot panel. Label, number
            # and unit are three texts, placed from each one's measured width.
            _ev = sum(_ext_all) / len(_ext_all)
            _vc = _percentile_color(_rank_in_mlb_pool(_ev, _social_ext_pool()))[1]
            _parts = [('EXTENSION ', TEXT_PRIMARY), (f'{_ev:.1f}', _vc), (' FT', TEXT_PRIMARY)]
            _rend = fig.canvas.get_renderer()
            _inv = mv.transAxes.inverted()
            _kw = dict(_ckw); _kw.pop('color')
            if _aa_sign < 0:
                _x = _cx
                for _t, _col in _parts:
                    _o = mv.text(_x, _cy, _t, ha='left', color=_col, path_effects=_halo, **_kw)
                    _x = _inv.transform(_o.get_window_extent(_rend))[1][0]
            else:
                _x = _cx
                for _t, _col in reversed(_parts):
                    _o = mv.text(_x, _cy, _t, ha='right', color=_col, path_effects=_halo, **_kw)
                    _x = _inv.transform(_o.get_window_extent(_rend))[0][0]

    # Expected movement (2026-11-03, per Wally): a small dotted ring at the
    # model expectation (pipeline/xmove.py), joined to the actual disc by a
    # dotted line. Mean of the per-pitch expectations, the site's rule. A type
    # with no model or input gets no ring. Two bases since 2026-11-19, chosen
    # by xmove_basis: 'hitter' (default since 2026-11-20: slot, extension,
    # velocity per pitch type) or 'physics' (the pitch itself, no pitch type read).
    from pipeline.xmove import score_all, score_physics_all
    _x_acc = {}
    _x_rows = [dict(p) for p in pitches]   # the scorers write onto each dict
    for p in _x_rows:                      # never read a score a cache carried in
        for _k in ('_xivb', '_xhb', '_xivbP', '_xhbP'):
            p.pop(_k, None)
    _x_basis = config.get('xmove_basis') or 'hitter'
    if _x_basis == 'physics' and not (config.get('social_xmove_physics') or {}).get('variants'):
        print("  Expected movement: no physics model on disk, the rings show the HITTER basis")
        _x_basis = 'hitter'
    if _x_basis == 'physics':
        score_physics_all(config['social_xmove_physics'], _x_rows)
        _xk_i, _xk_h = '_xivbP', '_xhbP'
    else:
        score_all(config.get('social_xmove') or {}, _x_rows)
        _xk_i, _xk_h = '_xivb', '_xhb'
    print(f"  Expected movement basis: {_x_basis}")
    for p in _x_rows:
        if p.get(_xk_i) is not None:
            _x_acc.setdefault(p.get('Pitch Type'), []).append((p[_xk_h], p[_xk_i]))
    _expected = {k: (sum(q[0] for q in v) / len(v), sum(q[1] for q in v) / len(v))
                 for k, v in _x_acc.items()}
    _RING_S = 62.0     # pt^2 (about 8 pt across), a display convention
    for _p, (_ex, _ey) in sorted(_expected.items()):
        _lb = (config.get('pitch_lb') or {}).get(_p) or {}
        print(f"  Expected {_p}: xHB {_ex:.1f}  xIVB {_ey:.1f}  (n {len(_x_acc[_p])} of "
              f"{len(groups.get(_p, []))})")
    for _p, mh, mvv, n_ in _cents:
        if _p not in _expected:
            continue
        _ex, _ey = _expected[_p]
        col = PITCH_COLORS.get(_p, '#777')
        _rx, _ry = _pts(0.5 * math.sqrt(_RING_S))
        _chip_boxes.append((_ex - _rx, _ex + _rx, _ey - _ry, _ey + _ry))
        mv.plot([_ex, mh], [_ey, mvv], color=col, lw=1.3, ls=(0, (1.2, 1.6)),
                zorder=3.5, solid_capstyle='round')
        # A ring wholly inside its own disc would vanish in the same color, so
        # it flips to the card color and sits on top: the pitch is as expected.
        _dpt = math.hypot((_ex - mh) / _pts(1.0)[0], (_ey - mvv) / _pts(1.0)[1])
        _inside = _dpt < 0.5 * (math.sqrt(_disc_s(n_)) - math.sqrt(_RING_S))
        mv.scatter([_ex], [_ey], s=_RING_S, facecolors=col if _inside else BG,
                   edgecolors=BG if _inside else col, linewidths=1.5,
                   linestyles=[(0, (1.6, 1.1))],
                   zorder=(5.5 + (_nmax - n_) * 1e-4) if _inside else 4)

    for pt_, mh, mvv, n_ in _cents:
        # Every thrown type gets a centroid + velo label (2026-08-28, per
        # Wally) — a 1-pitch type's centroid is the pitch itself.
        col = PITCH_COLORS.get(pt_, '#777')
        # The SMALLER disc stacks on top, so a same-spot pair still shows
        # both: the small disc reads as a dot inside the big one (Lyon
        # SI/CH 2026-08-28, Yean SI/CH 2026-09-15). The discs keep their
        # true positions, because two pitches with the same movement IS
        # the finding.
        mv.scatter([mh], [mvv], s=_disc_s(n_), color=col,
                   edgecolors=BG, linewidths=1.8,
                   zorder=5 + (_nmax - n_) * 1e-4)
        if config.get('velo_in_plot') and velo_by_type.get(pt_) is not None:
            # Digits scale with the disc: ~0.33 x diameter, 5.2-7.5 pt.
            _dia = math.sqrt(_disc_s(n_))
            ink_txt(mh, mvv, f"{velo_by_type[pt_]:.1f}",
                    min(7.5, max(5.2, 0.33 * _dia)), '#ffffff',
                    zorder=5.5 + (_nmax - n_) * 1e-4, ax_=mv)

    # One Stuff+ per pitch, the mean of its atoms over all pitches: a number that moves with
    # the batter's hand read as confusing (2026-11-05, per Wally).
    _sp_place = config.get('stuff_place') == 'strip'
    _sp_total = {}
    if _sp_place:
        for pt_ in groups:
            _s = [v for v in (_atom_of(p, 'Stuff+', 'stuff') for p in pitches
                              if p.get('Pitch Type') == pt_) if v is not None]
            _sp_total[pt_] = sum(_s) / len(_s) if _s else None
    _placed = []             # label boxes already committed, in data units
    for _ci, (pt_, mh, mvv, n_) in enumerate(_cents):
        col = PITCH_COLORS.get(pt_, '#777')
        # Velo on the centroid label for every card type now that season and
        # range share the daily layout (2026-09-01, per Wally).
        _vt = velo_by_type.get(pt_)
        # PROTOTYPE (2026-09-16): velo_in_plot prints the velo inside the
        # plot disc and leaves the label as the type only.
        _vip = bool(config.get('velo_in_plot'))
        _lab = pt_ if _vip else (f"{pt_} {_vt:.1f}" if _vt is not None else pt_)
        # The stacked vs-season velo delta ('(+1.4)' under the velo, added
        # 2026-09-05) is gone per Wally 2026-09-10: one line, the day's
        # average only. The merged season baseline (season_pitch_lb) still
        # feeds the full card's dashed velo lines.
        _lw, _lh = _ink_size(_lab, 10.5)
        # U/D slots clear the chip by radius + gap + half the label block.
        _r_pt = 0.5 * math.sqrt(_disc_s(n_))
        _offy_pt = _r_pt + 4.0 + 0.5 * (_lh / _pts(1.0)[1])
        # R/L slots offset from the disc's own edge.
        _offx_pt = _r_pt + SOCIAL_BUBBLE_SIDE_GAP_PT
        _offx, _offy = _pts(_offx_pt)[0], _pts(_offy_pt)[1]
        _others = ([b for _j, b in enumerate(_chip_boxes) if _j != _ci]
                   + _placed)

        # Four candidate slots (2026-09-05, per Wally: read-side first).
        # R = label to the RIGHT of the chip, the reading side, and the
        # default everywhere; the old rule defaulted any chip past 0.68*lim
        # to the left side even when the right one fit (Cruz SI, Sinclair
        # SI). L is the fallback when R runs off the frame or through a
        # chip. U/D only win when BOTH sides are blocked (a same-spot pair
        # with neighbours, Lyon SI/CH), so the row-of-labels look holds.
        def _box(side):
            if side == 'R':
                return (mh + _offx, mh + _offx + _lw, mvv - 0.5 * _lh, mvv + 0.5 * _lh)
            if side == 'L':
                return (mh - _offx - _lw, mh - _offx, mvv - 0.5 * _lh, mvv + 0.5 * _lh)
            _yc = mvv + _offy if side == 'U' else mvv - _offy
            return (mh - 0.5 * _lw, mh + 0.5 * _lw, _yc - 0.5 * _lh, _yc + 0.5 * _lh)

        # Labels keep a gap from every chip and label, not just no overlap:
        # two boxes the maths put edge to edge render touching (Yean
        # 2026-09-09: 'FC 90.0' ran into 'CH 88.7'). 4 pt is a display
        # convention, about the width of one glyph's side bearing pair.
        _gx, _gy = _pts(SOCIAL_LABEL_GAP_PT)

        def _score(box):
            # Running off the frame is worse than any overlap inside it.
            # Both axes: a U/D slot near the top or bottom edge can leave
            # the frame just as a R/L slot can at the sides.
            out = (max(0.0, (-_lim + 0.4) - box[0])
                   + max(0.0, box[1] - (_lim - 0.4))
                   + max(0.0, (-_lim + 0.4) - box[2])
                   + max(0.0, box[3] - (_lim - 0.4)))
            pad = (box[0] - _gx, box[1] + _gx, box[2] - _gy, box[3] + _gy)
            return sum(_overlap(pad, c) for c in _others) + 1000.0 * out

        _ANN = {'R': ((_offx_pt, 0), 'left', 'center'), 'L': ((-_offx_pt, 0), 'right', 'center'),
                'U': ((0, _offy_pt), 'center', 'center'),
                'D': ((0, -_offy_pt), 'center', 'center')}
        _cand = [(_score(_box(s)), _k, s) for _k, s in enumerate('RLUD')]
        _cand.sort()
        _side = _cand[0][2]
        _placed.append(_box(_side))
        _xy, _ha, _va = _ANN[_side]
        mv.annotate(_lab, (mh, mvv), xytext=_xy,
                    textcoords='offset points', fontsize=10.5, fontweight='bold',
                    color=col, ha=_ha, va=_va,
                    fontfamily='IBM Plex Sans',
                    path_effects=[__import__('matplotlib.patheffects', fromlist=['withStroke'])
                                  .withStroke(linewidth=2.5, foreground=BG)], zorder=6)
    # PROTO2: PITCH MOVEMENT title removed — the axis labels already say it

    # per-pitch-type table (prototype, Driveline-style chips on our palette)
    if _tbl:
        # Daily cards estimate the two Savant supplement columns xRV needs
        # when a pitch lacks them (pre-backfill game); season cards never
        # estimate, they sum what the sheet carries, the leaderboard's own
        # rule. The count of estimated pitches drives the footer marker.
        _xrv_est = not is_season

        def _row_stats(pl, label):
            """One table row from a pitch list. The TOTAL row calls this on
            the whole outing, so every rate is recomputed over all pitches,
            never averaged across the per-type rows."""
            sw = [p for p in pl if is_swing(p)]
            wh = sum(1 for p in sw if p.get('Description') in WHIFF_DESCRIPTIONS)
            cs = sum(1 for p in pl if p.get('Description') == 'Called Strike')
            izv = [1 if r2 else 0 for r2 in
                   (compute_iz(p) for p in pl) if r2 is not None]
            s_at = [v for v in (_atom_of(p, 'Stuff+', 'stuff')
                                for p in pl) if v is not None]
            l_at = [v for v in (_atom_of(p, 'Loc+', 'loc')
                                for p in pl) if v is not None]
            xrv, n_est = _social_xrv(pl, estimate=_xrv_est)
            rv = _social_rv(pl, estimate=_xrv_est)
            return {
                'pt': label, 'n': len(pl), 'sw': len(sw),
                'whiff': (wh / len(sw)) if sw else None,
                'zone': (sum(izv) / len(izv)) if izv else None,
                'strike': sum(1 for p in pl if p.get('Description') in STRIKE_DESC) / len(pl),
                'csw': (wh + cs) / len(pl),
                'stuff': sum(s_at) / len(s_at) if s_at else None,
                'loc': sum(l_at) / len(l_at) if l_at else None,
                # Full precision here; the display rounds. xRV is runs
                # saved over the row (pitcher-positive); xRV/100 is the
                # leaderboard's rate, xRunValue over ALL pitches in the
                # row x 100 (a pitch with no run-value source still counts
                # in the denominator, as in process_data).
                'xrv': xrv,
                'xrv100': (xrv / len(pl) * 100) if xrv is not None else None,
                'xrv_est': n_est,
                # Actual RV, same denominator rule.
                'rv': rv,
                'rv100': (rv / len(pl) * 100) if rv is not None else None,
                'xwobacon': compute_expected_stats(pl, None).get('xwOBAcon'),
                'bip': sum(1 for p in pl if p.get('Description') == 'In Play'),
            }

        def _stats(plist):
            by = {}
            for p in plist:
                pt_ = p.get('Pitch Type')
                if pt_:
                    by.setdefault(pt_, []).append(p)
            return [_row_stats(pl, pt_) for pt_, pl
                    in sorted(by.items(), key=lambda kv: -len(kv[1]))]

        # Numerals right-align on their column edge ('r'); chips center ('c').
        # Split drops Velo/IVB/HB — the plot carries shape and the centroid
        # labels carry velo (per Wally 2026-08-28).
        # '#' dropped (derivable from Usage x the section total) and the
        # spread tightened, per Wally 2026-08-28.
        # Columns (2026-08-28 feedback round, per Wally): Whiff% kept over
        # CSW% (redundant pair on a one-game sample), Zone% added by the
        # outing-grain reliability screen — split-half r at the (outing,
        # pitch type) grain: Whiff% .242, Zone% .183 (defined on every
        # pitch, r .35 with the Loc+ atoms so not a restatement), CSW%
        # .048 = the least reliable candidate measured.
        # Strike% replaced Zone% on 2026-11-03, per Wally: within pitch type and
        # hands it beats Zone% on next-season RV/100 (.13 against .04, 4/4 pairs) and
        # on whole-pitcher next-season BB% (-.48 against -.35, 3/4), where Zone% is
        # steadier (scripts/research/cards/social_table_columns.py).
        # Run value after Whiff% (2026-09-10, per Wally): runs on the daily
        # card, per 100 on the season card. xRV chosen over RV, RV/100 and xwOBAcon
        # on the 2026 cache: at the outing x type grain xRV is defined on
        # every pitch where xwOBAcon has <= 2 BIP in 44% of cells, and RV
        # is xRV plus luck on 2-4 balls (r .70, gap SD .71 = xRV SD .70);
        # at the season x hand x type grain xRV/100 splits .22/.32 against
        # .06/.14 for RV/100 and .07/.13 for xwOBAcon, and predicts
        # other-half runs best (r .11/.17). xwOBAcon's extra term entered
        # with the WRONG sign (a shrink of xRV's contact branch, not new
        # information), so it is not a column.
        # The three numerals moved left to make the slot; chips unchanged.
        _xrv_lab = 'xRV' if _xrv_est else 'xRV/100'
        _rv_lab = 'RV' if _xrv_est else 'RV/100'
        _xrv_key = 'xrv' if _xrv_est else 'xrv100'
        _rv_key = 'rv' if _xrv_est else 'rv100'
        # RV then xRV on the DAILY card (2026-09-16, per Wally): one outing's
        # story is the gap between what happened (RV, the sheet's RunExp
        # summed, the leaderboard's runValue rule) and what the contact
        # earned (xRV); either column alone hides it, and at this grain both
        # are description, not skill (split-half r .012). The SEASON card
        # keeps xRV/100 alone, the measured pick above. social_rv forces a
        # slot set on either card. 'both' closes the numeral spacing from
        # 0.115 to 0.0925 for the fifth slot; the chips do not move.
        # xwOBAcon replaced xRV/100 on the SEASON card from 2026-11-03 to 2026-11-23 (a
        # readability call). xRV/100 is back, per Wally: on 2021-2025 it repeats year to year
        # at .23-.48 by pitch type against .04-.30 for xwOBAcon, and adds more beyond Strike%
        # and Whiff% for every type (scripts/research/cards/pitch_type_metric_importance.py).
        _srv = config.get('social_rv') or ('xrv' if is_season else 'both')
        if _srv == 'both':
            _num_cols = [('USAGE', 0.310, 'r', 'usepct'),
                         ('STRIKE%', 0.4025, 'r', 'strike'),
                         ('WHIFF%', 0.495, 'r', 'whiff'),
                         (_rv_lab, 0.5875, 'r', _rv_key),
                         (_xrv_lab, 0.680, 'r', _xrv_key)]
        else:
            _rv_col = {'rv': (_rv_lab, 0.680, 'r', _rv_key),
                       'xwobacon': ('xwOBAcon', 0.680, 'r', 'xwobacon')
                       }.get(_srv, (_xrv_lab, 0.680, 'r', _xrv_key))
            _num_cols = [('USAGE', 0.335, 'r', 'usepct'),
                         ('STRIKE%', 0.450, 'r', 'strike'),
                         ('WHIFF%', 0.565, 'r', 'whiff'),
                         _rv_col]
        # A column with no value on any row leaves the table, as on an AFL card.
        if _srv == 'xwobacon' and compute_expected_stats(pitches, None).get('xwOBAcon') is None:
            _num_cols = [('USAGE', 0.370, 'r', 'usepct'),
                         ('STRIKE%', 0.510, 'r', 'strike'),
                         ('WHIFF%', 0.650, 'r', 'whiff')]
        if _sp_place:
            # The Stuff+ column leaves both tables; the numerals spread into its slot.
            _xs = [0.355 + i * (0.775 - 0.355) / max(len(_num_cols) - 1, 1)
                   for i in range(len(_num_cols))]
            _num_cols = [(c_[0], x_, c_[2], c_[3]) for c_, x_ in zip(_num_cols, _xs)]
        SPLIT_COLS = _num_cols + ([] if _sp_place else [('STUFF+', 0.775, 'c', 'stuff')]) + [
                                  # LOC+ chips: optical overshoot past the
                                  # spine (see tile_row) — flat face flush
                                  # at the right margin.
                                  ('LOC+', 0.9018, 'c', 'loc')]
        # Pitches the estimate has to fill on this card (0 once the backfill
        # has run). Logged only: the card carries no marker (the 'xRV*'
        # header and its footer line were rendered and removed the same
        # day, 2026-09-10, per Wally), so the log is the one record that a
        # card was built before the backfill.
        _xrv_est_n = _xrv_fill_estimates(pitches)[1] if _xrv_est else 0
        if _xrv_est_n:
            print(f"  xRV: {_xrv_est_n} of {len(pitches)} pitches estimated "
                  f"from feed columns (Savant backfill pending)")

        def _header(hy, cols):
            for lab, cx, al, _k in cols:
                txt(cx, hy, lab, 9.2, TEXT_PRIMARY, 'black',
                    ha='right' if al == 'r' else 'center')

        def _tint_cell(cx, ry, rh, r_, k, bats, label, fs, pool=None, invert=False, pctl=None):
            # Percentile tint behind Strike% and Whiff%, season card only, inside the
            # pitcher's own type and hands. Lighter than the grade chips so those stay
            # the main read. A cell under its gate gets no tint and is not in the pool.
            if pool is None:
                pool = (_social_tint_pools().get((pitches[0].get('Throws'), bats, r_['pt'])) or {}).get(k)
            _open = (r_['bip'] >= XWC_COLOR_MIN_BIP if k == 'xwobacon'
                     else r_['n'] >= SOCIAL_XRV_MIN_PITCHES if k == 'xrv100'
                     else r_['n'] >= SOCIAL_STRIKE_MIN_PITCHES if k == 'strike'
                     else r_['sw'] >= SOCIAL_WHIFF_MIN_SWINGS)
            # pctl: a percentile the caller computed itself (xRV/100); no pool is ranked then.
            if (pctl is None and not pool) or not _open or r_.get(k) is None:
                return
            fc = _percentile_color(_rank_in_mlb_pool(r_[k], pool, invert=invert) if pctl is None else pctl)[0]
            from matplotlib.colors import to_rgb
            bg = to_rgb(BG)
            fc = tuple(0.55 * fc[i] + 0.45 * bg[i] for i in range(3))
            # The tint hugs the text, so '5%' has no empty colored digit slot
            # (2026-11-03, per Wally). 0.006 is the side padding, a display convention.
            _t = ax.text(cx, ry, label, fontsize=fs, fontweight='500', fontfamily='IBM Plex Sans', ha='right')
            _tw = _t.get_window_extent(fig.canvas.get_renderer()).width / (fig.get_figwidth() * fig.dpi)
            _t.remove()
            rrect(cx - _tw - 0.006, ry - 0.5 * rh + 0.004, _tw + 0.012, rh - 0.008, fc,
                  ec='none', lw=0, r=0.006)

        def _faded_right(cx, ry, label, fs):
            # An unqualified Strike% or Whiff%: the same faded slant as a Loc+ chip under its
            # gate, right-aligned on the column edge (2026-11-05, per Wally).
            _t = ax.text(cx, ry, label, fontsize=fs, fontweight='500', fontfamily='IBM Plex Sans', ha='right')
            _tw = _t.get_window_extent(fig.canvas.get_renderer()).width / (fig.get_figwidth() * fig.dpi)
            _t.remove()
            ink_txt(cx - 0.5 * _tw, ry, label, fs, '#7F786B', weight='500', skew=12.0)

        def _table(y, title, plist, rh, fs, cols, header=True, total=False, bats=None):
            # The title shares its row with the column headers (first
            # section) and every line — header row, data rows, the second
            # section's title — sits on ONE uniform rh rhythm, so the
            # header row is exactly as far from its first data row as the
            # VS LHH title is from the rows around it (2026-08-28, per
            # Wally).
            rows = _stats(plist)
            nsub = sum(r['n'] for r in rows) or 1
            # A season row under 1% usage is noise (Gore: 100% strikes, .901 xwOBAcon on 2
            # balls). The plot still shows the type (2026-11-03, per Wally).
            if is_season:
                rows = [r for r in rows if r['n'] / nsub >= 0.01]
            # The shown rows' usage adds to 100 (usage_pcts). On a season card the
            # base is the shown rows, so a dropped sub-1% type cannot leave 99%.
            _upct = usage_pcts({r['pt']: r['n'] for r in rows}, 0)
            if title:
                txt(_rail - _ink_left_pad(fig, title, 10.5, 'black'),
                    y, title, 10.5, TEXT_PRIMARY, 'black', ha='left')
            if header:
                _header(y, cols)
            ry = y

            def _draw(ry, r_, is_total=False):
                col = PITCH_COLORS.get(r_['pt'], '#777')
                # Snap the count chip to a whole device pixel. The row rhythm
                # (rh) is not a whole number of pixels, so consecutive chips
                # otherwise land alternately on pixel centers and pixel
                # boundaries: the disc renders subpixel-accurate but Agg snaps
                # glyph origins to integers, so the numeral drifts a half pixel
                # one way on odd rows and the other way on even rows. Every
                # chip measures centered on its own, and the STACK still reads
                # ragged. Snapping the pair to the same grid on every row makes
                # all of them rasterize identically.
                _cy = round(ry * 10.0 * fig.dpi) / (10.0 * fig.dpi)
                _cx = round((L + 0.010) * fig.get_figwidth() * fig.dpi) / (
                    fig.get_figwidth() * fig.dpi)
                if is_total:
                    # The outing line (2026-09-13, per Wally): no disc, no
                    # word, no 100% usage, no grade chips (the tiles carry
                    # Stuff+/Loc+), and no pitch count either — the header
                    # already says "N pitches" (same day, per Wally).
                    pass
                else:
                    # With the strip the disc follows the row, so a dense table does not
                    # stack touching discs. 0.88 is a display convention.
                    _ds = (min(215.0, (0.88 * rh * 10.0 * 72.0) ** 2)
                           if _sp_place else 215)
                    ax.scatter([_cx], [_cy], s=_ds, color=col, edgecolors='none',
                               transform=ax.transAxes, zorder=4)
                    # Season/range discs are a pure colour swatch: a 3-digit
                    # count measures 22.0px against a 22.0px usable chord, and
                    # 4 digits (season highs reach 1442) overflow the disc.
                    if not is_season:
                        ink_txt(_cx, _cy, str(r_['n']), 6.8, '#ffffff')
                    txt(L + 0.032, ry, PITCH_NAMES.get(r_['pt'], r_['pt']).upper(),
                        fs, TEXT_PRIMARY, 'bold', ha='left')
                for lab, cx, al, k in cols:
                    if is_total and k in ('usepct', 'stuff', 'loc'):
                        continue
                    if k in ('stuff', 'loc'):
                        # Tinted grade chips — no sample-size gate (2026-08-28,
                        # per Wally): every cell colors from its value.
                        g = r_[k]
                        fc = gtint(g, k, r_['pt'])
                        # A season Loc+ under its gate draws an open chip, not the
                        # beige fill, which reads as a league-average grade.
                        _gated = k == 'loc' and is_season and r_['n'] < SOCIAL_LOC_MIN_PITCHES
                        # Faded and slanted, so an unqualified grade does not read as a blank
                        # or a league-average cell (2026-11-05, per Wally).
                        _gec, _gink = SUBTLE_BORDER, None
                        # A season per-hand Loc+ chip at its gate takes the evidence tint.
                        _lep = None
                        if k == 'loc' and is_season and bats and not _gated and g is not None:
                            _lep = _evid_pctl(g, r_['n'], _social_loc_pools().get(
                                (pitches[0].get('Throws'), bats, r_['pt'])), SOCIAL_LOC_SHRINK_K)
                            if _lep is not None:
                                fc = _percentile_color(_lep)[0]
                        if _gated:
                            fc, _gink = BG, '#7F786B'
                        # Chip HEIGHT already tracks the row, so on a dense
                        # arsenal the fixed 0.092 width stretched the chip to
                        # 5.1:1 as rendered (Lugo, 20 lines). Cap it and let the
                        # width give way (2026-09-01, per Wally). Deliberately a
                        # cap, not a proportional scale: a sparse card renders
                        # 2.3:1, so every table at or under 14 lines is
                        # BYTE-IDENTICAL (verified on Gallen) and only 7+
                        # pitch-type arsenals move. Lugo lands at 3.1:1.
                        _ch = rh - 0.006
                        _cw = min(0.092, CHIP_MAX_ASPECT * _ch
                                  * 10.0 / fig.get_figwidth())
                        rrect(cx - 0.5 * _cw, ry - 0.5 * rh + 0.003, _cw,
                              _ch, fc, ec=_gec, r=0.010)
                        # White ink on tinted chips; a valueless beige chip
                        # keeps dark ink (2026-08-28, per Wally).
                        _ink = _gink or (TEXT_PRIMARY if g is None else _ink_on(fc))
                        if _gated and g is not None:
                            ink_txt(cx, ry, f'{half_up(g)}', fs, _ink, family='Bitter', skew=12.0)
                            continue
                        txt(cx, ry, '—' if g is None else f'{half_up(g)}', fs,
                            _ink, 'black', family='Bitter')
                        continue
                    if k is None:
                        v, c_ = str(r_['n']), TEXT_PRIMARY
                    elif k == 'usepct':
                        # A thrown type is never 0% (2026-11-03, per Wally).
                        _u = _upct.get(r_['pt'], 0.0)
                        v, c_ = ('< 1%' if _u == 0 else '%.0f%%' % _u), TEXT_PRIMARY
                    elif k == 'csw':
                        v = '%.0f%%' % (r_['csw'] * 100)
                        c_ = TEXT_PRIMARY
                    elif k == 'strike':
                        v = '%.0f%%' % (r_['strike'] * 100)
                        if is_season and bats and not is_total:
                            if r_['n'] < SOCIAL_STRIKE_MIN_PITCHES:
                                _faded_right(cx, ry, v, fs)
                                continue
                            _ep = _evid_pctl(r_['strike'], r_['n'], (_social_tint_pools().get(
                                (pitches[0].get('Throws'), bats, r_['pt'])) or {}).get('strike_g'), SOCIAL_STRIKE_SHRINK_K)
                            if _ep is not None:
                                _tint_cell(cx, ry, rh, r_, 'strike', bats, v, fs, pctl=_ep)
                        c_ = TEXT_PRIMARY
                    elif k == 'whiff':
                        # No small-sample fade (2026-08-28, per Wally).
                        v = ('—' if r_['whiff'] is None
                             else '%.0f%%' % (r_['whiff'] * 100))
                        if is_season and bats and not is_total:
                            if r_['whiff'] is not None and r_['sw'] < SOCIAL_WHIFF_MIN_SWINGS:
                                _faded_right(cx, ry, v, fs)
                                continue
                            _ep = _evid_pctl(r_['whiff'], r_['sw'], (_social_tint_pools().get(
                                (pitches[0].get('Throws'), bats, r_['pt'])) or {}).get('whiff_g'), SOCIAL_WHIFF_SHRINK_K)
                            if _ep is not None:
                                _tint_cell(cx, ry, rh, r_, 'whiff', bats, v, fs, pctl=_ep)
                        c_ = TEXT_PRIMARY
                    elif k == 'xwobacon':
                        # Three-decimal rate: no leading zero (display rule).
                        v = ('—' if r_[k] is None
                             else ('%.3f' % r_[k]).replace('0.', '.', 1) if r_[k] < 1
                             else '%.3f' % r_[k])
                        if is_season and bats and r_[k] is not None:
                            if r_['bip'] < XWC_COLOR_MIN_BIP:
                                _faded_right(cx, ry, v, fs)
                                continue
                            _xp = _social_xwc_pools().get((pitches[0].get('Throws'), bats, r_['pt']))
                            if _xp:
                                _tint_cell(cx, ry, rh, r_, k, bats, v, fs, pool=_xp, invert=True)
                        c_ = TEXT_PRIMARY
                    else:
                        # One decimal, no leading '+' (display rule); the
                        # +0.0 turns a rounded '-0.0' into '0.0'.
                        v = ('—' if r_[k] is None
                             else '%.1f' % (round(r_[k], 1) + 0.0))
                        # Season xRV/100: the number is the cell's own; the tint is the shrunk
                        # value's place on the real spread of its group (_xrv_tint_pctl), higher =
                        # better for the pitcher. Under the gate the number fades.
                        if k == 'xrv100' and is_season and bats and not is_total and r_[k] is not None:
                            if r_['n'] < SOCIAL_XRV_MIN_PITCHES:
                                _faded_right(cx, ry, v, fs)
                                continue
                            _xp = _social_xrv_pools().get((pitches[0].get('Throws'), bats, r_['pt']))
                            _tp = _xrv_tint_pctl(r_[k], r_['n'], _xp)
                            if _tp is not None:
                                _tint_cell(cx, ry, rh, r_, k, bats, v, fs, pctl=_tp)
                        c_ = TEXT_PRIMARY
                    txt(cx, ry, v, fs, c_, '500',
                        ha='right' if al == 'r' else 'center')

            for r_ in rows:
                ry -= rh
                _draw(ry, r_)
            if total:
                # TOTAL row (2026-09-10, per Wally): every rate recomputed
                # over the whole outing, never a mean of the per-type rows.
                # Same rule style and bias as the inter-section rule.
                _ly = ry - rh * 0.58
                ax.plot([L, R], [_ly, _ly], color=SUBTLE_BORDER, lw=1.1,
                        transform=ax.transAxes, zorder=2, solid_capstyle='butt')
                ry -= rh
                _draw(ry, _row_stats(plist, 'TOTAL'), is_total=True)
            return ry - rh * 0.6

        if _spl:
            if is_season:
                lhh = [p for p in pitches if p.get('Bats') == 'L']
                rhh = [p for p in pitches if p.get('Bats') == 'R']
                # A hand the pitcher never faced renders NOTHING — no title,
                # no empty table (2026-08-28, per Wally).
                sections = [s for s in sorted([('VS LHH', lhh), ('VS RHH', rhh)],
                                              key=lambda kv: -len(kv[1])) if s[1]]
                _total = False
            else:
                # DAILY: one pooled table, both hands, plus a TOTAL row
                # (2026-09-10, per Wally). One outing's per-hand cells were
                # too thin to read (57% of them had 0-1 balls in play).
                sections = [('', pitches)]
                _total = True
            # Rows and font fill the space below the plot exactly: the
            # budget runs from the tables' top (0.398) to the footer
            # clearance (0.040), minus fixed title/header/gap overheads;
            # rh solves for the combined row count, and the font scales
            # with the row (~60% of row height, capped). A huge combined
            # arsenal shrinks; a two-pitch reliever gets the max size.
            def _rows_of(pl_):
                by_ = Counter(p.get('Pitch Type') for p in pl_ if p.get('Pitch Type'))
                n_ = sum(by_.values()) or 1
                return sum(1 for c_ in by_.values() if not is_season or c_ / n_ >= 0.01)
            _nrows = sum(_rows_of(pl_) for _nm2, pl_ in sections)
            # Uniform rhythm: (nrows + one title row per section + the total
            # row) lines, last line's baseline stays >= 0.040 above the footer.
            # The header row and the rule hang a fixed distance under the
            # plot, so the DAILY card (plot bottom 0.3815, sized for seven
            # types) and the SEASON card (0.4355) share one stack. On daily
            # the row height is the fixed SOCIAL_ROW_H for every arsenal up
            # to seven types and only an 8-9 type outing shrinks; on season
            # the two hand sections shrink as before.
            _nlines = _nrows + len(sections) + (1 if _total else 0)
            yb, hdr = mv_bot - SOCIAL_XLABEL_STACK, True
            if _sp_place:
                # One line under the x-label rule: STUFF+, then disc + chip per pitch by usage.
                _st_y = yb + 0.010   # no rule above the strip, so it sits closer to the x-label
                txt(_rail - _ink_left_pad(fig, 'STUFF+', 10.5, 'black'), _st_y, 'STUFF+',
                    10.5, TEXT_PRIMARY, 'black', ha='left')
                # Display conventions: colored code then chip, 11 pt for a phone (the plot's
                # label style), chip 0.021 tall, last chip flush at the right margin.
                _st_x0, _st_x1 = L + 0.105, R
                _st_h, _st_fs, _st_code = 0.021, 11.0, 0.034
                _st_n = max(len(_cents), 1)
                _st_cw = min(0.054, (_st_x1 - _st_x0) / _st_n - _st_code - 0.008)
                _st_cell = _st_code + _st_cw
                _st_step = min(0.150, (_st_x1 - _st_x0 - _st_cell) / max(_st_n - 1, 1))
                # Captions (season card): nVAA under FF and SI, a standout note under a type
                # in SOCIAL_NOTE_RULES, each centred under its own code and chip.
                _cap_drop = 0.0245   # caption baseline under the chip row, a display convention
                for _i, (pt_, _h, _v, _n) in enumerate(_cents):
                    _x = _st_x0 + _i * _st_step
                    txt(_x, _st_y, pt_, _st_fs, PITCH_COLORS.get(pt_, '#777'), 'bold', ha='left')
                    _g = _sp_total.get(pt_)
                    _fc = gtint(_g, 'stuff', pt_)
                    _cx = _x + _st_code + 0.5 * _st_cw
                    rrect(_cx - 0.5 * _st_cw, _st_y - 0.5 * _st_h, _st_cw, _st_h, _fc, r=0.007)
                    txt(_cx, _st_y, '—' if _g is None else f'{half_up(_g)}', _st_fs,
                        _ink_on(_fc), 'black', family='Bitter')
                    if pt_ in _caps:
                        _lab, _val, _good = _caps[pt_]
                        # Value colour: slate to brick by the percentile (high = good), neutral
                        # ink in the middle; the label stays muted. Display conventions.
                        _vc = (TEXT_PRIMARY if _good is None or 35 <= _good <= 65
                               else '#a83628' if _good > 65 else '#567698')
                        # Label, value, percentile (high = good, as on the site), centred as one
                        # run under the pitch's code and chip: each piece is measured, then placed.
                        _parts = [(_lab, 7.6, TEXT_MUTED, 'semibold'), (_val, 8.4, _vc, 'bold')]
                        if _good is not None:
                            _pn = int(max(1, min(100, half_up(_good))))
                            _sfx = 'th' if 10 <= _pn % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(_pn % 10, 'th')
                            # 'pctl' needs the full step between chips. Six or more pitch types
                            # narrow the step, and then every caption of the card drops the word.
                            _parts.append((f'{_pn}{_sfx}' + ('' if _st_step < 0.1495 else ' pctl'),
                                           7.2, TEXT_MUTED, 'medium'))
                        _objs = [ax.text(0, _st_y - _cap_drop - 0.0035, t_, fontsize=s_, color=c_, fontweight=w_,
                                         fontfamily='IBM Plex Sans', ha='left', va='baseline')
                                 for t_, s_, c_, w_ in _parts]
                        _rd, _iv = fig.canvas.get_renderer(), ax.transData.inverted()
                        _ws = [(lambda b_: _iv.transform((b_.x1, 0))[0] - _iv.transform((b_.x0, 0))[0])(
                                   o_.get_window_extent(_rd)) for o_ in _objs]
                        _gap = 0.006
                        _cx0 = _x + 0.5 * _st_cell - 0.5 * (sum(_ws) + _gap * (len(_ws) - 1))
                        for o_, w_ in zip(_objs, _ws):
                            o_.set_x(_cx0)
                            _cx0 += w_ + _gap
                yb = _st_y - 0.036 - _cap_h
            rh_ = _fit_rh or min(SOCIAL_ROW_H, (yb - 0.040) / max(_nlines - 1, 1))
            if _sp_place:
                # Same rule as the one between the two hand sections, centered between the
                # STUFF+ text and the first section title (2026-11-05, per Wally).
                _ly = 0.5 * (_st_y - (_cap_drop if _caps else 0.0) + yb)
                ax.plot([L, R], [_ly, _ly], color=SUBTLE_BORDER, lw=1.1,
                        transform=ax.transAxes, zorder=2, solid_capstyle='butt')
            fs_ = min(12.0, rh_ * 430.0)
            # Solid rule under the plot's x-label, above the header row
            # (2026-08-28, per Wally — Driveline-style section rules).
            _rule_y = mv_bot - 0.046
            if not _sp_place:
                ax.plot([L, R], [_rule_y, _rule_y], color=SUBTLE_BORDER, lw=1.1,
                        transform=ax.transAxes, zorder=2, solid_capstyle='butt')
            for name_, pl_ in sections:
                if not hdr:
                    # Solid rule between the two handedness sections.
                    # 0.42, not 0.50: the chips above are nearly row-
                    # height while the title below is short text, so a
                    # centered rule crowds the chips — biased toward the
                    # text side to read equidistant.
                    _ly = yb + rh_ * 0.42
                    ax.plot([L, R], [_ly, _ly], color=SUBTLE_BORDER, lw=1.1,
                            transform=ax.transAxes, zorder=2,
                            solid_capstyle='butt')
                # Usage carries the share; the count left the title (2026-11-03, per Wally).
                _ttl = name_
                yb = _table(yb, _ttl, pl_, rh_, fs_, SPLIT_COLS,
                            header=hdr, total=_total,
                            bats={'VS LHH': 'L', 'VS RHH': 'R'}.get(name_))
                yb -= rh_ - rh_ * 0.6   # next title lands one rh below the
                hdr = False             # last row (return already ate 0.6rh)
            if is_season and config.get('pitch_lb'):
                # Parity check against the shipped per-type value: the two
                # hands pooled must reproduce the leaderboard's xRv100 (same
                # compute_xrv, same anchors). Logged, never drawn.
                for r_ in _stats(pitches):
                    _lb = (config['pitch_lb'].get(r_['pt']) or {}).get('xRv100')
                    if _lb is not None and r_['xrv100'] is not None:
                        _flag = '' if abs(_lb - r_['xrv100']) < 0.05 else '  <-- DIFFERS'
                        print(f"  xRV/100 parity {r_['pt']}: card {r_['xrv100']:.2f} "
                              f"vs leaderboard {_lb:.2f}{_flag}")
                    _lbx = (config['pitch_lb'].get(r_['pt']) or {}).get('xwOBAcon')
                    if _lbx is not None and r_['xwobacon'] is not None:
                        print(f"  xwOBAcon parity {r_['pt']}: card {r_['xwobacon']:.3f} vs leaderboard {_lbx:.3f}")
        # Footer (2026-09-16, per Wally): the disc-size key replaces the
        # colour key, which the tinted chips carry on their own.
        # xFIP stands in for hdERA on a ROC row, and FanGraphs' minor league line supplies it.
        _prow = config.get('pctl_row') or {}
        _fg_src = is_season and _prow.get('hdERA') is None and _prow.get('xFIP') is not None
        note_r = (('Data: MLB, Baseball Savant, FanGraphs' if _fg_src else 'Data: MLB, Baseball Savant')
                  + '  ·  disc size = usage  ·  '
                  + ('ring = expected movement  ·  ' if _expected else '')
                  + ('pitch vs MLB, rest vs AAA' if config.get('aaa_ruler')
                     else f"100 = {config['past_season']} league avg" if config.get('past_season')
                     else '100 = league avg'))

    # Footer height, tuned by measured clearance from the card's bottom edge
    # (2026-09-01, per Wally). At the original 0.009 the 'y' descender in
    # huronalytics.vercel.app stopped 3px short and read as pinched; 0.016 gave
    # 12px, which Wally called too much air. 0.0123 lands the descender 7px off
    # the edge. One value for every card type now that season and range share
    # the daily layout (they used to sit at 0.075 to clear the arsenal chips).
    _fy = 0.0123 + _fit_vb
    txt(_rail - _ink_left_pad(fig, 'huronalytics.vercel.app', 10.5, 'normal'), _fy,
        'huronalytics.vercel.app', 10.5, TEXT_PRIMARY, 'normal', ha='left', style='italic')
    # Right rail is R itself: the tile row's ~3px overshoot exists only so its
    # ROUNDED corners read flush against a straight edge, so straight-edged
    # things (the rules, this line) end on R. Measured 2026-08-31: this string's
    # right side bearing is 0.10px, so no bearing correction is worth carrying;
    # the residual 1px is FreeType stem hinting at 8.2pt, not geometry.
    txt(R, _fy, note_r, 8.2, TEXT_PRIMARY, 'normal', ha='right')

    if _fit_rh:
        for _a in ax.get_children():   # rows below the 1350 px box must still draw
            _a.set_clip_on(False)
    plt.savefig(output_file, dpi=135, facecolor=BG)
    plt.close(fig)
    return True


def render_card(config, pitches, output_file):
    """Render a single pitcher card. config has display_name, hand, team, age, game_date, stat_headers, stat_values, headshot, mlb_id."""
    headshot = config['headshot']

    # Compute pitch data
    locations = {'L': defaultdict(list), 'R': defaultdict(list)}
    sz_tops, sz_bots = [], []
    sz_by_hand = {'L': ([], []), 'R': ([], [])}   # per batter hand (top list, bot list)
    groups = defaultdict(list)

    for p in pitches:
        pt = p.get('Pitch Type', '')
        # Adjusted movement only (sheet cols L/M) — no raw fallback.
        hb = p.get('xHorzBrk')
        ivb = p.get('xIndVrtBrk')
        if pt and hb is not None and hb != '' and ivb is not None and ivb != '':
            try: groups[pt].append((float(hb), float(ivb)))
            except Exception: pass
        bh = p.get('Bats', '')
        px, pz = p.get('PlateX'), p.get('PlateZ')
        szt, szb = p.get('SzTop'), p.get('SzBot')
        if bh in ('L','R') and pt and px is not None and px != '' and pz is not None and pz != '':
            try:
                desc = p.get('Description', '')
                is_b = str(p.get('Barrel', '')).strip() == '6'
                # Non-barrel hard-hit: official EV >= 95 on a ball in play.
                # Barrel stays the official launch_speed_angle column; the
                # two marks are mutually exclusive (B wins).
                _ev = sf(p.get('ExitVelo'))
                is_hh = (desc == 'In Play' and not is_b
                         and _ev is not None and _ev >= 95)
                locations[bh][pt].append((float(px), float(pz), desc, is_b, is_hh))
            except Exception: pass
        if szt is not None and szt != '' and szb is not None and szb != '':
            try:
                _t, _b = float(szt), float(szb)
                sz_tops.append(_t); sz_bots.append(_b)
                if bh in sz_by_hand:
                    sz_by_hand[bh][0].append(_t); sz_by_hand[bh][1].append(_b)
            except Exception: pass

    # Zone box = the OUTER envelope of the strike zones the pitcher faced:
    # the highest SzTop and the lowest SzBot (2026-08-22, per Wally). Applies
    # on every layout; single-game first, then season and date-range the same
    # day. Split by batter hand: the VS RHH panel uses the right-handed
    # hitters' zones, VS LHH the left-handers'. A hand with no zone data falls
    # back to the pooled value, then to 3.5 / 1.5.
    def _zone_bounds(tops, bots):
        if not tops:
            return None
        return max(tops), min(bots)
    _pooled = _zone_bounds(sz_tops, sz_bots) or (3.5, 1.5)
    zone_by_hand = {h: (_zone_bounds(*sz_by_hand[h]) or _pooled) for h in ('L', 'R')}
    zone_top, zone_bot = _pooled
    sorted_types = [pt for pt in PITCH_ORDER if pt in groups]

    # Batted ball distribution per pitch type
    bb_by_pitch = defaultdict(lambda: {'ground_ball': 0, 'line_drive': 0, 'fly_ball': 0, 'popup': 0, 'hh': 0, 'brl': 0})
    for p in pitches:
        pt = p.get('Pitch Type', '')
        if not pt or p.get('Description') != 'In Play':
            continue
        bbt = str(p.get('BBType', '')).strip()
        if not bbt or bbt.startswith('bunt'):
            continue
        if bbt in BB_TYPES:
            bb_by_pitch[pt][bbt] += 1
        ev = sf(p.get('ExitVelo'))
        if ev is not None and ev >= 95:
            bb_by_pitch[pt]['hh'] += 1
        if str(p.get('Barrel', '')).strip() == '6':
            bb_by_pitch[pt]['brl'] += 1

    if not sorted_types:
        print(f"  WARNING: No pitch type data for {config['display_name']}, skipping")
        return False

    # Single-game keeps the old wider frame (~1.22 ratio). Season cards grew
    # 0.7in taller than the classic 17.5in frame to make room for the velo
    # sparkline; everything below the header block is re-anchored in INCHES so
    # it renders pixel-identical to the classic card (the extra height is
    # absorbed between the boxscore strip and the percentile rail).
    fig_h = 14.3 if not config.get('xmove_models') else FIG_H + 0.7
    fig = plt.figure(figsize=(FIG_W, fig_h), dpi=DPI)
    fig.patch.set_facecolor(BG)
    ax_main = fig.add_axes([0,0,1,1])
    ax_main.set_xlim(0, FIG_W); ax_main.set_ylim(0, fig_h)
    ax_main.axis('off'); ax_main.set_facecolor(BG)

    # Stripe — usage-ordered, equal widths, aligned with photo. Anchored near
    # the top of the (taller) figure.
    photo_left = TABLE_LEFT_FIG * FIG_W
    stripe_bottom = fig_h - 0.20
    stripe_height = 0.22
    stripe_x = photo_left
    total_w = FIG_W * TABLE_RIGHT_FIG - photo_left
    stripe_counts = {pt: sum(1 for p in pitches if p.get('Pitch Type') == pt) for pt in sorted_types}
    stripe_order = sorted(sorted_types,
        key=lambda pt: (-stripe_counts[pt], PITCH_ORDER.index(pt) if pt in PITCH_ORDER else 999))
    for pt in stripe_order:
        w = total_w / len(sorted_types)
        ax_main.add_patch(Rectangle((stripe_x, stripe_bottom), w, stripe_height,
            facecolor=PITCH_COLORS.get(pt, '#999'), edgecolor='none', zorder=6))
        stripe_x += w

    # Photo
    photo_w = 1.4; photo_h = photo_w * headshot.size[1] / headshot.size[0]
    photo_top = fig_h - 0.25; photo_bottom = photo_top - photo_h
    ax_main.imshow(np.array(headshot), extent=[photo_left, photo_left+photo_w, photo_bottom, photo_top], aspect='auto', zorder=2, interpolation='antialiased')
    ax_main.add_patch(Rectangle((photo_left, photo_bottom), photo_w, photo_h, fill=False, edgecolor=PHOTO_BORDER, linewidth=1.5, alpha=0.8, zorder=3))

    photo_right = photo_left + photo_w; text_x = photo_right + 0.3
    ax_main.text(text_x, photo_top-0.1, config['display_name'], fontsize=28, fontfamily='Bitter', color=TEXT_PRIMARY, va='top', fontweight='black')
    hand_code = 'LHP' if config['hand'] == 'L' else 'RHP'
    ax_main.text(text_x, photo_top-0.85, f"{hand_code}  |  {config['team']}  |  Age: {config['age']}", fontsize=12, fontfamily='IBM Plex Sans', color=TEXT_MUTED, va='top')
    # Date line — single-game cards append the opponent to the SAME string, so
    # it renders in one font, one size, one colour. A daily report that never
    # says who he faced is missing the most basic frame. Score/decision would
    # need the linescore endpoint and is deliberately left off.
    _date_txt = config['game_date']
    _opp = config.get('opponent')
    if _opp and not bool(config.get('xmove_models')):
        _date_txt = f"{_date_txt} vs. {_opp}"
    # 36 characters is what fits at 24 pt with a margin before the movement plot. A MiLB corpus label can
    # run longer ('2026 AAA + MLB Regular Season  ·  Through Sep 21').
    ax_main.text(text_x, photo_top-1.5, _date_txt, fontsize=24 * min(1.0, 36 / max(len(_date_txt), 1)),
                 fontfamily='IBM Plex Sans', color=ACCENT, va='top')

    # Stat line — season cards widen the 5-cell strip so it spans the bubble
    # column beneath it. Single-game cards have no bubble column, so they use
    # a much tighter column so the (now 8-cell) strip doesn't run too wide.
    is_season_strip = bool(config.get('xmove_models'))
    # 5-cell strips (hdERA/hpERA season layout) widen to 1.33 so the strip
    # still spans the bubble column; 6-cell (range cards: ERA/FIP/SIERA)
    # keep 1.25 for the same total width.
    col_w = ((1.33 if len(config['stat_headers']) == 5 else 1.25)
             if is_season_strip else 0.72)
    cell_h = 0.46
    hdr_fs = 11 if is_season_strip else 10
    val_fs = 14 if is_season_strip else 13
    stat_y_header = photo_bottom - 0.5; stat_y_value = stat_y_header - cell_h
    pitcher_la = config.get('pitcher_league_avgs', {})
    # The pipeline publishes league averages for fip and siera but not xFIP, so
    # the xFIP tile had no anchor and drew untinted next to a red FIP. Build the
    # anchor the pipeline's own way — count-weighted over MLB leaderboard rows —
    # so both tiles sit on the same ruler.
    if pitcher_la and pitcher_la.get('xFIP') is None:
        _xa = _league_xfip_anchor()
        if _xa is not None:
            pitcher_la = dict(pitcher_la)
            pitcher_la['xFIP'] = _xa
    # Per-cell widths: uniform except PITCHING+, which takes 1.25x so its
    # header isn't cramped (per Wally 2026-08-28).
    _cell_ws = [col_w * (1.25 if h == 'PITCHING+' else 1.0)
                for h in config['stat_headers']]
    _cell_x = photo_left
    for i in range(len(config['stat_headers'])):
        x = _cell_x
        cw = _cell_ws[i]
        _cell_x += cw
        hdr = config['stat_headers'][i]
        val_str = config['stat_values'][i]
        ax_main.add_patch(Rectangle((x, stat_y_header), cw, cell_h, facecolor=DARKER, edgecolor=SUBTLE_BORDER, linewidth=0.8))
        ax_main.text(x+cw/2, stat_y_header+cell_h/2, hdr, fontsize=hdr_fs, ha='center', va='center', color=TEXT_SECONDARY, fontweight='bold', fontfamily='IBM Plex Sans Condensed')
        # Determine cell color — blue→red percentile hue (matches the bubbles).
        cell_bg = DARK_CELL
        _vfs = val_fs
        if hdr == 'PITCHING+':
            # Outing grade cell: tint straight from its real percentile of
            # the season outing pool. Value-only text (per Wally).
            _opp = config.get('outing_pitching') or (None, None)
            if _opp[1] is not None:
                cell_bg, _ = _percentile_color(_opp[1])
        sl_cfg = STAT_LINE_COLOR.get(hdr)
        if sl_cfg and pitcher_la:
            la_val = pitcher_la.get(sl_cfg[0])
            if la_val is not None and val_str and val_str != '—':
                is_pct = (sl_cfg[1] == 'pct')
                scale = sl_cfg[3] if len(sl_cfg) > 3 else 1.0
                tinted = _pitcher_stat_cell_color(val_str, la_val, scale, sl_cfg[2],
                                                  DARK_CELL, is_pct)
                if tinted:
                    cell_bg = tinted
        ax_main.add_patch(Rectangle((x, stat_y_value), cw, cell_h, facecolor=cell_bg, edgecolor=SUBTLE_BORDER, linewidth=0.8))
        ax_main.text(x+cw/2, stat_y_value+cell_h/2, val_str, fontsize=_vfs, ha='center', va='center', color=TEXT_PRIMARY, fontweight='bold', fontfamily='IBM Plex Sans')
    ax_main.add_patch(Rectangle((photo_left, stat_y_value), sum(_cell_ws), stat_y_header+cell_h-stat_y_value, fill=False, edgecolor=ACCENT, linewidth=2, zorder=5))

    # ── FB velo-by-outing sparkline — season cards only, thin strip directly
    # under the boxscore line. Combined fastball pool (FF/FA/SI) average velo
    # per game date — the same count-weighted definition as the Fastball Velo
    # bubble, so the strip's avg matches the bubble's mph. Muted dots on a
    # thin line, dotted season-average reference, "last · avg · max" above,
    # first/mid/last date labels below. Skips gracefully under 3 games. Lives
    # in the 0.7in of extra card height, so nothing below has to yield.
    if config.get('xmove_models'):
        _FB_POOL = ('FF', 'SI')
        _velo_by_start = defaultdict(list)
        for p in pitches:
            _pt_ = p.get('Pitch Type')
            if _pt_ not in _FB_POOL:
                continue
            _v = sf(p.get('Velocity')); _gd = p.get('Game Date')
            if _v is not None and _gd:
                _velo_by_start[_gd].append(_v)
        _sdates = sorted(_velo_by_start)
        if len(_sdates) >= 3:
            _svelos = [float(np.mean(_velo_by_start[d])) for d in _sdates]
            _savg = float(np.mean([v for d in _sdates for v in _velo_by_start[d]]))
            strip_w_in = len(config['stat_headers']) * col_w   # same width as the stat strip
            strip_h_in = 0.27                                  # ~40 px at save scale
            strip_top = stat_y_value - 0.36
            ax_spark = fig.add_axes([photo_left / FIG_W, (strip_top - strip_h_in) / fig_h,
                                     strip_w_in / FIG_W, strip_h_in / fig_h])
            ax_spark.set_facecolor(BG)
            _sxs = np.arange(len(_sdates))
            ax_spark.set_xlim(-0.6, len(_sdates) - 0.4)
            _spad = 0.6
            ax_spark.set_ylim(min(_svelos) - _spad, max(_svelos) + _spad)
            ax_spark.axhline(_savg, color=TEXT_FAINT, lw=0.8, ls=(0, (2, 3)), alpha=0.8, zorder=1)
            ax_spark.plot(_sxs, _svelos, color=TEXT_MUTED, lw=1.1, alpha=0.85, zorder=2)
            ax_spark.scatter(_sxs, _svelos, s=16, c=TEXT_MUTED, zorder=3)
            # accent the season high + latest start
            _shi = int(np.argmax(_svelos))
            # Neutral dark ink for the season-high dot (was the dominant
            # fastball's pitch color until 2026-08-20, per Wally): the series
            # pools FF/FA/SI, so a pitch-type color wrongly implied the line
            # tracked one pitch.
            _max_col = TEXT_PRIMARY
            ax_spark.scatter([_shi], [_svelos[_shi]], s=22, c=_max_col, zorder=4)
            ax_spark.scatter([_sxs[-1]], [_svelos[-1]], s=22, c=ACCENT, zorder=4)
            ax_spark.axis('off')

            _label_y = strip_top + 0.07
            ax_main.text(photo_left, _label_y, 'FB VELO BY OUTING', fontsize=8.5,
                         color=TEXT_SECONDARY, fontweight='bold',
                         fontfamily='IBM Plex Sans', va='bottom')
            # The caption doubles as the dot key: "last" wears the accent red
            # of the last-start dot and "max" wears the season-high dot's
            # fastball color, so the two special dots decode with zero added
            # ink (audit 2026-08-20). Segments draw right-to-left, each
            # measured through the renderer, because matplotlib text has no
            # per-span color.
            _cap_segs = [
                (f'{_svelos[-1]:.1f} last', ACCENT),
                ('  ·  ', TEXT_MUTED),
                (f'{_savg:.1f} avg', TEXT_MUTED),
                ('  ·  ', TEXT_MUTED),
                (f'{max(_svelos):.1f} max', _max_col),
            ]
            _cap_rend = fig.canvas.get_renderer()
            _cap_x = photo_left + strip_w_in
            for _seg_txt, _seg_col in reversed(_cap_segs):
                _seg = ax_main.text(_cap_x, _label_y, _seg_txt, fontsize=8.5,
                                    color=_seg_col, fontweight='bold',
                                    fontfamily='IBM Plex Sans', va='bottom',
                                    ha='right')
                _cap_x -= _seg.get_window_extent(renderer=_cap_rend) \
                    .transformed(ax_main.transData.inverted()).width

            def _fmt_spark_date(d):
                try:
                    return datetime.strptime(d, '%Y-%m-%d').strftime('%b %-d')
                except Exception:
                    return str(d)

            _date_y = strip_top - strip_h_in - 0.12
            ax_main.text(photo_left, _date_y, _fmt_spark_date(_sdates[0]), fontsize=7.5,
                         color=TEXT_FAINT, fontfamily='IBM Plex Sans', va='top', ha='left')
            ax_main.text(photo_left + strip_w_in / 2, _date_y,
                         _fmt_spark_date(_sdates[len(_sdates) // 2]), fontsize=7.5,
                         color=TEXT_FAINT, fontfamily='IBM Plex Sans', va='top', ha='center')
            ax_main.text(photo_left + strip_w_in, _date_y, _fmt_spark_date(_sdates[-1]),
                         fontsize=7.5, color=TEXT_FAINT, fontfamily='IBM Plex Sans',
                         va='top', ha='right')

    # Movement plot — right-upper, near-square (movement is read to-scale). Season
    # centers over the location block beneath it; single-game uses the old wider
    # frame that fills to the right edge.
    if config.get('xmove_models'):
        # Season: classic-frame geometry (fractions of the 17.5in card, fixed
        # in inches) anchored to the TOP of the taller card so the plot keeps
        # its exact size/position relative to the header; the sparkline's
        # extra height falls into the gap below the legend.
        # Enlarged 2026-07-28 (per Wally): the plot claims the dead gutter to
        # its left plus the slack above/below — 6.48x6.21in -> 7.75x7.43in
        # (+43% area), near-square kept so movement still reads to-scale.
        # The pitch legend moves ABOVE the plot (below the title): with the
        # taller box there is no longer room for xlabel + legend beneath it
        # before the VS RHH/LHH titles at 0.480*FIG_H.
        _mv_h_in = 7.43
        _mv_y0_in = 9.37
        ax_plot = fig.add_axes([0.501, _mv_y0_in / fig_h, 0.484, _mv_h_in / fig_h])
        _mv_cx, _mv_ty = 0.743, 0.956
    else:
        ax_plot = fig.add_axes([0.585, 0.575, 0.405, 0.385]); _mv_cx, _mv_ty = 0.7875, 0.975
    ax_plot.set_xlim(-25,25); ax_plot.set_ylim(-25,25)
    # Title — parity with the hitter card's titled hero viz.
    fig.text(_mv_cx, _mv_ty, 'PITCH MOVEMENT', ha='center', va='center',
             fontsize=15, fontweight='bold', color=TEXT_SECONDARY,
             fontfamily='IBM Plex Sans')
    ax_plot.axhline(y=0, color=GRID_COLOR, linestyle='--', linewidth=0.6)
    ax_plot.axvline(x=0, color=GRID_COLOR, linestyle='--', linewidth=0.6)
    _mv_big = bool(config.get('xmove_models'))
    # Ellipse minimum, movement scatter and zone plots alike: 4 pitches
    # (2026-08-15, per Wally — season cards included). A 4-pitch type is
    # worth an ellipse; below that the covariance fit has nothing to say.
    mv_ellipse_min = 4
    ax_plot.set_xlabel('Horizontal Break (in)', fontsize=12 if _mv_big else 10, color=TEXT_MUTED, fontweight='bold', fontfamily='IBM Plex Sans')
    ax_plot.set_ylabel('Induced Vertical Break (in)', fontsize=12 if _mv_big else 10, color=TEXT_MUTED, fontweight='bold', fontfamily='IBM Plex Sans')
    ax_plot.tick_params(labelsize=9.5 if _mv_big else 8, colors=TEXT_MUTED)
    ax_plot.set_xticks(range(-25,26,5)); ax_plot.set_yticks(range(-25,26,5))
    ax_plot.grid(True, alpha=0.5, color=GRID_COLOR); ax_plot.set_facecolor(PLOT_PANEL)
    for spine in ax_plot.spines.values(): spine.set_color(TEXT_FAINT)

    # (The shaded expected-movement ellipses were dropped from all cards; the
    # dead computation, ellipse loop, and caption were removed 2026-08-27.)

    for pt in PITCH_ORDER:
        if pt not in groups: continue
        xs, ys = zip(*groups[pt]); color = PITCH_COLORS.get(pt, '#999')
        ax_plot.scatter(xs, ys, c=color, s=65, alpha=1.0, edgecolors=PLOT_PANEL, linewidths=0.5, zorder=3)
        if len(groups[pt]) >= mv_ellipse_min:
            cov = np.cov(xs, ys); vals, vecs = np.linalg.eigh(cov)
            if vals[0] <= 0 or vals[1] <= 0:
                continue
            ax_plot.add_patch(Ellipse((np.mean(xs), np.mean(ys)), 2*1.5*np.sqrt(vals[1]), 2*1.5*np.sqrt(vals[0]),
                angle=np.degrees(np.arctan2(vecs[1,1], vecs[0,1])), fill=False, edgecolor=color, linewidth=1.2, linestyle='--', alpha=0.7))

    # DAILY ONLY — open marker at his SEASON centroid for the same pitch type,
    # joined to today's centroid by a hairline. Same idea as the delta columns:
    # on one start the readable quantity is drift, not level.
    _season_lb = config.get('season_pitch_lb') or {}
    _ghosted = False
    if not config.get('xmove_models') and _season_lb:
        for pt in PITCH_ORDER:
            if pt not in groups:
                continue
            _sb = _season_lb.get(pt) or {}
            if (_sb.get('count') or 0) < SEASON_DELTA_MIN:
                continue
            sx, sy = _sb.get('horzBrk'), _sb.get('indVertBrk')
            if sx is None or sy is None:
                continue
            _xs, _ys = zip(*groups[pt])
            _cx, _cy = float(np.mean(_xs)), float(np.mean(_ys))
            _c = PITCH_COLORS.get(pt, '#999')
            ax_plot.plot([sx, _cx], [sy, _cy], color=_c, linewidth=1.1,
                         linestyle=':', alpha=0.85, zorder=2)
            ax_plot.scatter([sx], [sy], s=110, facecolors='none', edgecolors=_c,
                            linewidths=1.8, zorder=4)
            _ghosted = True

    legend_handles = [mpatches.Patch(color=PITCH_COLORS.get(pt, '#999'), label=f'{pt} - {PITCH_NAMES[pt]}') for pt in sorted_types]
    if config.get('xmove_models'):
        # Season: legend rides just above the plot, under the title.
        leg = ax_plot.legend(handles=legend_handles, loc='lower center', bbox_to_anchor=(0.5, 1.004), ncol=min(len(sorted_types),5), fontsize=9, frameon=False, handlelength=1.2, columnspacing=1.2)
    else:
        leg = ax_plot.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5,-0.09), ncol=min(len(sorted_types),5), fontsize=7.5, frameon=False, handlelength=1.2, columnspacing=1.2)
    for t in leg.get_texts(): t.set_color(TEXT_SECONDARY)
    # Add movement plot annotations
    # Notes render BLACK on every layout (2026-08-13, per Wally — the muted
    # gray read too faint at card scale).
    ax_plot.text(0.02, 0.005, f'Min. {mv_ellipse_min} pitches for ellipse', transform=ax_plot.transAxes,
                 fontsize=6.5, color='#000000',
                 fontfamily='IBM Plex Sans', va='bottom', fontstyle='italic')
    if _ghosted:
        ax_plot.text(0.02, 0.035, 'Open ring = his season average for that pitch',
                     transform=ax_plot.transAxes, fontsize=7, color='#000000',
                     fontfamily='IBM Plex Sans', va='bottom')

    # Location plots. Season: lower-right quadrant under the movement plot (left
    # column holds the bubbles). Single-game: left side (old layout), with the
    # donut/bars above and the usage bars on the right.
    is_season_loc = bool(config.get('xmove_models'))
    if is_season_loc:
        # Classic-frame inches: titles + top edge unchanged (top at 0.480 of
        # the 17.5in card), bottom edge pulled DOWN to align with the
        # percentile rail's bottom (0.235 * 17.5in). The panels are ~8.9%
        # taller than the classic 0.225 height; draw_zone shrinks the x-span
        # by the same factor so the zone/plate/ellipses enlarge uniformly.
        LOC_TITLE_Y = (0.498 * FIG_H) / fig_h
        LOC_BOTTOM  = (0.235 * FIG_H) / fig_h
        LOC_HEIGHT  = ((0.480 - 0.235) * FIG_H) / fig_h
        LOC_L_X=0.445; LOC_R_X=0.720; LOC_W=0.265
    else:
        LOC_TITLE_Y=0.555; LOC_BOTTOM=0.25; LOC_HEIGHT=0.29
        LOC_L_X=0.01; LOC_R_X=0.26; LOC_W=0.245

    # Per-hand pitch usage (for the small mix readout in each plot corner).
    hand_usage = {'L': defaultdict(int), 'R': defaultdict(int)}
    hand_tot = {'L': 0, 'R': 0}
    for p in pitches:
        bh = p.get('Bats', ''); pt = p.get('Pitch Type', '')
        if bh in ('L', 'R') and pt:
            hand_usage[bh][pt] += 1; hand_tot[bh] += 1
    # Zone-plot ellipse minimum — same 4 as the movement scatter
    # (2026-08-15, per Wally; was 6, and 10 on season cards before that).
    # Season: the >=10%-usage gate (below) decides WHICH pitches get
    # ellipses; the count floor is only the covariance-fit minimum, so a
    # >=10% pitch in a thin platoon split still draws.
    zone_ellipse_min = 4

    # Fixed zone bounds — same size for every pitcher, every card.
    # Season cards TRANSLATE the window so the plate/zone sits middle-right
    # (the lateral shift opens a gutter on the left where the pitch-mix legend
    # lives with clear separation from the ellipses, while preserving
    # glove-side coverage on the right) and SHRINK the x-span by the panels'
    # height-growth factor (4.2875/3.9375 vs the classic frame) so the taller
    # panel enlarges zone/plate/ellipses uniformly — no distortion. The plate
    # center stays at the same horizontal fraction as the classic (-2.3, 1.5)
    # window.
    def draw_zone(ax, hand):
        zone_top, zone_bot = zone_by_hand.get(hand, (None, None))
        if zone_top is None:
            zone_top, zone_bot = _pooled
        ax.set_facecolor(PLOT_PANEL)
        if is_season_loc:
            # Season AND date-range panels: uniform 1.2x zoom of the classic
            # season frame (-2.112..1.378 x 0.5..4.2), 2.91 x 3.08 ft, same x
            # centre (-0.367), y centered on the zone at 2.375 ft. Date range
            # first, then full season the same day (2026-08-22, per Wally).
            ax.set_xlim(-1.821, 1.087); ax.set_ylim(0.833, 3.917)
        else:
            # Single-game window: uniform 1.2x zoom of the old 3.8 x 3.7 ft
            # frame (3.17 x 3.08 ft), CENTERED on the zone at 2.375 ft
            # (2026-08-22, per Wally, after a 4-way prototype at 1.3x and a
            # low-window variant he rejected because the zone rode high in the
            # frame). The zone itself is unchanged.
            ax.set_xlim(-1.583, 1.583); ax.set_ylim(0.833, 3.917)
        ax.add_patch(Rectangle((-PLATE_HALF, zone_bot), PLATE_HALF*2, zone_top-zone_bot, fill=False, edgecolor=TEXT_SECONDARY, linewidth=1.5, zorder=2))
        tw = PLATE_HALF*2/3; th = (zone_top-zone_bot)/3
        for i in range(1,3):
            ax.plot([-PLATE_HALF+i*tw, -PLATE_HALF+i*tw], [zone_bot, zone_top], color=GRID_COLOR, linewidth=0.6, zorder=2)
            ax.plot([-PLATE_HALF, PLATE_HALF], [zone_bot+i*th, zone_bot+i*th], color=GRID_COLOR, linewidth=0.6, zorder=2)
        pt_y = zone_bot - 0.15
        ax.plot([-PLATE_HALF,-PLATE_HALF,0,PLATE_HALF,PLATE_HALF,-PLATE_HALF], [pt_y,pt_y-0.10,pt_y-0.20,pt_y-0.10,pt_y,pt_y], color=TEXT_SECONDARY, linewidth=1.2, zorder=2)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values(): spine.set_color(TEXT_FAINT)

        # Per-hand pitch-mix legend — opaque paper panel in the reserved LEFT
        # GUTTER (the zone sits middle-right), drawn ON TOP of any ellipse
        # spill (zorder 8+) so it is always fully legible. Each row is a solid
        # pitch-color chip + the usage % in dark bold text.
        # Season cards show the pitch-mix legend in-plot; single-game cards have
        # dedicated usage bars right beside the locations, so skip it there.
        _u = hand_usage[hand]; _tot = hand_tot[hand]
        if is_season_loc and _tot > 0:
            _mix = sorted(_u.items(), key=lambda kv: -kv[1])
            _row_h = 0.072
            _panel_w = 0.215
            _panel_h = len(_mix) * _row_h + 0.035
            _px0, _py1 = 0.022, 0.978
            ax.add_patch(FancyBboxPatch(
                (_px0, _py1 - _panel_h), _panel_w, _panel_h,
                boxstyle='round,pad=0.008,rounding_size=0.012',
                transform=ax.transAxes, facecolor=BG,
                edgecolor=SUBTLE_BORDER, linewidth=1.0, zorder=8))
            _cy = _py1 - 0.033
            _mixp = usage_pcts(dict(_mix), 0, _tot)
            for _pt, _cnt in _mix:
                _col = PITCH_COLORS.get(_pt, TEXT_SECONDARY)
                ax.add_patch(Rectangle((_px0 + 0.014, _cy - _row_h * 0.34), 0.095, _row_h * 0.68,
                                       transform=ax.transAxes, facecolor=_col,
                                       edgecolor='none', zorder=9))
                ax.text(_px0 + 0.0615, _cy, _pt, transform=ax.transAxes,
                        ha='center', va='center', fontsize=8, fontweight='bold',
                        color=badge_text_color(_col), zorder=10, fontfamily='IBM Plex Sans')
                # A pitch that is in this legend was thrown at least once vs this
                # hand, so a sub-1% share reads "< 1%" rather than a misleading
                # "0%" (matches the metrics table + usage-list convention).
                ax.text(_px0 + 0.135, _cy,
                        ("< 1%" if _mixp[_pt] == 0 else f'{_mixp[_pt]:.0f}%'),
                        transform=ax.transAxes, ha='left', va='center',
                        fontsize=9.5, fontweight='bold', color=TEXT_PRIMARY,
                        zorder=10, fontfamily='IBM Plex Sans')
                _cy -= _row_h

        is_season = bool(config.get('xmove_models'))
        # Location ellipses (1.0σ covariance). Season cards: outline-only, for
        # every pitch type thrown >= 10% of the time vs this handedness (plus
        # the pitch-count minimum below). Single-game keeps the filled look.
        _ellipse_types = {pt for pt, cnt in _u.items()
                          if _tot > 0 and cnt / _tot >= 0.10}
        for pt in PITCH_ORDER:
            if pt not in locations[hand]: continue
            if is_season and pt not in _ellipse_types: continue
            pts = locations[hand][pt]
            if len(pts) >= zone_ellipse_min:
                xs = np.array([p[0] for p in pts])
                ys = np.array([p[1] for p in pts])
                cov = np.cov(xs, ys)
                vals, vecs = np.linalg.eigh(cov)
                if vals[0] > 0 and vals[1] > 0:
                    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
                    mx, my = np.mean(xs), np.mean(ys)
                    _pc = PITCH_COLORS.get(pt, '#999')
                    # Outline-only ellipse; season panels add a center dot at
                    # the per-type mean. Daily cards layer per-pitch dots +
                    # W/B/H marks back on top (removed 2026-08-13, restored
                    # 2026-08-20, per Wally), so their strokes THIN + DIM to
                    # sit behind the full-alpha dots. Bracketed by eye
                    # 2026-08-20: 1.2/0.50 too faint, 1.7/0.80 too busy.
                    # Daily mean dot removed 2026-08-25, per Wally: among
                    # same-size per-pitch dots it read as a pitch location.
                    _ell_a, _ell_lw = (0.95, 2.2) if is_season else (0.65, 1.4)
                    ax.add_patch(Ellipse(
                        (mx, my),
                        2 * 1.0 * np.sqrt(vals[1]), 2 * 1.0 * np.sqrt(vals[0]),
                        angle=angle, fill=False,
                        edgecolor=_rgba(_pc, _ell_a),
                        linewidth=_ell_lw, zorder=1
                    ))
                    if is_season:
                        ax.scatter([mx], [my], c=_pc, s=32, alpha=1.0,
                                   edgecolors=TEXT_PRIMARY, linewidths=0.6,
                                   zorder=4)
        # Per-pitch marks — single-game cards only. Every pitch draws a dot
        # (s=30, down from the pre-declutter 55); a whiff draws a W instead,
        # a barrel a B, a non-barrel hard-hit ball (In Play, EV >= 95) an H.
        # The letter replaces the dot. Letters carry a paper-color halo so
        # they stay legible across ellipse strokes and neighbor dots, and sit
        # above the per-type center dots (zorder 5 vs 4) so an outcome on top
        # of a mean never hides. Chosen from a 6-variant comparison 2026-08-20,
        # per Wally. Season panels stay center-dot-only.
        if not is_season:
            for pt in PITCH_ORDER:
                if pt not in locations[hand]: continue
                color = PITCH_COLORS.get(pt, '#999')
                for px_val, pz_val, desc, barrel_flag, hh_flag in locations[hand][pt]:
                    if desc in WHIFF_DESCRIPTIONS:
                        _mark = 'W'
                    elif barrel_flag:
                        _mark = 'B'
                    elif hh_flag:
                        _mark = 'H'
                    else:
                        ax.scatter([px_val], [pz_val], c=[color], s=30,
                                   edgecolors='none', zorder=3)
                        continue
                    # clip_on: scatter clips to the axes automatically, text
                    # does not — without it a far-outside pitch stamps its
                    # letter into the titles/footnotes.
                    ax.text(px_val, pz_val, _mark, fontsize=9,
                            fontweight='bold', color=color, ha='center',
                            va='center', zorder=5, clip_on=True,
                            fontfamily='IBM Plex Sans',
                            path_effects=[mpe.withStroke(
                                linewidth=2.2, foreground=PLOT_PANEL)])

    # loc_hands restricts which zone panels are drawn. A platoon-split card
    # holds pitches to one side only, so the other panel would render as an
    # empty strike zone; a single hand draws one panel, centered across both
    # slots. Default keeps the two-panel layout every existing caller expects.
    _loc_hands = tuple(config.get('loc_hands') or ('R', 'L'))
    _hand_title = {'R': 'VS RHH', 'L': 'VS LHH'}

    def _zone_title(h):
        """'VS RHH (Loc+ 82)' when the per-hand grade is available.

        Daily cards carry the split in config['pitch_locplus'] (_vsR/_vsL from
        the scratch context). Season cards get theirs computed here from the
        window's own per-pitch integer Loc+ atoms filtered by batter side —
        same coherent-canon atoms as every other displayed grade (added
        2026-08-13, per Wally, to match the daily card). Falls back to the
        bare title when no atoms exist (e.g. grade columns not yet stamped).
        """
        v = (config.get('pitch_locplus') or {}).get(f'_vs{h}')
        if v is None:
            _lh = [l for l in (sf(p.get('Loc+'))
                               for p in pitches if p.get('Bats') == h)
                   if l is not None]
            v = (sum(_lh) / len(_lh)) if _lh else None
        return _hand_title[h] if v is None else f'{_hand_title[h]} (Loc+ {half_up(v)})'

    if len(_loc_hands) == 1:
        _h = _loc_hands[0]
        _x = (LOC_L_X + LOC_R_X + LOC_W) / 2.0 - LOC_W / 2.0
        draw_zone(fig.add_axes([_x, LOC_BOTTOM, LOC_W, LOC_HEIGHT]), _h)
        fig.text(_x + LOC_W / 2, LOC_TITLE_Y, _zone_title(_h), fontsize=14,
                 fontweight='bold', color=TEXT_SECONDARY,
                 fontfamily='IBM Plex Sans', ha='center', va='center')
    else:
        ax_loc_l = fig.add_axes([LOC_L_X, LOC_BOTTOM, LOC_W, LOC_HEIGHT])
        ax_loc_r = fig.add_axes([LOC_R_X, LOC_BOTTOM, LOC_W, LOC_HEIGHT])
        draw_zone(ax_loc_l, 'R'); draw_zone(ax_loc_r, 'L')
        fig.text(LOC_L_X+LOC_W/2, LOC_TITLE_Y, _zone_title('R'), fontsize=14, fontweight='bold', color=TEXT_SECONDARY, fontfamily='IBM Plex Sans', ha='center', va='center')
        fig.text(LOC_R_X+LOC_W/2, LOC_TITLE_Y, _zone_title('L'), fontsize=14, fontweight='bold', color=TEXT_SECONDARY, fontfamily='IBM Plex Sans', ha='center', va='center')

    # Footnote — single-game only: ellipse minimum under the bottom-left of
    # the first (VS RHH) plot (moved from right of the plots 2026-08-13, per
    # Wally; the W/B legend left with the per-pitch marks the same day).
    # Season panels carry no footnote (the zone_ellipse_min pitch minimum,
    # 4, still applies, just unlabeled).
    if not is_season_loc:
        _fx = _x if len(_loc_hands) == 1 else LOC_L_X
        fig.text(_fx, LOC_BOTTOM - 0.006, f'Min. {zone_ellipse_min} pitches for ellipse',
                 fontsize=8, color='#000000', va='top', ha='left',
                 fontfamily='IBM Plex Sans', fontweight='bold')
        # W/B/H letter key (returned with the per-pitch marks 2026-08-20).
        # Two panels: under the VS LHH plot, mirroring the ellipse note.
        # One panel: second line under the ellipse note.
        _lx, _ly = ((LOC_R_X, LOC_BOTTOM - 0.006)
                    if len(_loc_hands) > 1 else (_fx, LOC_BOTTOM - 0.026))
        fig.text(_lx, _ly, 'W = Whiff, B = Barrel, H = Hard-Hit (non-barrel)',
                 fontsize=8, color='#000000', va='top', ha='left',
                 fontfamily='IBM Plex Sans', fontweight='bold')

    # ── Left column: season cards get the percentile bubble panel; single-game
    # cards (no season pool) get the batted-ball donut + stacked bars + usage. ──
    p_row = config.get('pctl_row') or {}

    def _batted_ball_line(pp):
        """Fly-ball / FB-HR / popup / BIP tallies from pitch dicts. HR/FB is
        the STRICT CONDITIONAL (2026-08-14, per Wally): fly-ball home runs
        over outfield flies — numerator a subset of the denominator, so the
        bubble reads "X% of his fly balls left the yard". Popups excluded
        (structurally can't leave), line-drive HRs excluded (barrel-quality
        events, already priced by Barrel%/xwOBAcon); bunts excluded."""
        fb = hr = pu = bip = 0
        for p in pp:
            if p.get('Description') != 'In Play':
                continue
            bb = str(p.get('BBType') or '')
            if not bb or bb.startswith('bunt'):
                continue
            bip += 1
            if bb == 'fly_ball':
                fb += 1
                if p.get('Event') == 'Home Run':
                    hr += 1
            elif bb == 'popup':
                pu += 1
        return {'fb': fb, 'hr': hr, 'pu': pu, 'bip': bip} if bip else None
    if config.get('xmove_models'):
        if p_row:
            # Extension comes off the leaderboard rounded to 0.1 ft, which is
            # 1.2 inches — too coarse once it renders as feet and inches, and
            # it disagreed with the pitch table's Ext column (7'1" vs 7'2" for
            # the same arm). Recompute from this card's pitches, the same
            # source the table uses, so the two always agree. The percentile
            # still comes from the leaderboard.
            _ext_vals = [v for v in (sf(p.get('Extension')) for p in pitches)
                         if v is not None]
            if _ext_vals:
                p_row = dict(p_row)
                p_row['extension'] = sum(_ext_vals) / len(_ext_vals)
            # HR/FB% + PU% (2026-08-27): the stats graduated to shipped
            # leaderboard columns, so a row that carries the shipped value and
            # percentile uses THOSE (one machinery for card and site; the card
            # once ranked Alcantara 73rd where the site said 68th). The
            # card-computed pickle-pool path survives only as the fallback for
            # rows without shipped ranks; its display floors still apply.
            _bb = _batted_ball_line(pitches)
            if _bb:
                p_row = dict(p_row)
                _pools = _hrfb_pu_pools()
                if (p_row.get('hrFbPct_pctl') is None
                        and _bb['fb'] >= 10 and _pools.get('hrfb')):
                    p_row['hrFbPct'] = _bb['hr'] / _bb['fb'] * 100
                    # lower = better: percentile is share of pool ABOVE us
                    p_row['hrFbPct_pctl'] = _pctl_of(
                        p_row['hrFbPct'], _pools['hrfb'], invert=True)
                if (p_row.get('puPct_pctl') is None
                        and _bb['bip'] >= 25 and _pools.get('pu')):
                    p_row['puPct'] = _bb['pu'] / _bb['bip'] * 100
                    p_row['puPct_pctl'] = _pctl_of(
                        p_row['puPct'], _pools['pu'], invert=False)
            bubble_cols = _bubble_columns_for(config, p_row)
            # Classic-frame inches (0.790/0.235 of the 17.5in card) so the
            # rail's physical geometry is untouched by the taller figure; the
            # sparkline lives entirely in the extra height above the rail.
            _render_percentile_bubbles(fig, p_row,
                                       # grid_right 0.405 -> 0.425 (2026-08-12).
                                       # The binding neighbour is NOT the
                                       # movement plot at 0.501 but the VS RHH
                                       # zone panel below it (LOC_L_X = 0.445),
                                       # so this keeps a 0.020 gutter.
                                       grid_left=0.015, grid_right=0.425,
                                       grid_top=(0.790 * FIG_H) / fig_h,
                                       grid_bot=(0.235 * FIG_H) / fig_h,
                                       columns=bubble_cols)
    else:
        _render_single_game_panel(fig, pitches, config)

    # Metrics table — full-width bottom band. Season: classic-frame inches so
    # the band is physically identical on the taller card.
    if is_season_loc:
        ax_table = fig.add_axes([TABLE_LEFT_FIG, (0.015 * FIG_H) / fig_h,
                                 TABLE_RIGHT_FIG - TABLE_LEFT_FIG,
                                 (0.205 * FIG_H) / fig_h])
    else:
        ax_table = fig.add_axes([TABLE_LEFT_FIG, 0.015, TABLE_RIGHT_FIG-TABLE_LEFT_FIG, 0.205])
    ax_table.axis('off'); ax_table.set_facecolor(BG)

    tc = len(pitches)
    pitch_stats = []
    is_season = bool(config.get('xmove_models'))
    # Per-pitch-type Loc+ (location quality, 100 = pitch-type group avg). Comes
    # from the pitch-level leaderboard via config; the card can't recompute it
    # (needs the league zone-quality tables). Empty dict → column auto-drops.
    locplus_by_pt = config.get('pitch_locplus') or {}
    pitch_lb = config.get('pitch_lb') or {}
    is_milb = config.get('team') in MILB_TEAMS
    nvaa_by_pt = {pt: d.get('nVAA') for pt, d in pitch_lb.items()}
    nvaa_pctl_by_pt = {pt: d.get('nVAA_pctl') for pt, d in pitch_lb.items()}
    # nHAA is hand-signed — display as-is (no |value| flip, no leading '+').
    nhaa_by_pt = {pt: d.get('nHAA') for pt, d in pitch_lb.items()}
    xrv_by_pt = {pt: d.get('xRunValue') for pt, d in pitch_lb.items()}
    xrv100_by_pt = {pt: d.get('xRv100') for pt, d in pitch_lb.items()}
    rv100_by_pt = {pt: d.get('rv100') for pt, d in pitch_lb.items()}
    rv_by_pt = {pt: d.get('runValue') for pt, d in pitch_lb.items()}
    # xRVOE/100 — per-type outperformance vs the stuff+location expectation.
    # MLB-only (leaderboard-computed, 150-pitch floor); ROC rows carry None
    # so the column auto-drops via the keep-check.
    xrvoe100_by_pt = {pt: d.get('xrvoe100') for pt, d in pitch_lb.items()}
    # Leaderboard per-type xwOBAcon — fallback for ROC cards, whose sheet
    # pitches carry no per-pitch xwOBA (the Tier-2 fill is pipeline-only).
    xwc_by_pt = {pt: d.get('xwOBAcon') for pt, d in pitch_lb.items()}
    stuff_by_pt = {pt: d.get('stuffScore') for pt, d in pitch_lb.items()}
    # RV columns: season cards default to the actual + expected per-100 pair
    # (PitchRV/100 + xPitchRV/100); --rv-mode totals swaps in the cumulative
    # pair (PitchRV + xPitchRV), --rv-mode both shows all four. PitchRV is
    # the real RunExp-based value for MLB and the contact-wOBA proxy for ROC.
    # Single-game keeps the cumulative xPitchRV.
    if is_season:
        rv_cols = {'per100': ['PitchRV/100', 'xPitchRV/100'],
                   'totals': ['PitchRV', 'xPitchRV'],
                   'both':   ['PitchRV', 'xPitchRV', 'PitchRV/100', 'xPitchRV/100'],
                   }[config.get('rv_mode') or 'per100']
    else:
        rv_cols = ['xPitchRV']
    _pt_qual_min = config.get('pitch_qual') or CARD_COLOR_MIN_PITCHES
    rv_qual_by_pt = {}   # pitch-type RV coloring gate (values always render)
    bip_by_pt = {}       # pitch-type BIP counts for the BIP coloring gates
    self_z_by_pt = {}    # DAILY: per-type z vs HIS OWN season, drives shading
    self_z_total = {}    # DAILY: same, for the Total row (release block only)

    # Sort pitch types by usage (descending), with PITCH_ORDER as tiebreaker
    pitch_counts = {}
    for p in pitches:
        pt = p.get('Pitch Type', '')
        if pt:
            pitch_counts[pt] = pitch_counts.get(pt, 0) + 1
    table_pitch_order = sorted(
        pitch_counts.keys(),
        key=lambda pt: (-pitch_counts[pt], PITCH_ORDER.index(pt) if pt in PITCH_ORDER else 999)
    )

    # Usage column adds to 100.0% (usage_pcts).
    _tbl_n = {}
    for p in pitches:
        if p.get('Pitch Type') in table_pitch_order:
            _tbl_n[p['Pitch Type']] = _tbl_n.get(p['Pitch Type'], 0) + 1
    _tbl_up = usage_pcts(_tbl_n, 1, tc)
    for pt in table_pitch_order:
        pp = [p for p in pitches if p.get('Pitch Type') == pt]
        if not pp: continue
        n = len(pp)
        velos=[v for v in (sf(p.get('Velocity')) for p in pp) if v]
        spins=[v for v in (sf(p.get('Spin Rate')) for p in pp) if v]
        ivbs=[v for v in (sf(p.get('xIndVrtBrk')) for p in pp) if v is not None]
        hbs=[v for v in (sf(p.get('xHorzBrk')) for p in pp) if v is not None]
        relzs=[v for v in (sf(p.get('RelPosZ')) for p in pp) if v is not None]
        relxs=[v for v in (sf(p.get('RelPosX')) for p in pp) if v is not None]
        exts=[v for v in (sf(p.get('Extension')) for p in pp) if v is not None]
        armangles=[v for v in (sf(p.get('ArmAngle')) for p in pp) if v is not None]
        swings=[p for p in pp if is_swing(p)]
        whiffs=[p for p in pp if p.get('Description')=='Swinging Strike']
        iz_n=0
        for p in pp:
            r = compute_iz(p)
            if r is None: continue
            if r: iz_n+=1
        # Run value. Season cards show the per-100 pair: xPitchRV/100 (expected,
        # xwOBA-based) from the leaderboard for all; PitchRV/100 (actual) is the real
        # RunExp-based rv100 for MLB and the contact-wOBA proxy for ROC (no RunExp).
        xrv_100 = xrv100_by_pt.get(pt)
        if is_milb:
            _prv = _compute_pitch_rv(pp)
            prv_100 = (sum(_prv) / len(pp) * 100) if _prv else None
        else:
            prv_100 = rv100_by_pt.get(pt)
        xrv_100 = (round(xrv_100, 1) + 0.0) if xrv_100 is not None else None
        prv_100 = (round(prv_100, 1) + 0.0) if prv_100 is not None else None
        # Cumulative pair. Season cards: expected from the leaderboard's
        # stored xRunValue (full precision, rounded once here); actual from
        # the leaderboard runValue for MLB or the contact-proxy sum for ROC.
        # Single-game keeps the in-card cumulative xPitchRV.
        prv_cum = None
        if is_season:
            xrv_cum = xrv_by_pt.get(pt)
            xrv_cum = (round(xrv_cum, 1) + 0.0) if xrv_cum is not None else None
            if is_milb:
                _prv_c = _compute_pitch_rv(pp)
                prv_cum = (round(sum(_prv_c), 1) + 0.0) if _prv_c else None
            else:
                prv_cum = rv_by_pt.get(pt)
                prv_cum = (round(prv_cum, 1) + 0.0) if prv_cum is not None else None
        else:
            rvs_x = _compute_pitch_xrv(pp)
            xrv_cum = (round(sum(rvs_x), 1) + 0.0) if rvs_x else None   # +0.0 kills -0.0
        # Qualification rework (2026-07-30, Wally): RV values always render;
        # on season/date-range cards the pitch-type minimum now gates only the
        # percentile COLORING below (site convention — qualification is a
        # render-only coloring gate). Daily cards were never gated here.
        rv_qual_by_pt[pt] = n >= _pt_qual_min
        _rvmap = {'PitchRV': prv_cum, 'xPitchRV': xrv_cum,
                  'PitchRV/100': prv_100, 'xPitchRV/100': xrv_100,
                  'xRVOE/100': ((round(xrvoe100_by_pt[pt], 1) + 0.0)
                                if xrvoe100_by_pt.get(pt) is not None else None)}
        # Chase% — swings on out-of-zone pitches over OoZ pitches.
        oop_swings_n = sum(1 for p in pp if is_swing(p) and compute_iz(p) == False)
        oop_pitches_n = sum(1 for p in pp if compute_iz(p) == False)
        chase_pct = oop_swings_n / oop_pitches_n if oop_pitches_n else None
        # xwOBAcon — average xwOBA on BIPs only. ROC sheet pitches carry no
        # per-pitch xwOBA, so fall back to the leaderboard's per-type value
        # (pipeline-computed via the Tier-2 3D fill) so the column renders
        # on ROC cards too.
        bip_xw = [v for v in (sf(p.get('xwOBA')) for p in pp if p.get('Description') == 'In Play' and not str(p.get('BBType', '')).startswith('bunt')) if v is not None]
        xwobacon = sum(bip_xw) / len(bip_xw) if bip_xw else xwc_by_pt.get(pt)
        # GB% — ground balls over BIP (BBType-based, bunts excluded; the site's
        # definition). Value always renders; coloring gates at GB_COLOR_MIN_BIP.
        _bips_n = sum(1 for p in pp if p.get('BBType') and not str(p.get('BBType')).startswith('bunt'))
        _gb_n = sum(1 for p in pp if p.get('BBType') == 'ground_ball')
        gb_pct = _gb_n / _bips_n if _bips_n else None
        bip_by_pt[pt] = _bips_n
        pt_name='Fastball' if pt=='FF' else PITCH_NAMES.get(pt,pt)
        # DAILY ONLY — z-scores of this start against HIS OWN season baseline,
        # for the Usage..HB block. These drive cell SHADING, not text, so the
        # table gains no width and every cell keeps its plain value.
        # season_pitch_lb is populated for every card, hence the is_season guard.
        _sb = (config.get('season_pitch_lb') or {}).get(pt) or {}
        _sb_ok = (not is_season) and (_sb.get('count') or 0) >= SEASON_DELTA_MIN
        _zs = {}

        def _z_mean(vals, key, flip_by_sign=False, invert=False, _sb=_sb, _ok=_sb_ok):
            """(start mean - season mean) in SEs of that difference.

            SE combines both samples, sqrt(1/n_today + 1/n_season), though the
            season term is small at 95-386 pitches. flip_by_sign is for IVB/HB:
            'better' there is MORE break in the direction the pitch already
            moves, so a curveball dropping 2" more than usual must read red,
            not blue, which a raw higher-is-red rule would get backwards.
            """
            base = _sb.get(key)
            if not _ok or base is None or len(vals) < 2:
                return None
            sd = float(np.std(vals, ddof=1))
            n_s = _sb.get('count') or 0
            if not (sd > 0) or n_s < 2:
                return None
            se = sd * math.sqrt(1.0 / len(vals) + 1.0 / n_s)
            z = (sum(vals) / len(vals) - base) / se
            if flip_by_sign and base < 0:
                z = -z
            return -z if invert else z

        # Sinkers, changeups and splitters run the OTHER WAY on ride: extra IVB
        # works against a pitch whose job is to stay down or to separate from
        # the fastball, so it has to shade blue. Changeups and splitters invert
        # on spin as well; sinkers do not (see LOW_SPIN_PITCH_TYPES).
        # IVB uses a plain invert rather than the sign flip: on these pitches
        # less ride is better whether the baseline IVB is positive or negative,
        # whereas on a breaking ball 'better' really is more break in whatever
        # direction the pitch already moves.
        _low_ivb = pt in LOW_IVB_PITCH_TYPES
        # Avg Velo — day-to-day scale, not sampling SE (see DAILY_VELO_SD_DAY):
        # z = delta / sqrt(SD_day^2 + s^2/n), so a small start still needs a
        # bigger delta to color while a long one bottoms out at the measured
        # day-to-day floor instead of saturating on ordinary variation.
        _v_base = _sb.get('velocity')
        if _sb_ok and _v_base is not None and len(velos) >= 2:
            _sd_day = DAILY_VELO_SD_DAY.get(pt, DAILY_VELO_SD_DAY_DEFAULT)
            _s2 = float(np.std(velos, ddof=1)) ** 2
            _zs['Avg Velo'] = ((sum(velos) / len(velos) - _v_base)
                               / math.sqrt(_sd_day ** 2 + _s2 / len(velos)))
        _zs['Spin Rate'] = _z_mean(spins, 'spinRate',
                                   invert=(pt in LOW_SPIN_PITCH_TYPES))
        _zs['IVB'] = (_z_mean(ivbs, 'indVertBrk', invert=True) if _low_ivb
                      else _z_mean(ivbs, 'indVertBrk', flip_by_sign=True))
        _zs['HB'] = _z_mean(hbs, 'horzBrk', flip_by_sign=True)
        # Release block — no valence, so red simply reads higher (Wally).
        _zs['RelZ'] = _z_mean(relzs, 'relPosZ')
        _zs['RelX'] = _z_mean(relxs, 'relPosX')
        _zs['Ext'] = _z_mean(exts, 'extension')

        # Approach angles. Both are signed, and 'better' is about MAGNITUDE:
        # flatter (toward zero) on a four-seam/cutter, steeper (away from zero)
        # on everything else. Scale off the per-pitch VAA/HAA spread in this
        # start -- nVAA is VAA shifted by a per-type constant, so their
        # within-start SDs are the same.
        def _z_abs(cur, key, vals, better_closer, _sb=_sb, _ok=_sb_ok):
            base = _sb.get(key)
            if not _ok or cur is None or base is None or len(vals) < 2:
                return None
            sd = float(np.std(vals, ddof=1))
            n_s = _sb.get('count') or 0
            if not (sd > 0) or n_s < 2:
                return None
            se = sd * math.sqrt(1.0 / len(vals) + 1.0 / n_s)
            z = (abs(cur) - abs(base)) / se
            return -z if better_closer else z

        _flat = pt in FLAT_APPROACH_TYPES
        _vaas = [v for v in (sf(q.get('VAA')) for q in pp) if v is not None]
        _haas = [v for v in (sf(q.get('HAA')) for q in pp) if v is not None]
        _zs['nVAA'] = _z_abs(nvaa_by_pt.get(pt), 'nVAA', _vaas, _flat)
        _zs['nHAA'] = _z_abs(nhaa_by_pt.get(pt), 'nHAA', _haas, _flat)

        # Max Velo — sample-size corrected (see _blom_expected_max), and scaled
        # by the SD of a MAXIMUM, sd / (n * phi(b_n)), not sd/sqrt(n).
        _mx_base = _sb.get('maxVelo')
        if _sb_ok and _mx_base is not None and len(velos) >= 2:
            _sd_v = float(np.std(velos, ddof=1))
            _n_s = _sb.get('count') or 0
            _b_t, _b_s = _blom_expected_max(len(velos)), _blom_expected_max(_n_s)
            if _sd_v > 0 and _b_t is not None and _b_s is not None:
                def _mx_f(_b, _n):
                    _phi = math.exp(-0.5 * _b * _b) / math.sqrt(2 * math.pi)
                    return 1.0 / (_n * _phi) if _n * _phi > 0 else None
                _f_t, _f_s = _mx_f(_b_t, len(velos)), _mx_f(_b_s, _n_s)
                if _f_t and _f_s:
                    _se_mx = _sd_v * math.sqrt(_f_t ** 2 + _f_s ** 2)
                    if _se_mx > 0:
                        _zs['Max Velo'] = ((max(velos) - (_mx_base - _sd_v * (_b_s - _b_t)))
                                           / _se_mx)

        # Usage — against his season share, on the OBSERVED game-to-game
        # scale: var = u(1-u) * (c + 1/tc). The binomial term alone treats
        # pitch mix as iid coin flips, but mix is a game-plan choice and the
        # measured day variance is ~2-5x binomial (see DAILY_USAGE_C).
        _u_base = _sb.get('usagePct')
        if _sb_ok and _u_base is not None and tc:
            _u_c = DAILY_USAGE_C.get(pt, DAILY_USAGE_C_DEFAULT)
            _u_se = math.sqrt(max(_u_base * (1 - _u_base), 1e-9)
                              * (_u_c + 1.0 / tc))
            _zs['Usage'] = ((n / tc) - _u_base) / _u_se if _u_se > 0 else None

        self_z_by_pt[pt] = _zs

        _c_velo = sum(velos)/len(velos) if velos else None
        _c_spin = sum(spins)/len(spins) if spins else None
        _called_n = sum(1 for q in pp if q.get('Description') == 'Called Strike')
        _c_ivb = sum(ivbs)/len(ivbs) if ivbs else None
        _c_hb = sum(hbs)/len(hbs) if hbs else None
        _nvaa = nvaa_by_pt.get(pt)
        _nhaa = nhaa_by_pt.get(pt)
        row=[pt_name,str(n),("< 1%" if 0 < n/tc*100 < 1 else f"{_tbl_up[pt]:.1f}%"),
            f"{_c_velo:.1f}" if velos else '—',
            f"{max(velos):.1f}" if velos else '—',
            f"{int(_c_spin)}" if spins else '—',
            f'{_c_ivb:.1f}"' if ivbs else '—',
            f'{_c_hb:.1f}"' if hbs else '—',
            f"{_nvaa:.2f}" if _nvaa is not None else '—',
            fmt_fi(sum(relzs)/len(relzs)) if relzs else '—',fmt_fi(sum(relxs)/len(relxs)) if relxs else '—',
            fmt_fi(sum(exts)/len(exts)) if exts else '—',
            f"{sum(armangles)/len(armangles):.1f}°" if armangles else '—',
            (f"{half_up(stuff_by_pt[pt])}"
             if stuff_by_pt.get(pt) is not None else '—'),
            (f"{half_up(locplus_by_pt[pt])}" if locplus_by_pt.get(pt) is not None else '—'),
            f"{iz_n/n*100:.1f}%" if n else '—',
            # CSW% — called strikes plus whiffs over PITCHES (not swings), so
            # unlike Whiff% it is defined on the full per-type sample.
            f"{(_called_n + len(whiffs))/n*100:.1f}%" if n else '—',
            f"{len(whiffs)/len(swings)*100:.1f}%" if swings else '—',
            f"{chase_pct*100:.1f}%" if chase_pct is not None else '—',
            f"{xwobacon:.3f}".replace('0.', '.') if xwobacon is not None else '—',
            f"{gb_pct*100:.1f}%" if gb_pct is not None else '—']
        for _h in rv_cols:
            _v = _rvmap.get(_h)
            row.append(str(_v) if _v is not None else '—')
        pitch_stats.append((pt, row))

    t_sw=[p for p in pitches if is_swing(p)]
    t_wh=[p for p in pitches if p.get('Description')=='Swinging Strike']
    t_iz=sum(1 for p in pitches if compute_iz(p)==True)
    t_called=sum(1 for p in pitches if p.get('Description')=='Called Strike')
    # Expected run value for the Total row — cumulative + per-100.
    t_rvs_x = _compute_pitch_xrv(pitches)
    # Overall averages for RelZ, RelX, Ext
    t_relzs=[v for v in (sf(p.get('RelPosZ')) for p in pitches) if v is not None]
    t_relxs=[v for v in (sf(p.get('RelPosX')) for p in pitches) if v is not None]
    t_exts=[v for v in (sf(p.get('Extension')) for p in pitches) if v is not None]
    t_armangles=[v for v in (sf(p.get('ArmAngle')) for p in pitches) if v is not None]
    # Chase% total
    t_oop_sw = sum(1 for p in pitches if is_swing(p) and compute_iz(p) == False)
    t_oop_n = sum(1 for p in pitches if compute_iz(p) == False)
    t_chase = t_oop_sw / t_oop_n if t_oop_n else None
    # xwOBAcon total — average xwOBA on BIPs.
    t_bip_xw = [v for v in (sf(p.get('xwOBA')) for p in pitches if p.get('Description') == 'In Play' and not str(p.get('BBType', '')).startswith('bunt')) if v is not None]
    t_xwobacon = (sum(t_bip_xw) / len(t_bip_xw) if t_bip_xw
                  else (config.get('pctl_row') or {}).get('xwOBAcon'))
    # GB% total — same BBType-based definition as the per-type rows.
    t_bips_n = sum(1 for p in pitches if p.get('BBType') and not str(p.get('BBType')).startswith('bunt'))
    t_gb_n = sum(1 for p in pitches if p.get('BBType') == 'ground_ball')
    t_gb_pct = t_gb_n / t_bips_n if t_bips_n else None
    # DAILY — release baselines for the TOTAL row. Averaging velocity or break
    # across pitch types is meaningless (those Total cells render '—'), but
    # release point and extension are one delivery, so the Total row carries a
    # real number and deserves the same self-comparison. Baseline = his season
    # per-type values weighted by season pitch counts, which reconstructs his
    # season overall mean from data already in hand.
    _slb = config.get('season_pitch_lb') or {}
    if not is_season and _slb:
        def _tot_z(vals, key, _slb=_slb):
            num = den = 0.0
            for _d in _slb.values():
                _v, _c = (_d or {}).get(key), (_d or {}).get('count') or 0
                if _v is not None and _c > 0:
                    num += _v * _c
                    den += _c
            if den <= 0 or len(vals) < 2:
                return None
            sd = float(np.std(vals, ddof=1))
            if not (sd > 0):
                return None
            se = sd * math.sqrt(1.0 / len(vals) + 1.0 / den)
            return (sum(vals) / len(vals) - num / den) / se
        self_z_total['RelZ'] = _tot_z(t_relzs, 'relPosZ')
        self_z_total['RelX'] = _tot_z(t_relxs, 'relPosX')
        self_z_total['Ext'] = _tot_z(t_exts, 'extension')

    # Pitcher-level Loc+ for the Total row (from the bubble's leaderboard row).
    _total_locplus = (config.get('pctl_row') or {}).get('locPlus')
    _total_stuff = (config.get('pctl_row') or {}).get('stuffScore')
    # RV totals. xPitchRV/100 from the leaderboard (expected) for all. PitchRV/100:
    # the real rv100 (MLB) or contact-wOBA proxy (ROC). Single-game keeps cumulative.
    _pr = config.get('pctl_row') or {}
    total_xrv_100 = (round(_pr['xRv100'], 1) + 0.0) if _pr.get('xRv100') is not None else None
    if is_milb:
        _tprv = _compute_pitch_rv(pitches)
        total_prv_100 = (round(sum(_tprv) / tc * 100, 1) + 0.0) if (_tprv and tc) else None
    else:
        total_prv_100 = (round(_pr['rv100'], 1) + 0.0) if _pr.get('rv100') is not None else None
    total_prv_cum = None
    if is_season:
        total_xrv_cum = _pr.get('xRunValue')
        total_xrv_cum = (round(total_xrv_cum, 1) + 0.0) if total_xrv_cum is not None else None
        if is_milb:
            _tprv_c = _compute_pitch_rv(pitches)
            total_prv_cum = (round(sum(_tprv_c), 1) + 0.0) if _tprv_c else None
        else:
            total_prv_cum = _pr.get('runValue')
            total_prv_cum = (round(total_prv_cum, 1) + 0.0) if total_prv_cum is not None else None
    else:
        total_xrv_cum = (round(sum(t_rvs_x), 1) + 0.0) if t_rvs_x else None
    _trvmap = {'PitchRV': total_prv_cum, 'xPitchRV': total_xrv_cum,
               'PitchRV/100': total_prv_100, 'xPitchRV/100': total_xrv_100,
               'xRVOE/100': ((round(_pr['xrvoe100'], 1) + 0.0)
                             if _pr.get('xrvoe100') is not None else None)}
    total_row=['Total',str(tc),'100.0%','—','—','—','—','—','—',
        fmt_fi(sum(t_relzs)/len(t_relzs)) if t_relzs else '—',
        fmt_fi(sum(t_relxs)/len(t_relxs)) if t_relxs else '—',
        fmt_fi(sum(t_exts)/len(t_exts)) if t_exts else '—',
        f"{sum(t_armangles)/len(t_armangles):.1f}°" if t_armangles else '—',
        (f"{half_up(_total_stuff)}" if _total_stuff is not None else '—'),
        (f"{half_up(_total_locplus)}" if _total_locplus is not None else '—'),
        f"{t_iz/tc*100:.1f}%" if tc else '—',
        f"{(t_called + len(t_wh))/tc*100:.1f}%" if tc else '—',
        f"{len(t_wh)/len(t_sw)*100:.1f}%" if t_sw else '—',
        f"{t_chase*100:.1f}%" if t_chase is not None else '—',
        f"{t_xwobacon:.3f}".replace('0.', '.') if t_xwobacon is not None else '—',
        f"{t_gb_pct*100:.1f}%" if t_gb_pct is not None else '—']
    for _h in rv_cols:
        _v = _trvmap.get(_h)
        total_row.append(str(_v) if _v is not None else '—')

    # Source-data presence check — RV needs RunExp on at least one pitch.
    has_pitchrv_data = any(p.get('RunExp') is not None and str(p.get('RunExp','')).strip() != '' for p in pitches)

    # nHAA column removed entirely; RelZ/RelX sit directly after nVAA
    # (2026-08-24, per Wally).
    all_col_headers=['Pitch Type','Count','Usage','Avg Velo','Max Velo','Spin Rate','IVB','HB','nVAA','RelZ','RelX','Ext','Arm Angle','Stuff+','Loc+','Zone%','CSW%','Whiff%','Chase%','xwOBAcon','GB%'] + rv_cols
    all_cell_data=[r[1] for r in pitch_stats]+[total_row]

    # Daily cards use a different column ORDER than season (Wally's layout):
    # nVAA/nHAA sit after the release block (Ext/Arm Angle) rather than after
    # HB, and Stuff+/Loc+ form their own section AFTER Chase% rather than
    # leading the outcomes block. Reorder headers + cells together (a pure
    # permutation of the same column set); the downstream keep/color logic is
    # name-indexed so it follows. Season layout is unchanged.
    if not is_season:
        _daily_order = ['Pitch Type','Count','Usage','Avg Velo','Max Velo','Spin Rate',
                        'IVB','HB','RelZ','RelX','Ext','Arm Angle','nVAA',
                        'Zone%','CSW%','Whiff%','Chase%','xwOBAcon','Stuff+','Loc+'] + rv_cols
        _perm = [all_col_headers.index(h) for h in _daily_order]
        all_col_headers = _daily_order
        all_cell_data = [[row[i] for i in _perm] for row in all_cell_data]

    # Columns to force-exclude based on data availability and card type.
    force_exclude = set()
    if is_season:
        force_exclude.add('CSW%')
    _have_xrv = any(v is not None for v in xrv100_by_pt.values()) if is_season else has_pitchrv_data
    if not _have_xrv:
        for _h in ('PitchRV', 'xPitchRV', 'PitchRV/100', 'xPitchRV/100'):
            force_exclude.add(_h)
    # If no xwOBA on any BIP AND no leaderboard fallback, xwOBAcon drops.
    has_xwoba_bip = (any(sf(p.get('xwOBA')) is not None and p.get('Description') == 'In Play' and not str(p.get('BBType', '')).startswith('bunt') for p in pitches)
                     or any(v is not None for v in xwc_by_pt.values()))
    if not has_xwoba_bip: force_exclude.add('xwOBAcon')
    has_arm_angle = any(sf(p.get('ArmAngle')) is not None for p in pitches)
    # RelZ/RelX always render (2026-08-24, per Wally — they used to drop
    # whenever Arm Angle was present, on the theory that Arm Angle conveys
    # the same release info more compactly). The all-'—' keep-check below
    # still drops them when no release data exists at all.

    # Drop columns where ALL pitch-type rows have '—' OR source data is missing.
    # Derive from all_cell_data (NOT pitch_stats) so the keep-check stays aligned
    # to all_col_headers after the daily reorder above.
    pitch_rows_only = all_cell_data[:-1]  # all but the Total row
    cols_to_keep = []
    for ci in range(len(all_col_headers)):
        col_name = all_col_headers[ci]
        # Always keep Pitch Type, Count, Usage
        if ci < 3:
            cols_to_keep.append(ci)
        elif col_name in force_exclude:
            continue  # skip — source data not available
        else:
            # Keep if at least one pitch-type row has a real value (not '—')
            if any(row[ci] != '—' for row in pitch_rows_only):
                cols_to_keep.append(ci)

    col_headers = [all_col_headers[i] for i in cols_to_keep]
    cell_data = [[row[i] for i in cols_to_keep] for row in all_cell_data]
    pt_codes=[r[0] for r in pitch_stats]+[None]

    # Divider sits at the boundary between physical traits (left) and outcomes
    # (right). Stuff+ leads the outcomes block (Stuff+, Loc+, Zone%, ...).
    # When Stuff+ is absent (scratch MiLB cards) the block still starts at
    # Loc+, so the break stays after Arm Angle; Zone% is the last resort.
    divider_col = next((col_headers.index(h) for h in ('Stuff+', 'Loc+', 'Zone%')
                        if h in col_headers), None)

    # Column autosizing happens after styling (bold text measures wider):
    # start from equal widths, then shrink each column to its widest rendered
    # cell (header or value) plus a fixed padding.
    n_cols = len(col_headers)
    table = ax_table.table(cellText=cell_data, colLabels=col_headers,
                            loc='upper center', cellLoc='center',
                            colWidths=[1.0 / n_cols] * n_cols)
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 1.6)

    for (r,c), cell in table.get_celld().items():
        cell.set_edgecolor(SUBTLE_BORDER); cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor(DARKER); cell.set_text_props(color=TEXT_SECONDARY, fontweight='bold', fontsize=10, fontfamily='IBM Plex Sans Condensed')
        elif r == len(cell_data):
            cell.set_facecolor(DARKER); cell.set_text_props(fontweight='bold', color=TEXT_PRIMARY, fontfamily='IBM Plex Sans')
        else:
            bg = DARK_CELL if r%2==1 else ALT_ROW_BG
            cell.set_facecolor(bg); cell.set_text_props(color=TEXT_PRIMARY, fontweight='bold', fontfamily='IBM Plex Sans')
        if c == 0 and r > 0:
            pc = pt_codes[r-1]
            if pc:
                cell.set_facecolor(PITCH_COLORS.get(pc,'#999'))
                cell.set_text_props(color=badge_text_color(PITCH_COLORS.get(pc,'#999')), fontweight='bold', fontfamily='IBM Plex Sans')

    # Gated cells render FADED (site parity: #8a7f75 = the unqualified-circle
    # text color) so "full ink, no tint" reads as league-average and "faded"
    # reads as sample-too-small. Values always render either way.
    def _fade_cell(r_, c_):
        table.get_celld()[(r_, c_)].set_text_props(color=TEXT_FAINT)

    # Percentile-based coloring for Zone%, Whiff%, Chase%
    league_avgs = config.get('league_avgs', {})
    overall_avgs = config.get('overall_avgs', {})
    for c, col_name in enumerate(col_headers):
        meta_key = PCT_COLOR_COLS.get(col_name)
        if not meta_key:
            continue
        for r in range(1, len(cell_data) + 1):
            if r == len(cell_data):
                # Total row — use overall league averages
                la = overall_avgs.get(meta_key)
                row_bg = DARKER
            else:
                pc = pt_codes[r - 1]
                if not pc or pc not in league_avgs:
                    continue
                # Flat outcome coloring gate (season/date-range cards).
                # Deliberately NOT applied to daily cards: at one start almost
                # nothing clears 50 pitches, so gating faded the whole table
                # and the card lost more than the false precision was worth.
                if is_season and pitch_counts.get(pc, 0) < CARD_COLOR_MIN_PITCHES:
                    _fade_cell(r, c)
                    continue
                la = league_avgs[pc].get(meta_key)
                row_bg = DARK_CELL if r % 2 == 1 else ALT_ROW_BG
            if la is None:
                continue
            val_str = cell_data[r - 1][c]
            tinted = _pitcher_stat_cell_color(val_str, la, 1.0, True, row_bg, True)
            if tinted:
                table.get_celld()[(r, c)].set_facecolor(tinted)

    # Raw-value coloring (Extension, etc.)
    for c, col_name in enumerate(col_headers):
        raw_cfg = RAW_COLOR_COLS.get(col_name)
        if not raw_cfg:
            continue
        # Ext tints on season/date-range cards only (2026-08-12, Wally). On a
        # daily card the Total-row extension is one start's mean, and tinting
        # it asserted a league judgement that sample cannot carry.
        if not is_season:
            continue
        meta_key, scale, higher_is_better = raw_cfg
        # Total row only
        r = len(cell_data)
        wsum, wn = 0.0, 0
        for pt_key, pt_data in league_avgs.items():
            v = pt_data.get(meta_key)
            n = pt_data.get('count', 0)
            if v is not None and n > 0:
                wsum += v * n; wn += n
        la = wsum / wn if wn > 0 else None
        if la is not None:
            val_str = cell_data[r - 1][c]
            tinted = _pitcher_stat_cell_color(val_str, la, scale, higher_is_better, DARKER, False)
            if tinted:
                table.get_celld()[(r, c)].set_facecolor(tinted)

    # xwOBAcon coloring — lower is better for pitcher; scale ±0.05 from league avg.
    if 'xwOBAcon' in col_headers:
        xwc_col_idx = col_headers.index('xwOBAcon')
        overall_xwc = overall_avgs.get('xwOBAcon')
        for r in range(1, len(cell_data) + 1):
            if r == len(cell_data):
                la = overall_xwc
                row_bg = DARKER
            else:
                pc = pt_codes[r - 1]
                la = league_avgs.get(pc, {}).get('xwOBAcon') if pc else None
                row_bg = DARK_CELL if r % 2 == 1 else ALT_ROW_BG
            if la is None:
                continue
            # BIP coloring gate (season/date-range): xwOBAcon tints at 25 BIP.
            if is_season and r < len(cell_data) and bip_by_pt.get(pc, 0) < XWC_COLOR_MIN_BIP:
                _fade_cell(r, xwc_col_idx)
                continue
            val_str = cell_data[r - 1][xwc_col_idx]
            tinted = _pitcher_stat_cell_color(val_str, la, 0.05, False, row_bg, False)
            if tinted:
                table.get_celld()[(r, xwc_col_idx)].set_facecolor(tinted)

    # GB% coloring — higher is better for pitcher, vs the per-type league
    # average (same pct tint family as Zone%/Whiff%/Chase%). The value always
    # renders; tint gates at GB_COLOR_MIN_BIP (measured reliability crossing,
    # aligned with the site's MIN_BIP_PCTL). Total row colors vs overall avg.
    if 'GB%' in col_headers:
        gb_col_idx = col_headers.index('GB%')
        for r in range(1, len(cell_data) + 1):
            if r == len(cell_data):
                la = overall_avgs.get('gbPct')
                row_bg = DARKER
                qual = True
            else:
                pc = pt_codes[r - 1]
                la = league_avgs.get(pc, {}).get('gbPct') if pc else None
                row_bg = DARK_CELL if r % 2 == 1 else ALT_ROW_BG
                qual = bip_by_pt.get(pc, 0) >= GB_COLOR_MIN_BIP
            if not qual:
                _fade_cell(r, gb_col_idx)
                continue
            if la is None:
                continue
            val_str = cell_data[r - 1][gb_col_idx]
            tinted = _pitcher_stat_cell_color(val_str, la, 1.0, True, row_bg, True)
            if tinted:
                table.get_celld()[(r, gb_col_idx)].set_facecolor(tinted)

    # xPitchRV coloring — higher is better for pitcher, centered at 0. The
    # per-100 rate gets scale 2.0; the cumulative column spans wider (a full
    # season of one pitch type), so it uses scale 3.0.
    RV_COL_NAMES = ('PitchRV', 'xPitchRV', 'PitchRV/100', 'xPitchRV/100')
    for c, col_name in enumerate(col_headers):
        if col_name not in RV_COL_NAMES:
            continue
        rv_scale = 2.0 if col_name.endswith('/100') else 3.0
        for r in range(1, len(cell_data) + 1):
            # Coloring gate (2026-07-30): below the pitch-type minimum the
            # value renders untinted. Season/date-range cards only; the Total
            # row always colors.
            if is_season and r < len(cell_data):
                _pc = pt_codes[r - 1]
                if _pc and not rv_qual_by_pt.get(_pc, True):
                    _fade_cell(r, c)
                    continue
            row_bg = DARKER if r == len(cell_data) else (DARK_CELL if r % 2 == 1 else ALT_ROW_BG)
            val_str = cell_data[r - 1][c]
            tinted = _pitcher_stat_cell_color(val_str, 0.0, rv_scale, True, row_bg, False)
            if tinted:
                table.get_celld()[(r, c)].set_facecolor(tinted)

    # DAILY ONLY — Usage and Avg Velo shade against HIS OWN season baseline
    # rather than the league (2026-08-12, Wally). Max Velo through nHAA ran
    # self-shaded too until 2026-08-13, when Wally dropped their coloring:
    # those columns now render untinted and the outcome columns to the right
    # keep league shading, so the note under the table stays two-part.
    # Total row is skipped, having no per-type baseline.
    SELF_BASELINE_COLS = ('Usage', 'Avg Velo')
    _self_shaded = False
    if not is_season and self_z_by_pt:
        for c, col_name in enumerate(col_headers):
            if col_name not in SELF_BASELINE_COLS:
                continue
            for r in range(1, len(cell_data) + 1):
                if r == len(cell_data):
                    # Total row: release block only — self_z_total carries no
                    # key for the others, so they fall through untinted.
                    _z, _bg = self_z_total.get(col_name), DARKER
                else:
                    _pc = pt_codes[r - 1]
                    _z = (self_z_by_pt.get(_pc) or {}).get(col_name)
                    _bg = DARK_CELL if r % 2 == 1 else ALT_ROW_BG
                if _z is None:
                    continue
                _tint = _z_cell_color(_z, _bg, full_at=DELTA_MIN_SE)
                if _tint:
                    table.get_celld()[(r, c)].set_facecolor(_tint)
                    _self_shaded = True

    # Loc+ coloring — index centered at 100 (group avg), higher is better,
    # scale 10 (≈1 SD). Matches the Loc+ bubble's blue→red direction.
    if 'Loc+' in col_headers:
        lp_col_idx = col_headers.index('Loc+')
        for r in range(1, len(cell_data) + 1):
            # Loc+ colors at its measured per-group gate (site parity).
            if is_season and r < len(cell_data):
                _pc = pt_codes[r - 1]
                if _pc and pitch_counts.get(_pc, 0) < _locplus_color_min(_pc):
                    _fade_cell(r, lp_col_idx)
                    continue
            row_bg = DARKER if r == len(cell_data) else (DARK_CELL if r % 2 == 1 else ALT_ROW_BG)
            val_str = cell_data[r - 1][lp_col_idx]
            # 100 = the MLB average at every level (2026-11-23, per Wally).
            _ctr = 100.0
            tinted = _pitcher_stat_cell_color(val_str, _ctr, 10.0, True, row_bg, False)
            if tinted:
                table.get_celld()[(r, lp_col_idx)].set_facecolor(tinted)

    # Stuff+ coloring — index centered at 100 (group avg), higher is better,
    # scale 10 (≈1 SD). Matches the Stuff+ bubble's blue→red direction.
    if 'Stuff+' in col_headers:
        sp_col_idx = col_headers.index('Stuff+')
        for r in range(1, len(cell_data) + 1):
            # Stuff+ is shape-fast (measured k=13): colors from 15 pitches.
            if is_season and r < len(cell_data):
                _pc = pt_codes[r - 1]
                if _pc and pitch_counts.get(_pc, 0) < STUFF_COLOR_MIN_PITCHES:
                    _fade_cell(r, sp_col_idx)
                    continue
            row_bg = DARKER if r == len(cell_data) else (DARK_CELL if r % 2 == 1 else ALT_ROW_BG)
            val_str = cell_data[r - 1][sp_col_idx]
            # 100 = the MLB average at every level (2026-11-23, per Wally).
            _ctr = 100.0
            tinted = _pitcher_stat_cell_color(val_str, _ctr, 10.0, True, row_bg, False)
            if tinted:
                table.get_celld()[(r, sp_col_idx)].set_facecolor(tinted)

    # nVAA coloring vs the LEAGUE — FF and SI only (per spec). nVAA_pctl is
    # already directional (FF: flatter/closer-to-zero better; SI: steeper).
    # SEASON/DATE-RANGE ONLY: this pass runs after the self-baseline block
    # above, so on a daily card it silently overwrote FF and SI, leaving nVAA
    # league-relative for two pitch types and self-relative for the rest while
    # the note under the table claimed the whole block was self-relative.
    if is_season and 'nVAA' in col_headers:
        nvaa_col_idx = col_headers.index('nVAA')
        for r in range(1, len(cell_data)):   # pitch rows only; skip Total
            pc = pt_codes[r - 1]
            if pc not in ('FF', 'SI'):
                continue
            pctl = nvaa_pctl_by_pt.get(pc)
            if pctl is None:
                continue
            row_bg = DARK_CELL if r % 2 == 1 else ALT_ROW_BG
            tinted = _pctl_cell_color(pctl, row_bg)
            if tinted:
                table.get_celld()[(r, nvaa_col_idx)].set_facecolor(tinted)

    # Content-fit column widths: measure each column's widest rendered text
    # (header or any cell, styling already applied) and set the column width to
    # that plus a fixed padding. The table shrinks to content — loc='upper
    # center' keeps it centered in the band — instead of stretching short
    # columns (Count, IVB) to fill the full card width. If the fitted widths
    # would overflow the band (many pitch types + all 20 columns), scale all
    # columns down proportionally so the table still fits.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    _ax_w_px = ax_table.get_window_extent(renderer).width
    COL_PAD_IN = 0.22   # fixed padding per column (total, inches)
    _pad_px = COL_PAD_IN * fig.dpi
    _col_px = [0.0] * n_cols
    for (_r, _c), _cell in table.get_celld().items():
        _txt = _cell.get_text()
        if not _txt.get_text():
            continue
        _col_px[_c] = max(_col_px[_c], _txt.get_window_extent(renderer).width)
    _fit_fracs = [(_w + _pad_px) / _ax_w_px for _w in _col_px]
    # Normalize to FILL the band: with fewer columns the table keeps its
    # full span (cells widen) instead of centering narrower.
    _shrink = 1.0 / sum(_fit_fracs)
    for (_r, _c), _cell in table.get_celld().items():
        _cell.set_width(_fit_fracs[_c] * _shrink)

    # Divider + borders
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer(); fig_bbox = fig.get_window_extent(renderer)
    if divider_col is not None:
        strike_cell = table.get_celld()[0, divider_col]
        x_fig = strike_cell.get_window_extent(renderer).x0 / fig_bbox.width
        top_y = strike_cell.get_window_extent(renderer).y1 / fig_bbox.height - 0.001
        bot_cell = table.get_celld()[len(cell_data), divider_col]
        bot_y = bot_cell.get_window_extent(renderer).y0 / fig_bbox.height
        fig.add_artist(plt.Line2D([x_fig,x_fig], [bot_y,top_y], transform=fig.transFigure, color=ACCENT, linewidth=2, zorder=10))

    tl = table.get_celld()[0,0].get_window_extent(renderer)
    br = table.get_celld()[len(cell_data), len(col_headers)-1].get_window_extent(renderer)
    l = tl.x0/fig_bbox.width; r_ = br.x1/fig_bbox.width
    t = tl.y1/fig_bbox.height - 0.001; b = br.y0/fig_bbox.height
    for x1,y1,x2,y2 in [(l,b,r_,b),(l,t,r_,t),(l,b,l,t),(r_,b,r_,t)]:
        fig.add_artist(plt.Line2D([x1,x2],[y1,y2], transform=fig.transFigure, color=ACCENT, linewidth=2, zorder=10))

    # The explanatory footnote block under the table (RV units, fade rule,
    # window pool claim, hdERA/hpERA definitions) was removed 2026-09-23
    # per Wally. Those definitions still live in the module docstrings and
    # the js/leaderboard.js desc strings.
    # Below-table drop: classic-frame inches on season cards (0.008 * 17.5in).
    _below_off = (0.008 * FIG_H) / fig_h if is_season else 0.008

    # Watermark — just below the table border. Bottom-LEFT on season cards
    # (unchanged); bottom-RIGHT on daily, where the left of that band is now
    # the shading note.
    _wm_x, _wm_ha = ((l, 'left') if is_season else (r_, 'right'))
    fig.text(_wm_x, b - _below_off, 'huronalytics.vercel.app', fontsize=9, ha=_wm_ha, va='top',
             color='#000000', style='italic', fontfamily='IBM Plex Sans')
    if _self_shaded:
        # Left edge aligned under the Usage column — the first column the note
        # describes — so the note visually claims the block it explains.
        _nx = l
        # Last league-shaded column. xPitchRV drops when the outing has no RV
        # data (force_exclude), and then Loc+ is the end of the shaded span.
        _last_lg = 'xPitchRV' if 'xPitchRV' in col_headers else 'Loc+'
        if 'Usage' in col_headers:
            _nx = (table.get_celld()[(0, col_headers.index('Usage'))]
                   .get_window_extent(renderer).x0 / fig_bbox.width)
        fig.text(_nx, b - _below_off,
                 'Usage and Avg Velo are shaded against HIS OWN season average for that pitch; '
                 f'Zone% through {_last_lg} against LEAGUE average. Red = better, blue = worse.\n'
                 'Usage simply reads red = higher. '
                 'Full color on Usage/Avg Velo = 2x his normal game-to-game spread, so a faint cell there is a gap inside that noise.',
                 fontsize=8.5, ha='left', va='top', color='#000000',
                 fontfamily='IBM Plex Sans', linespacing=1.5)
    plt.savefig(output_file, dpi=SAVE_DPI, bbox_inches='tight', facecolor=BG, pad_inches=0.1)
    plt.close()

    # Crop bottom dead space from saved PNG
    card_img = Image.open(output_file)
    pixels = np.array(card_img)
    bg_rgb = (240, 232, 216)  # BG=#f0e8d8 (warm cream)
    # Scan from bottom up to find last non-background row
    for y in range(pixels.shape[0]-1, 0, -1):
        row = pixels[y, :, :3]
        if not np.all(np.abs(row.astype(int) - np.array(bg_rgb)) < 10):
            # Found content — add small padding below
            crop_y = min(y + 30, pixels.shape[0])
            card_img = card_img.crop((0, 0, card_img.width, crop_y))
            card_img.save(output_file)
            break
    return True


# ═══════════════════════════════════════════════════════════════
# SCRATCH-TAB MLB-STYLE CONTEXT (computed, not looked up)
#
# Scratch-tab pitchers (Pitcher2026 player_id pulls into a non-team tab of
# NLE2026) never enter the leaderboards, so a full MLB-style card can't look
# anything up. Instead we follow the ROC translation pattern: every derived
# quantity is COMPUTED from the scratch pitches against MLB baselines, then
# RANKED into the MLB leaderboard pools:
#   Stuff+  — stuff_plus bundle at its own stored version (full model when the pitcher has ArmAngle
#             data, else the no-arm companion + its MLB anchor scales)
#   Loc+    — pipeline_locplus.compute_loc_plus with MLB pickle pitches as the
#             baseline/pool and the scratch pitchers keyed under 'AAA' (scored
#             against MLB surfaces, excluded from the (mu, sigma) pool)
#   RV/xRV  — pipeline_compute.compute_stats / compute_xrv with the same
#             count-anchoring offsets the leaderboard uses
#   nVAA/nHAA — metadata vaaRegressions / haaRegressions applied to the
#             scratch pitches' mean VAA/HAA + plate coords per pitch type
#   bubbles — pitcher-level stats ranked against pitcher_leaderboard_rs.json
#             (interpolation: fraction below + half ties, same as
#             compute_percentile_ranks_with_aaa's interp path)
# ═══════════════════════════════════════════════════════════════

# Pitcher-level stats whose percentile is inverted (lower = better for the
# pitcher). Mirrors PITCHER_ALL_INVERT in process_data for the bubble stats.
_SCRATCH_INVERT_PITCHER = {'bbPct', 'xwOBA', 'xwOBAcon', 'hardHitPct', 'barrelPctAgainst', 'babip'}
# Bubble-panel stats we compute and rank (everything BUBBLE_COLUMNS reads).
_SCRATCH_POOL_STATS = ['xRunValue', 'xRv100', 'xwOBA', 'kPct', 'bbPct', 'kbbPct',
                       'swStrPct', 'chasePct', 'izWhiffPct', 'twoStrikeWhiffPct',
                       'xwOBAcon', 'hardHitPct', 'barrelPctAgainst', 'gbPct', 'babip',
                       'fbVelo', 'extension', 'stuffScore', 'locPlus',
                       'izPct', 'fpsPct']
# The ERA and hdERA tiles rank in the same pool; the card fills those two values
# in main(), after the context, so they are pooled here but ranked there.
_SCRATCH_LINE_STATS = ('era', 'hdERA')


def _normalize_scratch_pitch(row):
    """Sheet row → pipeline-format pitch dict. Mirrors
    pipeline_fetch.read_pitches_from_sheet: blanks → None, Barrel recompute
    fallback, plus the InZone recompute the pipeline applies in process_data
    (the scratch tab has no InZone column). Movement has NO fallback — see
    read_pitches_from_sheet."""
    from pipeline.utils import compute_in_zone, is_barrel
    p = {k: (None if v == '' else v) for k, v in row.items()}
    # Neutral-environment metrics: the same swap the pipeline read does (adjusted under the
    # plain column name, tracked under <column>_raw). A corpus row arrives already swapped.
    from pipeline import neutral_move as _NM
    if 'Velocity' + _NM.RAW_SUFFIX not in p and all(x in p for x in _NM.X_METRIC_COLUMNS):
        _NM.swap_in_neutral_metrics(p)
    if not p.get('Barrel'):
        p['Barrel'] = '6' if is_barrel(sf(p.get('ExitVelo')), sf(p.get('LaunchAngle'))) else ''
    p['InZone'] = compute_in_zone(p)
    return p


def half_up(v):
    """Whole-number display of a + stat: 0.5 rounds UP (2026-09-24, per Wally),
    the site's Math.round. Python's round() rounds half to EVEN, so a card
    showed 116.5 as 116 while the site showed 117. Display only: the
    per-pitch atoms stay int(round()) because they must equal the Sheets
    integers CI writes."""
    return int(math.floor(v + 0.5))


def usage_pcts(counts, decimals=0, total=None):
    """Usage percents that add up: {key: count} -> {key: percent} at `decimals`,
    by largest remainder (2026-11-17, per Wally: a usage column read 101%).
    Rounding each share on its own lets the column sum to 99 or 101. Each share
    is floored to the display unit, and the units still owed go to the largest
    remainders (ties to the larger count, then the key), so every value stays
    within one unit of its exact share. `total` defaults to the sum of counts;
    a larger total (pitches with no type) owes the rounded share of the listed
    keys, which is 100 whenever every pitch has a type."""
    if not counts:
        return {}
    tot = total if total else sum(counts.values())
    if not tot:
        return {k: 0.0 for k in counts}
    scale = 10 ** decimals
    exact = {k: c / tot * 100 * scale for k, c in counts.items()}
    units = {k: int(math.floor(v)) for k, v in exact.items()}
    owed = int(math.floor(sum(exact.values()) + 0.5)) - sum(units.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - units[k]), -counts[k], str(k)))[:max(owed, 0)]:
        units[k] += 1
    return {k: u / scale for k, u in units.items()}


def _stuff_rank_key(v):
    """Stuff+ ranks on the 1-decimal value it always ranked on; the stored
    and computed values carry full precision for display only."""
    return None if v is None else round(v, 1)


PAST_HDWAR_PATH = os.path.join(os.path.dirname(METADATA_PATH), 'past_pitcher_hdwar_rs.json')


def _past_hdwar(mlb_id, pitches, outs):
    """{'hWAR', 'hWAR_pctl', ...} of an earlier MLB season when the card holds the pitcher's
    WHOLE regular season of that year, else None with the reason printed. hdWAR is a season
    total, so a part of a season gets none; whole means the box outs equal his official outs.
    The value and the rank are on that season's own league (scripts/builders/build_past_hdwar.py)."""
    yrs = {str(p.get('Game Date', ''))[:4] for p in pitches}
    if len(yrs) != 1 or mlb_id is None:
        return None
    yr = yrs.pop()
    if not os.path.exists(PAST_HDWAR_PATH):
        print("  hdWAR left off: data/past_pitcher_hdwar_rs.json is missing. "
              "Rebuild it: .venv/bin/python scripts/builders/build_past_hdwar.py")
        return None
    with open(PAST_HDWAR_PATH) as f:
        season = json.load(f).get(yr)
    if season is None:
        return None      # the live season, or a season the builder does not cover
    rec = season.get(str(int(mlb_id)))
    if rec is None or rec['outs'] != outs:
        print(f"  hdWAR left off: the card holds {outs} outs, his {yr} season has "
              f"{rec['outs'] if rec else 'no'} outs. It shows on a whole-season card only.")
        return None
    print(f"  {yr} hdWAR {rec['hWAR']} ({rec['hWAR_pctl']} pctl in his {yr} role pool)")
    return rec


def _rank_in_mlb_pool(val, sorted_pool, invert=False):
    """Percentile of val against a sorted MLB value pool — the interpolation
    path of pipeline_compute.compute_percentile_ranks_with_aaa (fraction
    below + half ties, rounded, clamped)."""
    if val is None or len(sorted_pool) < 2:
        return None
    import bisect
    below = bisect.bisect_left(sorted_pool, val)
    above = bisect.bisect_right(sorted_pool, val)
    pctl = max(0, min(100, round((below + 0.5 * (above - below)) / len(sorted_pool) * 100)))
    # Savant's 1-100 range, floored after the inversion (pipeline.compute.floor_pctls).
    return max(1, 100 - pctl if invert else pctl)


def _scratch_mlb_pool_rows(rows):
    """MLB percentile pool from leaderboard rows: one row per player (a
    combined 2TM/3TM row replaces its per-team stints), ROC/AAA rows excluded.
    Mirrors compute_percentile_ranks_with_aaa's pool construction."""
    from pipeline.utils import AAA_TEAMS

    def _pkey(r):
        mid = r.get('mlbId')
        if mid is not None and mid != '':
            return 'id:' + str(mid)
        return 'nm:' + (r.get('pitcher') or '')

    combined = {_pkey(r) for r in rows if str(r.get('team', '')).endswith('TM')}
    out = []
    for r in rows:
        t = str(r.get('team', ''))
        if t in AAA_TEAMS:
            continue
        if not t.endswith('TM') and _pkey(r) in combined:
            continue
        out.append(r)
    return out


# Stuff+ shrinkage for DAILY (single-game) cards. Season/scratch-season cards
# use train_stuff.K_SHRINK, which is 0 since the 2026-07-18 coherent canon
# (every displayed grade is a plain mean of per-pitch integer atoms). Stuff+
# grades pitch SHAPES, which stabilize in ~10 pitches, so a daily card grades
# the shapes he actually threw — the number moves game-to-game (Wally's
# "grade today's shapes").
# Window cards (single game / date range / scratch) show the PLAIN AVERAGE
# of per-pitch grades — no shrink (2026-07-18, per Wally: 'card should be
# average'). k=0 makes _scratch_stuff_scores' unit value exactly the mean
# of the per-pitch grades on the same scale as the Sheets grade columns.
K_SHRINK_DAILY = 0


def _scratch_stuff_scores(norm_by_pitcher, k_shrink=None, shift=None, cont_out=None):
    """Stuff+ for scratch pitchers, at whatever config the LOCAL bundle
    carries (the bundle stores its version; the guard below requires it to
    equal train_stuff.BUNDLE_VERSION, since 2026-09-02). The
    feature transforms live inside train_stuff.build_df, so this path picks
    them up automatically — the guard below only enforces that the local
    bundle matches the current feature set (a stale bundle would score
    transformed features with models trained on different ones, silently
    drifting every grade).
    Full model when the pitcher has any
    arm angle after the fills (his own average in build_df, then his
    prior-season slot from the bundle's arm_prior, v16); otherwise the
    no-arm companion model anchored to its MLB (no-arm) scales, exactly as
    train_stuff.main() grades such a pitch. k_shrink overrides the season K_SHRINK
    (used lightly for daily cards). shift is the AAA ruler's {pitch type: AAA mean
    - 100}, taken off before rounding; cont_out, when a dict, collects each
    pitch's unrounded MLB-anchored grade by PitchID (the AAA pool builder)."""
    import pickle as _pickle
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    import stuff_plus.train_stuff as _sv

    # The bundle lives INSIDE stuff_plus/, not at the repo root — two
    # different directories, and conflating them is what silently dropped
    # the Stuff+ column from every card on 2026-08-15 (the FileNotFoundError
    # is swallowed by the caller's except, so the card just renders without
    # the column). Keep these two paths visibly distinct.
    _bundle_path = os.path.join(_repo_root, 'stuff_plus', 'stuff_models.pkl')
    with open(_bundle_path, 'rb') as f:
        bundle = _pickle.load(f)
    if (any(f not in bundle.get('features', [])
            for f in ('cross', 'height', 'is_lhp'))
            or bundle.get('version') != _sv.BUNDLE_VERSION):
        raise RuntimeError(
            f"stuff_models.pkl is version {bundle.get('version')!r}; the "
            f"trainer expects {_sv.BUNDLE_VERSION!r} — its models trained on "
            'different features/clips than build_df now emits (v14.1 kept the '
            "'v14' string, so a feature-name check alone passed a pre-clip "
            'bundle for ten days). Refresh it from the latest-data release:'
            '\n  curl -sfL https://github.com/'
            'wjhuron/Huronalytics/releases/download/latest-data/'
            'stuff_models.pkl.gz | gunzip -c > '
            'stuff_plus/stuff_models.pkl')
    # the version guard above checks the config; this checks the DATA: a
    # retrain keeps the version, so an old local bundle passed every guard
    # while scoring ~2.5 points per pitch off the site (2026-09-11 to 09-23)
    _sv.check_bundle_fresh(bundle)

    print(f"  [scratch] Stuff+ bundle {bundle.get('version', '?')} "
          f"(trained through {bundle.get('trained_through', '?')})")
    all_pitches = [p for pl in norm_by_pitcher.values() for p in pl]
    # v15: no kinematics sidecar (kin_eff__ff retired 2026-09-02).
    df = _sv.build_df(all_pitches)
    # v16 arm-angle chain, the same as train_stuff.main: prior-season slot
    # from the bundle's table, then (below) the no-arm companion for a
    # pitcher who still has none
    df = _sv.fill_arm_prior(df, bundle.get('arm_prior'))
    overall, per_pt, atoms_by_pid = {}, {}, {}
    if not len(df):
        return overall, per_pt, atoms_by_pid

    # COHERENT CANON (2026-07-18): window values are plain averages of the
    # per-pitch INTEGER atoms — the same integers written to the Sheets grade
    # columns — so AVERAGEIF over the sheet reproduces the card to the digit.
    # k_shrink is accepted for call-site compat and ignored (always 0).
    import numpy as _np
    # The AAA ruler subtracts the type's AAA mean (less 100) BEFORE the atom is
    # rounded, so a AAA card's atoms average 100 per type as an MLB card's do.
    _shift = shift or {}

    def _atom(r, scale, pt=None, pid=None):
        if not scale:
            return None
        mu, sd = scale.get('mu'), scale.get('sd')
        if mu is None or sd is None or not sd > 0:
            return None
        cont = 100 + _sv.K_SCALE * (r - mu) / sd
        if cont_out is not None and pid:
            cont_out[str(pid)] = cont
        return int(round(cont - _shift.get(pt, 0.0)))

    # Model rule (2026-11-29, per Wally): every grade is out of sample.
    #   pitcher in a training fold (he has 2026 MLB training rows): the fold
    #     model that held him out, at every level. It is the pipeline's rule
    #     for his MLB rows, so those atoms match the sheet.
    #   pitcher in NO fold: the full model. No model saw his 2026 results, and
    #     it is the model CI grades ROC / AAA / NEW rows with, so a pure
    #     minor-league pitcher matches the sheet (99.8% of pitches).
    # CI takes the same rule for ROC / AAA / NEW rows (train_stuff.main,
    # _roc_predict). Before it, CI graded those rows with the full model, which
    # saw a fold pitcher's MLB results: on 485 Triple-A pitchers the gap to his
    # own fold followed his MLB luck (r .40, SE .04; mean abs .56 points).
    # Since v21 CI takes it for the MLB rows of a pitcher newer than the bundle
    # too (fold 0 before), and both find the fold by MLB id (FoldLookup).
    _fold_of = _sv.bundle_folds(bundle)
    # the anchor scales CI graded the Sheets column with (live, re-derived
    # every run), not the bundle's retrain-day ones, which left 11% of atoms
    # one point off the sheet (2026-09-23)
    _league, _na_league = _sv.live_scales(bundle)
    for pitcher, sub in df.groupby('pitcher'):
        _fi = _fold_of.get(pitcher, sub['team'].iloc[-1])
        # after the fills, not the raw sheet column: a pitcher with a
        # prior-season slot is scored by the full model, as in CI
        has_arm = bool(sub['arm_angle'].notna().any())
        if has_arm:
            _fms = bundle.get('fold_models') or []
            model = _fms[_fi] if _fi is not None and _fi < len(_fms) else bundle['model']
            X = _sv.design(sub).reindex(columns=bundle['features'], fill_value=0)
            pt_scale = _league
        else:
            _fms = bundle.get('fold_models_na') or []
            model = _fms[_fi] if _fi is not None and _fi < len(_fms) else bundle['model_na']
            na_cols = model.get_booster().feature_names
            X = _sv.design(sub, bundle['noarm_feats']).reindex(columns=na_cols, fill_value=0)
            pt_scale = _na_league
        raw = -model.predict(X)
        sub = sub.reset_index(drop=True)
        atoms_all = []
        for pt in sub['pitch_type'].unique():
            mask = (sub['pitch_type'] == pt).values
            atoms = [a for a in (_atom(float(r), pt_scale.get(pt), pt) for r in raw[mask])
                     if a is not None]
            if atoms:
                per_pt[(pitcher, pt)] = round(float(_np.mean(atoms)), 1)
                atoms_all.extend(atoms)
        # per-pitch atoms by PitchID — the fallback source when a sheet row's
        # grade cells are still blank (fresh game before the pipeline ran)
        for _pid, _pt3, _r in zip(sub['pid'], sub['pitch_type'], raw):
            _a = _atom(float(_r), pt_scale.get(_pt3), _pt3, _pid)
            if _pid and _a is not None:
                atoms_by_pid[str(_pid)] = _a
        overall[pitcher] = (round(float(_np.mean(atoms_all)), 1)
                            if atoms_all else None)
    return overall, per_pt, atoms_by_pid


_HRFB_PU_POOLS = None      # lazy all-MLB pools for the HR/FB% + PU% bubbles


def _hrfb_pu_pools():
    """All-MLB per-pitcher HR/FB% and PU% value pools for the bubble
    percentiles (min 20 FB / 50 BIP; the all-MLB pool convention). Reuses
    the scratch context's pickle when it is already loaded."""
    global _HRFB_PU_POOLS
    if _HRFB_PU_POOLS is not None:
        return _HRFB_PU_POOLS
    import pickle as _pickle
    from collections import defaultdict as _dd
    try:
        if _MLB_PICKLE_CACHE is not None:
            _mlb = _MLB_PICKLE_CACHE
        else:
            with open(os.path.join(os.path.dirname(METADATA_PATH),
                                   'all_pitches_rs_cache.pkl'), 'rb') as f:
                _all = _pickle.load(f)
            _mlb = [p for p in _all if p.get('_source') == 'MLB']
        acc = _dd(lambda: [0, 0, 0, 0])   # fb, hr, pu, bip
        for p in _mlb:
            if p.get('Description') != 'In Play':
                continue
            bb = str(p.get('BBType') or '')
            if not bb or bb.startswith('bunt'):
                continue
            a = acc[p.get('Pitcher')]
            a[3] += 1
            if bb == 'fly_ball':
                a[0] += 1
                # strict conditional: fly-ball HRs only (matches
                # _batted_ball_line)
                if p.get('Event') == 'Home Run':
                    a[1] += 1
            elif bb == 'popup':
                a[2] += 1
        _HRFB_PU_POOLS = {
            'hrfb': sorted(a[1] / a[0] * 100 for a in acc.values()
                           if a[0] >= 20),
            'pu': sorted(a[2] / a[3] * 100 for a in acc.values()
                         if a[3] >= 50),
        }
    except Exception as _e:
        print(f"  WARNING: HR/FB-PU pools unavailable ({_e})")
        _HRFB_PU_POOLS = {}
    return _HRFB_PU_POOLS


def _pctl_of(value, pool, invert=False):
    """Percentile of value in a sorted pool; invert for lower-is-better."""
    import bisect
    if not pool:
        return None
    pct = bisect.bisect_left(pool, value) / len(pool) * 100
    return max(1, round(100 - pct if invert else pct))   # Savant's 1-100 range


_MLB_PICKLE_CACHE = None   # module-level: load the 382k-pitch pickle once per process
_ARM_LOOKUP_CACHE = None   # {(pitcher, pitch type) -> mean AA}, ALL levels


def _build_arm_lookup(all_pitches):
    """Per-pitcher arm-angle averages from the FULL pitch cache — MLB *and*
    ROC/AAA. Built before the MLB filter below precisely because the MiLB rows
    are the point: a debut arm has no MLB history to average."""
    pt_acc, all_acc = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0])
    for p in all_pitches:
        aa = sf(p.get('ArmAngle'))
        if aa is None:
            continue
        nm, pt = p.get('Pitcher'), p.get('Pitch Type')
        if not nm:
            continue
        if pt:
            a = pt_acc[(nm, pt)]; a[0] += aa; a[1] += 1
        a = all_acc[nm]; a[0] += aa; a[1] += 1
    return {'pt': {k: v[0] / v[1] for k, v in pt_acc.items() if v[1]},
            'all': {k: v[0] / v[1] for k, v in all_acc.items() if v[1]}}


def _backfill_arm_angle(norm_by_pitcher, lookup):
    """Fill missing ArmAngle from the pitcher's own history, per pitch type
    first, then his overall average.

    WHY THIS EXISTS. ArmAngle arrives ~2 days after a game via the Savant
    supplement, and train_stuff.build_df already fills gaps from the
    pitcher's own average — but only from the frame it is handed. A daily card
    hands it ONE game, so a debut or callup has nothing to average and drops to
    the no-arm companion model. His MiLB arm angle is sitting right there in
    the cache (ROC is 96-97% populated since the minors Statcast backfill), and
    arm angle is near-constant per pitcher, so his own ROC average is
    essentially the real value. Replaced by the actual number once the
    supplement lands.

    Per pitch type matters: a pitcher can vary a lot by type (Jackson Kent's
    ROC CU sits at 50.3 degrees against 33.7 for his CH), so his overall
    average would misstate both ends.
    """
    if not lookup:
        return 0
    filled, by_src = 0, defaultdict(int)
    for nm, pl in norm_by_pitcher.items():
        for p in pl:
            if sf(p.get('ArmAngle')) is not None:
                continue
            v = lookup['pt'].get((nm, p.get('Pitch Type')))
            src = 'pitch type'
            if v is None:
                v = lookup['all'].get(nm)
                src = 'pitcher avg'
            if v is not None:
                p['ArmAngle'] = round(v, 2)
                filled += 1
                by_src[(nm, src)] += 1
    if filled:
        print(f"  [ctx] arm-angle backfill: {filled} pitches filled from cached "
              f"history (incl. MiLB)")
        for (nm, src), n in sorted(by_src.items()):
            print(f"        {nm}: {n} from his {src} average")
    return filled


# ── Past-season ruler (2026-12-03, per Wally) ─────────────────────────────
# A card whose MLB pitches are all from one past season (2021-2025) reads on THAT season: the
# percentile pools, the tints, the league averages, Loc+ (the season's own location values),
# Stuff+ (a model fitted on every other season, 100 = that season's average), Pitcher+ and
# hdERA. install_season puts the season's own pitches where _load_mlb_pickle keeps the live
# ones, so every pool function below builds the past league with the code it already has.
# Unchanged on purpose: the expected-movement models (one fixed model), the weather adjustment,
# the shrinkage constants and the formula weights.
SEASON_POOL_DIR = os.path.join(os.path.dirname(METADATA_PATH), '_season_pools')
SEASON_POOL_YEARS = frozenset({'2021', '2022', '2023', '2024', '2025'})
SEASON_POOL_CMD = 'PYTHONHASHSEED=0 .venv/bin/python scripts/builders/build_season_pools.py'
_SEASON_POOL = None        # the installed past season's pool_{Y}.json, or None (the live season)


def install_season(year, rows=None, guts=None):
    """Make a past season the league of this process; None brings the live season back. Every
    cache built from the pitch pickle is cleared, because NEW makes several cards in one run.
    rows and guts are passed only by the builder, which runs before pool_{Y}.json exists."""
    global _MLB_PICKLE_CACHE, _ARM_LOOKUP_CACHE, _XRV_ANCHOR_CACHE, _XRV_EST_CACHE, _SEASON_POOL
    global _SOCIAL_NOTE_POOLS, _SOCIAL_TINT_POOLS, _SOCIAL_LOC_POOLS, _SOCIAL_EXT_POOL
    global _SOCIAL_XWC_POOLS, _SOCIAL_XRV_POOLS, _HRFB_PU_POOLS, GUTS_LG_WOBA, GUTS_WOBA_SCALE
    _SOCIAL_TINT_POOLS = _SOCIAL_XWC_POOLS = _SOCIAL_XRV_POOLS = _HRFB_PU_POOLS = None
    if year is None and _SEASON_POOL is None:
        return
    _MLB_PICKLE_CACHE = _ARM_LOOKUP_CACHE = _XRV_ANCHOR_CACHE = _XRV_EST_CACHE = None
    _SOCIAL_NOTE_POOLS = _SOCIAL_LOC_POOLS = _SOCIAL_EXT_POOL = _SEASON_POOL = None
    if year is None:
        GUTS_LG_WOBA, GUTS_WOBA_SCALE = _load_guts()
        return
    import pickle as _pickle
    if rows is None:
        paths = {k: os.path.join(SEASON_POOL_DIR, f'{k}_{year}.{x}')
                 for k, x in (('pitches', 'pkl'), ('stuff', 'pkl'), ('pool', 'json'))}
        gone = [p for p in paths.values() if not os.path.exists(p)]
        if gone:
            sys.exit(f'{year} ruler: {", ".join(gone)} missing. Build the season, one stage after the other '
                     f'(rows, stuff, pool): {SEASON_POOL_CMD} rows {year}')
        with open(paths['pool']) as f:
            _SEASON_POOL = json.load(f)
        with open(paths['stuff'], 'rb') as f:
            _SEASON_POOL['stuff'] = _pickle.load(f)
        with open(paths['pitches'], 'rb') as f:
            rows = _pickle.load(f)
        guts = _SEASON_POOL['meta']['guts']
        print(f"  {year} ruler: {len(rows)} pitches, {len(_SEASON_POOL['qualified'])} pitchers in the percentile pool "
              f"(built {_SEASON_POOL['meta']['built']})")
    GUTS_LG_WOBA, GUTS_WOBA_SCALE = guts
    _MLB_PICKLE_CACHE, _ARM_LOOKUP_CACHE = rows, _build_arm_lookup(rows)


def _season_stuff_scores(norm_by_pitcher, cont_out=None):
    """Stuff+ of a past-season card: that season's own held-out model and anchor scales. PlateZ goes
    to the midpoint plane first (Savant's MLB values are on the front plane through 2025), on copies."""
    import stuff_plus.train_stuff as _sv
    import numpy as _np
    B = _SEASON_POOL['stuff']
    if B['version'] != _sv.BUNDLE_VERSION:
        raise RuntimeError(f"stuff_{B['season']}.pkl is {B['version']}, the trainer is {_sv.BUNDLE_VERSION}. Rebuild the "
                           f"season: {SEASON_POOL_CMD} stuff {B['season']}, then the same with pool")
    cp = [dict(p) for pl in norm_by_pitcher.values() for p in pl]
    df = _sv.fill_arm_prior(_sv.build_df(_sv.prior_to_midpoint(cp)), B['arm'])
    overall, per_pt, atoms = {}, {}, {}
    no_arm = df['arm_angle'].isna()
    if no_arm.any():
        print(f"  Stuff+ left off {int(no_arm.sum())} pitches with no arm angle ({B['season']} has no no-arm model)")
        df = df[~no_arm].reset_index(drop=True)
    if not len(df):
        return overall, per_pt, atoms
    raw = -B['model'].predict(_sv.design(df).reindex(columns=B['features'], fill_value=0).astype('float32'))
    by, by_pt = defaultdict(list), defaultdict(list)
    for who, pt, pid, v in zip(df['pitcher'], df['pitch_type'], df['pid'], raw):
        sc = B['scales'].get(pt)
        if not sc or not sc['sd'] > 0:
            continue
        c = 100 + _sv.K_SCALE * (float(v) - sc['mu']) / sc['sd']
        if cont_out is not None:
            cont_out[str(pid)] = c
        a = atoms[str(pid)] = int(round(c))
        by[who].append(a)
        by_pt[(who, pt)].append(a)
    overall = {k: round(float(_np.mean(v)), 1) for k, v in by.items()}
    per_pt = {k: round(float(_np.mean(v)), 1) for k, v in by_pt.items()}
    return overall, per_pt, atoms


def _install_season_pools(ctx):
    """The past season's percentile pools, angle regressions, Pitcher+ baseline and league averages."""
    sp = _SEASON_POOL
    q = [sp['pitchers'][str(k)] for k in sp['qualified']]
    ctx['pitcher_pools'] = {
        s: sorted(v for v in ((_stuff_rank_key(r.get(s)) if s == 'stuffScore' else r.get(s)) for r in q) if v is not None)
        for s in list(_SCRATCH_POOL_STATS) + list(_SCRATCH_LINE_STATS)}
    ctx['pitcher_plus_pool'] = sorted(r['pitcherPlus'] for r in q if r.get('pitcherPlus') is not None)
    ctx['pitcher_plus_base'] = {k: tuple(v) for k, v in sp['pitcherPlusBase'].items()}
    pools = defaultdict(lambda: defaultdict(list))
    for types in sp['pitchTypes'].values():
        for pt, d in types.items():
            for s in ('velocity', 'nVAA', 'stuffScore', 'locPlus'):
                v = _stuff_rank_key(d.get(s)) if s == 'stuffScore' else d.get(s)
                if v is not None:
                    pools[pt][s].append(round(v, 1) if s == 'velocity' else v)
    ctx['pitch_pools'] = {pt: {s: sorted(v) for s, v in d.items()} for pt, d in pools.items()}
    ctx['vaa_reg'], ctx['haa_reg'] = sp['vaaRegressions'], sp['haaRegressions']
    ctx['league_avgs'], ctx['overall_avgs'] = sp['leagueAverages'], sp['pitcherLeagueAverages']
    if sp.get('gameHome') and sp.get('parkFactors'):
        ctx['park_dev_of'] = park_dev_lookup(sp['gameHome'], sp['parkFactors'])
    else:
        print(f"  WARNING: pool_{sp['meta']['season']}.json has no park table, so Pitcher+ reads raw xRV. "
              f"Rebuild it: {SEASON_POOL_CMD} pool {sp['meta']['season']}")


def park_dev_lookup(game_home, park_factors):
    """p -> parkFactor/100 - 1 for the home park of the pitch's game, or None. The game is the row's
    _gamePk (season pool rows) or the PitchID prefix (sheet rows); the exposure rule is
    apply_park_adjustment's in pipeline/pitcherplus.py."""
    def dev(p):
        g = p.get('_gamePk')
        if g is None:
            s = str(p.get('PitchID') or '')
            g = s.split('_', 1)[0] if '_' in s else None
        h = game_home.get(str(g)) if g is not None else None
        f = park_factors.get(str(h)) if h is not None else None
        return None if f is None else f / 100.0 - 1.0
    return dev


def _load_mlb_pickle():
    """MLB pitches from the season pickle, loaded once per process. Also
    builds the all-levels arm-angle lookup, which needs the rows BEFORE
    the MLB filter (see _build_arm_lookup)."""
    global _MLB_PICKLE_CACHE, _ARM_LOOKUP_CACHE
    import pickle as _pickle
    if _MLB_PICKLE_CACHE is None or _ARM_LOOKUP_CACHE is None:
        print("  [ctx] Loading MLB pitch pickle for league baselines...")
        with open(os.path.join(os.path.dirname(METADATA_PATH), 'all_pitches_rs_cache.pkl'), 'rb') as f:
            _all = _pickle.load(f)
        _ARM_LOOKUP_CACHE = _build_arm_lookup(_all)
        _MLB_PICKLE_CACHE = [p for p in _all if p.get('_source') == 'MLB']
    return _MLB_PICKLE_CACHE


_XRV_ANCHOR_CACHE = None   # (count_offsets, bip_count_means) from the pickle


def _xrv_anchors():
    """The leaderboard's xRV count anchoring (pipeline.compute.compute_xrv
    arguments), built once from the MLB pickle. Every card xRV goes through
    these so a pooled per-type value reproduces the shipped xRv100."""
    global _XRV_ANCHOR_CACHE
    if _XRV_ANCHOR_CACHE is None:
        from pipeline.compute import build_bip_count_means
        from pipeline.sdplus import build_bip_count_offsets
        mlb = _load_mlb_pickle()
        co = build_bip_count_offsets(mlb, GUTS_LG_WOBA, GUTS_WOBA_SCALE)
        _XRV_ANCHOR_CACHE = (co, build_bip_count_means(mlb, GUTS_LG_WOBA,
                                                       GUTS_WOBA_SCALE, co))
    return _XRV_ANCHOR_CACHE


# ── Same-day xRV estimate (2026-09-10, per Wally) ─────────────────────────
# xRV needs two Savant supplement columns the morning backfill fills: RunExp
# on every pitch and xwOBA on balls in play. A card rendered before that
# backfill has neither. These tables stand in from feed-only columns:
#   RunExp <- league mean by (count, description, terminal event) off
#             contact, and by (count, event, outs, batted-ball type) on a
#             ball in play
#   xwOBA  <- league mean by (exit velo 2 mph bin, launch angle 4 deg bin)
# Validated on 2026 MLB pitches, tables fit on the first half of the season
# and scored on the second (scratch daily_col_screen.py, 2026-09-10):
# r .977 per non-BIP pitch, r .981 per BIP; summed per outing x pitch type
# r .980 with the Savant xRV, mean |err| 0.10 runs; per outing r .978,
# 0.14 runs. The bin widths are the screen's; a sweep is owed before any
# use beyond the pre-backfill gap.
# The ball-in-play RunExp fill is from 2026-09-21 (per Wally). Until then
# a ball in play got xwOBA only, so RV on a pre-backfill card summed the
# takes, whiffs and fouls and omitted every hit and out on contact: Herz
# 2026-09-21 printed 4 ER at RV +0.4, changeup RV 0.0 against xRV -1.4.
# Its key was swept over every scrape-time field (Runners is a supplement
# column and cannot enter) in scripts/research/cards/
# xrv_estimate_bip_runexp_key.py, nine replicates (both half-seasons and
# leave-one-month-out), per outing x type mean |err| on the held-out side:
# event alone .127 runs, + count .090, + outs .067, + batted-ball type
# .064, each step 9/9; per BIP r .986. That is the full field set, so it
# is best on an exhaustive grid, not an interior optimum. A key the fit
# never saw (0.3% of balls in play) falls back to the event mean, then the
# league BIP mean, the chain the sweep scored.
# The fill touches ONLY pitches that lack the real column, so a backfilled
# game renders the Savant value untouched and the next-day rerun
# self-corrects, the way Pitching+ already does.
XRV_EST_EV_BIN = 2.0      # mph
XRV_EST_LA_BIN = 4.0      # degrees
_XRV_EST_TERMINAL = frozenset({'Strikeout', 'Walk', 'Hit By Pitch',
                               'Strikeout Double Play'})
_XRV_EST_CACHE = None


def _xrv_est_keys(p):
    """(RunExp table key, xwOBA table key or None) for one pitch.

    Off contact the RunExp key is (count, description, terminal event), the
    event one of _XRV_EST_TERMINAL or ''. On a ball in play it is (count,
    'In Play', event, outs, batted-ball type); the two shapes never collide
    because only a ball in play carries the 'In Play' description."""
    if p.get('Description') == 'In Play':
        rk = (str(p.get('Count') or ''), 'In Play', str(p.get('Event') or ''),
              str(p.get('Outs') if p.get('Outs') not in (None, '') else ''),
              str(p.get('BBType') or ''))
    else:
        ev = p.get('Event') if p.get('Event') in _XRV_EST_TERMINAL else ''
        rk = (str(p.get('Count') or ''), str(p.get('Description') or ''), ev)
    xk = None
    _ev, _la = sf(p.get('ExitVelo')), sf(p.get('LaunchAngle'))
    if _ev is not None and _la is not None:
        xk = (math.floor(_ev / XRV_EST_EV_BIN), math.floor(_la / XRV_EST_LA_BIN))
    return rk, xk


def _xrv_estimate_tables():
    global _XRV_EST_CACHE
    if _XRV_EST_CACHE is None:
        rv_acc, xw_acc = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0])
        rv_ev_acc = defaultdict(lambda: [0.0, 0])   # ball in play, by event
        rv_bip_glob, xw_glob = [0.0, 0], [0.0, 0]
        for p in _load_mlb_pickle():
            is_bip = p.get('Description') == 'In Play'
            rk, xk = _xrv_est_keys(p)
            rv = sf(p.get('RunExp'))
            if rv is not None:
                a = rv_acc[rk]; a[0] += rv; a[1] += 1
                if is_bip:
                    b = rv_ev_acc[rk[2]]; b[0] += rv; b[1] += 1
                    rv_bip_glob[0] += rv; rv_bip_glob[1] += 1
            if is_bip:
                xw = sf(p.get('xwOBA'))
                if xw is not None and xk is not None:
                    a = xw_acc[xk]; a[0] += xw; a[1] += 1
                    xw_glob[0] += xw; xw_glob[1] += 1
        _XRV_EST_CACHE = {
            'rv': {k: s / n for k, (s, n) in rv_acc.items()},
            'rv_ev': {k: s / n for k, (s, n) in rv_ev_acc.items()},
            'rv_bip_glob': (rv_bip_glob[0] / rv_bip_glob[1]) if rv_bip_glob[1] else None,
            'xw': {k: s / n for k, (s, n) in xw_acc.items()},
            'xw_glob': (xw_glob[0] / xw_glob[1]) if xw_glob[1] else None,
        }
        _n_bip = sum(1 for k in _XRV_EST_CACHE['rv'] if k[1] == 'In Play')
        print(f"  [ctx] xRV estimate tables: {len(_XRV_EST_CACHE['rv'])} "
              f"RunExp cells ({_n_bip} on contact), "
              f"{len(_XRV_EST_CACHE['xw'])} EVxLA cells")
    return _XRV_EST_CACHE


def _xrv_fill_estimates(pitches):
    """Copies of the pitch dicts with a missing RunExp (every pitch) or a
    missing xwOBA (ball in play) filled from the estimate tables. Returns
    (filled_list, n_filled), a pitch counted once however many columns it
    took. Pitches that already carry the real column are returned as-is,
    so a backfilled game is untouched."""
    # The pre-backfill state is a NON-BIP pitch without RunExp: the supplement
    # writes RunExp on 100% of pitches (measured on every 2026 date through
    # 09-09), so a backfilled game never trips this. A BIP without xwOBA is
    # NOT that state; Savant leaves ~1% of balls in play unpriced for good,
    # and compute_xrv prices those at the league count mean, the shipped
    # rule. Filling them here would mark a finished card as estimated
    # (Lord 2026-09-09: 1 of 32) and drift it from the leaderboard.
    if not any(sf(p.get('RunExp')) is None for p in pitches
               if p.get('Description') != 'In Play'):
        return pitches, 0
    tabs = None
    out, n_fill = [], 0
    for p in pitches:
        is_bip = p.get('Description') == 'In Play'
        need_rv = sf(p.get('RunExp')) is None
        need_xw = is_bip and sf(p.get('xwOBA')) is None
        if not (need_rv or need_xw):
            out.append(p)
            continue
        if tabs is None:
            tabs = _xrv_estimate_tables()
        rk, xk = _xrv_est_keys(p)
        q, filled = dict(p), False
        if need_xw:
            v = tabs['xw'].get(xk) if xk is not None else None
            if v is None and xk is not None:
                v = tabs['xw_glob']      # off-table EV/LA: league BIP mean
            # No EV/LA at all: leave it, compute_xrv prices the count mean.
            if v is not None:
                q['xwOBA'] = v; filled = True
        if need_rv:
            v = tabs['rv'].get(rk)
            if v is None and is_bip:
                # Unseen (count, event, outs, type): event mean, then league.
                v = tabs['rv_ev'].get(rk[2], tabs['rv_bip_glob'])
            if v is not None:
                q['RunExp'] = v; filled = True
        if filled:
            n_fill += 1
        out.append(q)
    return out, n_fill


def _social_xrv(plist, estimate=False):
    """Summed xRV in runs for a row of pitches, pitcher-positive, through the
    pipeline's compute_xrv with the league count anchors. estimate=True
    fills the supplement columns a pre-backfill game lacks (daily cards).
    Returns (xrv_runs or None, n_estimated)."""
    from pipeline.compute import compute_xrv
    co, bm = _xrv_anchors()
    ps, n_est = (_xrv_fill_estimates(plist) if estimate else (plist, 0))
    tot = compute_xrv(ps, GUTS_LG_WOBA, GUTS_WOBA_SCALE,
                      count_offsets=co, bip_count_means=bm)['xRunValue']
    return tot, n_est


def _social_rv(plist, estimate=False):
    """Summed ACTUAL run value in runs for a row of pitches, pitcher-positive:
    the sheet's RunExp summed over every pitch that carries one, the
    leaderboard's own runValue rule (pipeline.compute.compute_stats).
    estimate=True fills a pre-backfill game's missing RunExp on every pitch,
    balls in play included, from the same league tables the xRV estimate
    uses. Returns rv_runs or None."""
    ps, _n = (_xrv_fill_estimates(plist) if estimate else (plist, 0))
    vals = [v for v in (sf(p.get('RunExp')) for p in ps) if v is not None]
    return sum(vals) if vals else None


def _build_scratch_league_context(norm_by_pitcher, stuff_k_shrink=None, aaa=None,
                                  keep_cont=False):
    """Heavy one-time setup for scratch-tab / daily cards: MLB pickle baselines
    (Loc+ surfaces + norm pool, xRV count anchoring), Stuff+ scoring (bundle
    config via the bundle),
    leaderboard percentile pools, nVAA/nHAA regressions. stuff_k_shrink is
    passed through to Stuff+ scoring (light for daily cards).

    aaa is the AAA pitcher pool (load_aaa_pitcher_pool): every pool is swapped
    for its AAA twin, while Stuff+ and Loc+ stay on the MLB scale. keep_cont keeps
    the unrounded MLB-anchored grade of every pitch, for the pool builder and for
    the AAA-shifted pair that Pitcher+ scores."""
    from pipeline.locplus import compute_loc_plus

    t0 = time_module.time()
    ctx = {'norm_by_pitcher': norm_by_pitcher, 'aaa': aaa}

    mlb = _load_mlb_pickle()
    print(f"  [ctx] {len(mlb)} MLB pitches ready ({time_module.time()-t0:.0f}s)")

    # Must run BEFORE Stuff+ scoring: build_df only sees this window's pitches,
    # so a debut arm would otherwise fall to the no-arm companion model.
    _backfill_arm_angle(norm_by_pitcher, _ARM_LOOKUP_CACHE)

    # xRV count anchoring — same currency as the leaderboard's xRV.
    ctx['count_offsets'], ctx['bip_count_means'] = _xrv_anchors()

    # Pitching+ outing pool — this season's league distribution of single
    # outings, from the same pickle. None early season (pool < 100 outings
    # on any component); the grade then does not render.
    ctx['outing_pool'] = _build_outing_pool(mlb)
    print(f"  [ctx] Pitching+ outing pool: "
          f"{len(ctx['outing_pool']['pool']) if ctx['outing_pool'] else 0} outings")

    # Loc+ — the pipeline's own entry point. Scratch pitchers are keyed under
    # team 'AAA' so they score against the MLB surfaces but stay OUT of the
    # normalization (mu, sigma) pool, exactly like ROC pitchers.
    print("  [scratch] Building Loc+ surfaces + scoring MLB pool...")
    by_pitcher, by_pt = defaultdict(list), defaultdict(list)
    for p in mlb:
        k = (p.get('Pitcher'), p.get('PTeam'), p.get('Throws'))
        by_pitcher[k].append(p)
        by_pt[(k[0], k[1], p.get('Pitch Type'), k[2])].append(p)
    for name, plist in norm_by_pitcher.items():
        for p in plist:
            by_pitcher[(name, 'AAA', p.get('Throws'))].append(p)
            by_pt[(name, 'AAA', p.get('Pitch Type'), p.get('Throws'))].append(p)
    from pipeline.locplus import (group_of, LOC_SCALE_K, location_value,
                                  _is_scorable as _loc_scorable)
    loc_pr, loc_ptr, _, _loc_anchors = compute_loc_plus(
        mlb, by_pitcher, by_pt, GUTS_LG_WOBA, GUTS_WOBA_SCALE,
        return_anchors=True)
    # COHERENT CANON: window Loc+ = plain average of the per-pitch INTEGER
    # atoms (group-anchored — identical to the Sheets Loc+ cells), for both
    # the per-type rows and the overall value. No priors, no clip.
    _loc_S = _loc_anchors['surfaces']
    _loc_pt_anc = _loc_anchors['pt']
    def _loc_cont(p):
        # The unrounded MLB-anchored Loc+ of one pitch: the LOCATION value
        # (expected value minus the situation mean), as locplus._pitch_grade.
        if not _loc_scorable(p):
            return None
        anc = _loc_pt_anc.get(group_of(p))
        if not anc or anc[0] is None or not anc[1] or anc[1] <= 1e-12:
            return None
        v = location_value(p, _loc_S)
        if v is None:
            return None
        return 100.0 - LOC_SCALE_K * (v - anc[0]) / anc[1]

    def _loc_atom(p):
        # MLB scale on every card (2026-11-17, per Wally): the AAA ruler no longer
        # shifts the grade; it moves only percentiles, tints and Pitcher+.
        c = _loc_cont(p)
        return None if c is None else int(round(c))
    ctx['loc_atom_fn'] = _loc_atom   # per-pitch fallback for blank sheet cells
    ctx['loc_cont_fn'] = _loc_cont
    ctx['loc_group_fn'] = group_of
    ctx['loc_overall'], ctx['loc_pt'] = {}, {}
    for _nm, _plist in norm_by_pitcher.items():
        _by_type = defaultdict(list)
        for _p in _plist:
            _a = _loc_atom(_p)
            if _a is not None and _p.get('Pitch Type'):
                _by_type[_p['Pitch Type']].append(_a)
        _all = [a for arr in _by_type.values() for a in arr]
        if _all:
            ctx['loc_overall'][_nm] = round(sum(_all) / len(_all), 1)
        for _pt2, _arr in _by_type.items():
            ctx['loc_pt'][(_nm, _pt2)] = round(sum(_arr) / len(_arr), 1)
    print(f"  [scratch] Loc+ done ({time_module.time()-t0:.0f}s)")

    # Stuff+ at the local bundle's own version (enforced by the guard in
    # _scratch_stuff_scores, which also prints it).
    print("  [scratch] Scoring Stuff+...")
    try:
        ctx['stuff_cont_by_pid'] = {} if keep_cont else None
        (ctx['stuff_overall'], ctx['stuff_pt'],
         ctx['stuff_atoms_by_pid']) = (
            _season_stuff_scores(norm_by_pitcher, cont_out=ctx['stuff_cont_by_pid']) if _SEASON_POOL
            else _scratch_stuff_scores(
                norm_by_pitcher, stuff_k_shrink, shift=None,
                cont_out=ctx['stuff_cont_by_pid']))
    except (FileNotFoundError, RuntimeError):
        # A missing or version-stale bundle is an operator problem with a
        # known fix, not a data condition — raise it instead of rendering a
        # card that is silently missing its Stuff+ column. (2026-08-15: a
        # wrong bundle path hid behind the old blanket warning for a day.)
        raise
    except Exception as _e:
        print(f"  WARNING: Stuff+ scoring failed for scratch pitches: {_e}")
        ctx['stuff_overall'], ctx['stuff_pt'], ctx['stuff_atoms_by_pid'] = {}, {}, {}

    # Percentile pools from the leaderboard JSONs.
    _data_dir = os.path.dirname(METADATA_PATH)
    ctx['pitcher_pools'], ctx['pitch_pools'] = {}, {}
    try:
        with open(os.path.join(_data_dir, 'pitcher_leaderboard_rs.json')) as f:
            _raw_prows = json.load(f)
        # Savant's percentile qualifier (1.25 batters faced per team game), the
        # pool the shipped pitcher ranks use since 2026-11-05.
        from pipeline.utils import pctl_pool_rows
        with open(METADATA_PATH) as f:
            _tgp = json.load(f).get('teamGamesPlayed') or {}
        _prows = pctl_pool_rows(_raw_prows, 'pitcher', _tgp, True)
        for s in list(_SCRATCH_POOL_STATS) + list(_SCRATCH_LINE_STATS):
            vals = [(_stuff_rank_key(r.get(s)) if s == 'stuffScore' else r.get(s)) for r in _prows]
            ctx['pitcher_pools'][s] = sorted(v for v in vals if v is not None)
        # Pitcher+ ranks in the same Savant pool since 2026-11-06 (apply_pitcher_plus).
        ctx['pitcher_plus_pool'] = sorted(v for v in (r.get('pitcherPlus') for r in _prows)
                                          if v is not None)
        with open(os.path.join(_data_dir, 'pitch_leaderboard_rs.json')) as f:
            _plrows = _scratch_mlb_pool_rows(json.load(f))
        pt_pools = defaultdict(dict)
        by_type = defaultdict(list)
        for r in _plrows:
            by_type[r.get('pitchType')].append(r)
        for pt, rows in by_type.items():
            for s in ('velocity', 'nVAA', 'stuffScore', 'locPlus'):
                pt_pools[pt][s] = sorted(v for v in ((_stuff_rank_key(r.get(s)) if s == 'stuffScore'
                                                      else r.get(s)) for r in rows) if v is not None)
        ctx['pitch_pools'] = dict(pt_pools)
    except Exception as _e:
        print(f"  WARNING: could not build scratch percentile pools: {_e}")

    # nVAA / nHAA regressions from metadata.
    ctx['vaa_reg'], ctx['haa_reg'] = {}, {}
    ctx['pitcher_plus_base'] = None
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH) as f:
            _m = json.load(f)
        ctx['vaa_reg'] = _m.get('vaaRegressions') or {}
        ctx['haa_reg'] = _m.get('haaRegressions') or {}
        # Pitcher+ (mu, sigma) baseline published by pipeline_pitcherplus —
        # reshaped into the {key: (mu, sd), '_composite': (mu, sd)} form
        # score_row consumes, so scratch pitchers score on the exact league
        # standardization the leaderboard used.
        try:
            from pipeline.pitcherplus import COMPONENTS as _PP_COMPONENTS
            _ppb = _m.get('pitcherPlusBaseline') or {}
            _base = {c['key']: (c['mu'], c['sd'])
                     for c in _ppb.get('components', [])}
            _base['_composite'] = (_ppb['composite']['mu'],
                                   _ppb['composite']['sd'])
            if all(k in _base for k, _w, _k2 in _PP_COMPONENTS):
                ctx['pitcher_plus_base'] = _base
        except (KeyError, TypeError):
            print("  WARNING: metadata pitcherPlusBaseline missing/unreadable "
                  "— scratch cards will show Pitcher+ as —")

    if aaa:
        _install_aaa_pools(ctx, aaa)
    if _SEASON_POOL:
        _install_season_pools(ctx)
    print(f"  [scratch] League context ready ({time_module.time()-t0:.0f}s)")
    return ctx


# ═══════════════════════════════════════════════════════════════
# AAA RULER (2026-11-08, per Wally): a scratch-tab or MiLB-corpus season card
# can read against 2026 AAA instead of MLB, as the AAA hitter cards do. Every
# chip is a AAA percentile and every tint reads the AAA average. Stuff+ and Loc+
# SHOW on the MLB scale since 2026-11-17 (per Wally): both models grade a pitch
# against MLB outcomes, and the AAA mean only relabels the zero, by a different
# amount per type, so a AAA arm's 97 mph sinker reads what it would in MLB. They
# rank against MLB and tint against 100 since 2026-11-23 (per Wally), like every pitch
# metric (AAA_MLB_RULED); only an outcome reads against AAA. Pitcher+ still reads 100 = AAA
# average: it scores the AAA-shifted grades on the AAA pool's (mu, sigma). The chip pools are Savant's line,
# 1.25 batters faced per AAA team game; the per-type, split and HR/FB pools
# keep the conventions their MLB twins use. The pool is one season, built by
# scripts/research/cards/aaa_pitcher_pool.py into AAA_PITCHER_POOL.
# ═══════════════════════════════════════════════════════════════
AAA_PITCHER_POOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'data', '_milb2026', 'pitcher_pool_AAA.json')
AAA_POOL_BUILD_CMD = 'PYTHONHASHSEED=0 .venv/bin/python scripts/research/cards/aaa_pitcher_pool.py'

def load_aaa_pitcher_pool():
    """The AAA pitcher pool, or stop: a card asked for the AAA ruler must never
    fall back to MLB rulers in silence."""
    if not os.path.exists(AAA_PITCHER_POOL):
        sys.exit(f'AAA ruler: {AAA_PITCHER_POOL} is missing. Build it (about 30 minutes, '
                 f'alone on this machine): {AAA_POOL_BUILD_CMD}')
    with open(AAA_PITCHER_POOL) as f:
        pool = json.load(f)
    print(f"  AAA ruler: pool of {len(pool['pitchers'])} AAA pitchers "
          f"(built {pool['meta']['built']}, {pool['meta']['pitches']} pitches)")
    return pool


def aaa_qualified(pool):
    """The AAA pitchers inside Savant's percentile line: 1.25 batters faced per
    game of the club each one pitched for last."""
    from pipeline.utils import PCTL_BF_PER_GAME_MLB
    tg = pool['meta']['teamGames']
    return [r for r in pool['pitchers'].values()
            if tg.get(r['club']) and (r.get('tbf') or 0) >= PCTL_BF_PER_GAME_MLB * tg[r['club']]]


# Pitch metrics: what the pitch IS (speed, spin, movement, release, approach angle) and the
# two grades built from it. Under the AAA ruler they keep the MLB pool and the MLB league
# average; every outcome (K%, Whiff%, Strike%, xwOBAcon, ...) reads against AAA.
AAA_MLB_RULED = frozenset({'velocity', 'maxVelo', 'fbVelo', 'spinRate', 'indVertBrk', 'horzBrk', 'vaa', 'haa',
                           'nVAA', 'nHAA', 'armAngle', 'extension', 'relPosX', 'relPosZ', 'breakTilt',
                           'breakTiltMinutes', 'stuffScore', 'locPlus'})


def _install_aaa_pools(ctx, pool):
    """Swap the MLB ruler of every OUTCOME the scratch card reads for its AAA twin:
    the chip pools, Pitcher+'s baseline and pool, and the social card's split and
    xwOBAcon pools plus the HR/FB and PU pools. A PITCH metric (AAA_MLB_RULED) keeps
    its MLB ruler: the pitch is the same pitch at any level (2026-11-23, per Wally)."""
    global _SOCIAL_TINT_POOLS, _SOCIAL_XWC_POOLS, _SOCIAL_XRV_POOLS, _HRFB_PU_POOLS
    q = aaa_qualified(pool)
    _mlb_pools = ctx.get('pitcher_pools') or {}
    ctx['pitcher_pools'] = {
        s: (_mlb_pools.get(s) or [] if s in AAA_MLB_RULED
            else sorted(v for v in (r.get(s) for r in q) if v is not None))
        for s in list(_SCRATCH_POOL_STATS) + list(_SCRATCH_LINE_STATS)}
    ctx['pitcher_plus_pool'] = sorted(r['pitcherPlus'] for r in q if r.get('pitcherPlus') is not None)
    base = pool.get('pitcherPlusBase')
    ctx['pitcher_plus_base'] = {k: tuple(v) for k, v in base.items()} if base else None
    # ctx['pitch_pools'] (velocity, nVAA, Stuff+ and Loc+ by pitch type) stays the MLB pool.
    tint = {}
    xwc = defaultdict(list)
    for th, bh, pt, n, st, sw, wh, nbip, xw, *_xr in pool['socialCells']:
        t = tint.setdefault((th, bh, pt), {'strike': [], 'whiff': []})
        if n >= SOCIAL_STRIKE_MIN_PITCHES:
            t['strike'].append(st / n)
        if sw >= SOCIAL_WHIFF_MIN_SWINGS:
            t['whiff'].append(wh / sw)
        if nbip >= XWC_COLOR_MIN_BIP and xw is not None:
            xwc[(th, bh, pt)].append(xw)
    for t in tint.values():
        t['strike'].sort()
        t['whiff'].sort()
    for v in xwc.values():
        v.sort()
    _attach_evid(tint, [tuple(c[:7]) for c in pool['socialCells']])
    _SOCIAL_TINT_POOLS, _SOCIAL_XWC_POOLS = tint, dict(xwc)
    # The summed xRV of a cell is the tenth item of a social cell since 2026-11-23.
    _SOCIAL_XRV_POOLS = _xrv_pools_from_cells([(c[0], c[1], c[2], c[3], c[9]) for c in pool['socialCells'] if len(c) > 9])
    if not _SOCIAL_XRV_POOLS:
        print('  WARNING: the AAA pool holds no xRV per cell, so the xRV/100 column has no tint. '
              f'Rebuild it: {AAA_POOL_BUILD_CMD}')
    hb = [r['hrfb'] for r in pool['pitchers'].values() if r.get('hrfb')]
    _HRFB_PU_POOLS = {'hrfb': sorted(a[1] / a[0] * 100 for a in hb if a[0] >= 20),
                      'pu': sorted(a[2] / a[3] * 100 for a in hb if a[3] >= 50)}
    # League averages: the AAA value for an outcome, the MLB value for a pitch metric.
    with open(METADATA_PATH) as f:
        _meta = json.load(f)
    _mla, _mov = _meta.get('leagueAverages') or {}, _meta.get('pitcherLeagueAverages') or {}
    ctx['league_avgs'] = {pt: {**d, **{k: v for k, v in (_mla.get(pt) or {}).items() if k in AAA_MLB_RULED}}
                          for pt, d in pool['leagueAverages'].items()}
    ctx['overall_avgs'] = {**pool['pitcherLeagueAverages'], **{k: v for k, v in _mov.items() if k in AAA_MLB_RULED}}
    print(f"  AAA ruler: {len(q)} pitchers clear 1.25 BF per team game; "
          f"Pitcher+ pool {len(ctx['pitcher_plus_pool'])}; "
          f"{len(ctx['pitch_pools'])} pitch types; {len(tint)} split cells")


def _social_atom_maps(np_, ctx):
    """PitchID -> integer Stuff+/Loc+ atoms for the social renderer: the
    sheet's grade cell first, the scratch context's computed fallback for a
    blank cell (a scratch tab carries no grade cells; a live-scraped game
    not yet). Built for EVERY card that has a scratch context since
    2026-09-13: before, only the single-game path built the maps, so a
    season social card on a NEW-tab arm rendered blank chips (Hampton)
    while the full card, which resolves the same atoms through
    _compute_scratch_pitcher_context, scored him."""
    atoms = ctx.get('stuff_atoms_by_pid') or {}
    lfn = ctx.get('loc_atom_fn')
    out = {'stuff': {}, 'loc': {}}
    for q in np_:
        pid = str(q.get('PitchID') or '')
        if not pid:
            continue
        sv = sf(q.get('Stuff+'))
        if sv is None:
            sv = atoms.get(pid)
        lv = sf(q.get('Loc+'))
        if lv is None and lfn:
            lv = lfn(q)
        if sv is not None:
            out['stuff'][pid] = int(round(sv))
        if lv is not None:
            out['loc'][pid] = int(round(lv))
    return out


def _compute_scratch_pitcher_context(pitcher_name, ctx):
    """One scratch pitcher's MLB-style card context, computed from his scratch
    pitches. Returns (pctl_row, pitch_lb, locplus_by_pt) shaped exactly like
    the leaderboard-sourced structures the regular MLB render path consumes."""
    from pipeline.compute import (compute_stats, compute_expected_stats,
                                  compute_pitcher_batted_ball, compute_xrv)

    pitches = ctx['norm_by_pitcher'].get(pitcher_name) or []
    n = len(pitches)
    if n == 0:
        return None, {}, {}
    # Single-game card before the Savant backfill (2026-09-21, per Wally):
    # the window row takes the same league-table fill the social table and
    # the Pitching+ tile use, so RV, xRV/100 and Pitcher+ score instead of
    # nulling, and all three read one xRV. Season and date-range cards sum
    # what the sheet carries, the leaderboard's own rule. Local copies only:
    # the tile fills its own list and logs its own count.
    if ctx.get('xrv_estimate'):
        pitches, _n_est = _xrv_fill_estimates(pitches)
        if _n_est:
            print(f"  xRV (window row): {_n_est} of {n} pitches estimated "
                  "from feed columns (Savant backfill pending)")
    throws = pitches[0].get('Throws')

    row = {'count': n}
    row.update(compute_stats(pitches))
    # Official-TBF reconciliation (2026-08-27 audit): the no-pitch IBB marker
    # rows were excluded from the pitch lists at the read boundary, but each
    # one is a real batter faced. Fold them back into the PA denominator so
    # window K%/BB%/K-BB% sit on the same official-TBF footing as the
    # leaderboard pool these bubbles rank in (the Wood-class error).
    _ibb = ctx.get('ibb_by_pitcher', {}).get(pitcher_name, 0)
    if _ibb and row.get('pa'):
        _scale = row['pa'] / (row['pa'] + _ibb)
        for _rk in ('kPct', 'bbPct'):
            if row.get(_rk) is not None:
                row[_rk] = row[_rk] * _scale
        if row.get('kPct') is not None and row.get('bbPct') is not None:
            row['kbbPct'] = row['kPct'] - row['bbPct']
        row['pa'] = row['pa'] + _ibb
    row.update(compute_expected_stats(pitches, None))
    row.update(compute_pitcher_batted_ball(pitches))
    rv = row.get('runValue')
    row['rv100'] = rv / n * 100 if rv is not None else None
    xrv = compute_xrv(pitches, GUTS_LG_WOBA, GUTS_WOBA_SCALE,
                      count_offsets=ctx.get('count_offsets'),
                      bip_count_means=ctx.get('bip_count_means'))['xRunValue']
    row['xRunValue'] = xrv
    row['xRv100'] = xrv / n * 100 if xrv is not None else None
    # xRV needs a run-value source on each pitch: xwOBA on balls in play,
    # RunExp on everything else. With NEITHER, compute_xrv falls through to the
    # league-mean BIP value by count, so the total is a handful of league
    # averages over N pitches and says nothing about this arm (Susana scratch
    # card, 2026-09-07: -1.0 total, -0.4/100, from 24 BIP over 259 pitches).
    # Gate on the data and null the stat rather than draw a fiction. A
    # single-game card filled both columns above, so this trips only on a
    # season or range card with nothing to sum.
    _has_rv_src = (any(sf(p.get('RunExp')) is not None for p in pitches)
                   or any(sf(p.get('xwOBA')) is not None for p in pitches
                          if p.get('Description') == 'In Play'))
    if not _has_rv_src:
        row['xRunValue'] = None
        row['xRv100'] = None
        print("  xRV: no RunExp or xwOBA on any pitch -> not scoreable, nulled")
    # Pitcher+ reads the park-adjusted xRV input of the leaderboard (apply_park_adjustment in
    # pipeline/pitcherplus.py) where the context carries a game -> park lookup: a past-season
    # card and the season pool builder (2026-12-03). The displayed xRV/100 stays raw.
    if ctx.get('park_dev_of') and row.get('xRv100') is not None:
        _devs = [d for d in (ctx['park_dev_of'](p) for p in pitches) if d is not None]
        if _devs:
            from pipeline.pitcherplus import PARK_B as _PARK_B, PARK_ADJ_KEY as _PARK_KEY
            row[_PARK_KEY] = row['xRv100'] - _PARK_B * sum(_devs) / len(_devs)
        if len(_devs) < n and not ctx.get('park_quiet'):
            print(f"  Pitcher+ park step: {n - len(_devs)} of {n} pitches have no park"
                  + ("" if _devs else "; the xRV input stays raw"))

    # fbVelo — mean velo over ALL fastballs (FF/FA/SI pooled), the same
    # count-weighted definition the season bubble (_build_bubble_columns) and
    # the FB VELO BY OUTING strip use. Was the primary type only until
    # 2026-08-21, so a FF+SI arm's window card disagreed with his season card.
    # The leaderboard's fbVelo (process_data) pools FF+SI the same way as of
    # the same day, so the percentile pool and this value now agree.
    fbv = [v for v in (sf(p.get('Velocity')) for p in pitches
                       if p.get('Pitch Type') in ('FF', 'SI'))
           if v is not None]
    row['fbVelo'] = round(sum(fbv) / len(fbv), 1) if fbv else None

    # extension — mean over all pitches, matching process_data's pitcher-level
    # METRIC_COLS aggregation, so a scratch card's Extension sits on the same
    # footing as the leaderboard values its percentile pool is built from.
    _exts = [v for v in (sf(p.get('Extension')) for p in pitches) if v is not None]
    row['extension'] = round(sum(_exts) / len(_exts), 1) if _exts else None

    # COHERENT CANON: atoms come from the sheet's integer grade cells when
    # present (so card values equal AVERAGEIF over the sheet exactly), with
    # model-computed fallbacks only for rows whose cells are still blank.
    def _pitch_atoms(p):
        s_c, l_c = sf(p.get('Stuff+')), sf(p.get('Loc+'))
        S = (int(round(s_c)) if s_c is not None
             else ctx.get('stuff_atoms_by_pid', {}).get(str(p.get('PitchID') or '')))
        L = (int(round(l_c)) if l_c is not None
             else (ctx['loc_atom_fn'](p) if ctx.get('loc_atom_fn') else None))
        return S, L

    _Sa, _La = [], []
    for _p in pitches:
        _s, _l = _pitch_atoms(_p)
        if _s is not None: _Sa.append(_s)
        if _l is not None: _La.append(_l)
    row['stuffScore'] = sum(_Sa) / len(_Sa) if _Sa else None   # full precision; ranks on 1 decimal
    row['locPlus'] = round(sum(_La) / len(_La), 1) if _La else None
    if ctx.get('aaa'):
        # The MLB-anchored pair, for the estimators calibrated on it (hpERA).
        # The AAA ruler moves what the card SHOWS, never an MLB model's inputs.
        _sc = ctx.get('stuff_cont_by_pid') or {}
        _Sm = [int(round(_sc[k])) for k in (str(q.get('PitchID') or '') for q in pitches) if k in _sc]
        _Lm = [int(round(c)) for c in (ctx['loc_cont_fn'](q) for q in pitches) if c is not None]
        row['_stuffScoreMLB'] = sum(_Sm) / len(_Sm) if _Sm else None
        row['_locPlusMLB'] = round(sum(_Lm) / len(_Lm), 1) if _Lm else None
        # The AAA-shifted pair, for Pitcher+ alone: its baseline and pool were
        # built on grades that read 100 = AAA average (aaa_pitcher_pool.py).
        _ss, _ls = ctx['aaa']['shift']['stuff'], ctx['aaa']['shift']['loc']
        _Sx = [int(round(_sc[k] - _ss.get(q.get('Pitch Type'), 0.0)))
               for q, k in ((q, str(q.get('PitchID') or '')) for q in pitches) if k in _sc]
        _Lx = [int(round(c - _ls.get(ctx['loc_group_fn'](q), 0.0)))
               for q, c in ((q, ctx['loc_cont_fn'](q)) for q in pitches) if c is not None]
        row['_stuffScoreAAA'] = sum(_Sx) / len(_Sx) if _Sx else None
        row['_locPlusAAA'] = round(sum(_Lx) / len(_Lx), 1) if _Lx else None

    # Percentile bubbles — rank each computed stat into the MLB pool.
    for s in _SCRATCH_POOL_STATS:
        _v = _stuff_rank_key(row.get(s)) if s == 'stuffScore' else row.get(s)
        row[s + '_pctl'] = _rank_in_mlb_pool(_v, ctx['pitcher_pools'].get(s) or [],
                                             invert=(s in _SCRATCH_INVERT_PITCHER))

    # Pitcher+ — the six-component shrunk-z composite, scored on the
    # published season baseline (metadata pitcherPlusBaseline) exactly as
    # apply_pitcher_plus scores leaderboard rows, then ranked in the
    # qualified-MLB pool that column ships with. All six components
    # (stuffScore, locPlus, kPct, izWhiffPct, xRv100, gbPct) are already in
    # `row`; a missing one shrinks to league average inside score_row.
    if ctx.get('pitcher_plus_base'):
        from pipeline.pitcherplus import score_row as _pp_score_row
        _pp_in = (dict(row, stuffScore=row.get('_stuffScoreAAA'), locPlus=row.get('_locPlusAAA'))
                  if ctx.get('aaa') else row)
        row['pitcherPlus'] = _pp_score_row(_pp_in, ctx['pitcher_plus_base'])
        # score_row scores whatever channels exist. A composite missing Stuff+,
        # or resting on a nulled xRv100, is not Pitcher+; null it.
        if row.get('stuffScore') is None or row.get('xRv100') is None:
            row['pitcherPlus'] = None
            print("  Pitcher+: Stuff+ or xRV missing -> not scoreable, nulled")
        row['pitcherPlus_pctl'] = _rank_in_mlb_pool(
            row.get('pitcherPlus'), ctx.get('pitcher_plus_pool') or [])

    # Per-pitch-type rows (nVAA/nHAA, velo, RV rates, Stuff+, Loc+).
    by_pt = defaultdict(list)
    for p in pitches:
        if p.get('Pitch Type'):
            by_pt[p['Pitch Type']].append(p)
    pitch_lb, locplus_by_pt = {}, {}
    for pt, pp in by_pt.items():
        npt = len(pp)
        d = {}
        d['count'] = npt
        velos = [v for v in (sf(x.get('Velocity')) for x in pp) if v is not None]
        d['velocity'] = round(sum(velos) / len(velos), 1) if velos else None

        # nVAA — mean VAA normalized to the league-average plate height.
        vaas = [v for v in (sf(x.get('VAA')) for x in pp) if v is not None]
        pzs = [v for v in (sf(x.get('PlateZ')) for x in pp) if v is not None]
        reg = ctx['vaa_reg'].get(pt)
        if vaas and pzs and reg:
            d['nVAA'] = round(sum(vaas) / len(vaas)
                              - reg['slope'] * (sum(pzs) / len(pzs) - reg['leagueAvgPlateZ']), 2)
        else:
            d['nVAA'] = None

        # nHAA — mean HAA normalized to the hand-specific league plate side.
        haas = [v for v in (sf(x.get('HAA')) for x in pp) if v is not None]
        pxs = [v for v in (sf(x.get('PlateX')) for x in pp) if v is not None]
        hreg = ctx['haa_reg'].get(pt)
        lg_px = (hreg or {}).get('leagueAvgPlateX', {}).get(throws)
        if haas and pxs and hreg and lg_px is not None:
            d['nHAA'] = round(sum(haas) / len(haas)
                              - hreg['slope'] * (sum(pxs) / len(pxs) - lg_px), 2)
        else:
            d['nHAA'] = None

        rvs = [v for v in (sf(x.get('RunExp')) for x in pp) if v is not None]
        d['rv100'] = sum(rvs) / npt * 100 if rvs else None
        xrv_pt = compute_xrv(pp, GUTS_LG_WOBA, GUTS_WOBA_SCALE,
                             count_offsets=ctx.get('count_offsets'),
                             bip_count_means=ctx.get('bip_count_means'))['xRunValue']
        d['xRunValue'] = xrv_pt
        d['xRv100'] = xrv_pt / npt * 100 if xrv_pt is not None else None
        if not _has_rv_src: d['xRv100'] = None   # see gate above

        _Spt, _Lpt = [], []
        for _p2 in pp:
            _s2, _l2 = _pitch_atoms(_p2)
            if _s2 is not None: _Spt.append(_s2)
            if _l2 is not None: _Lpt.append(_l2)
        d['stuffScore'] = sum(_Spt) / len(_Spt) if _Spt else None   # full precision; ranks on 1 decimal
        lp = round(sum(_Lpt) / len(_Lpt), 1) if _Lpt else None
        if lp is not None:
            locplus_by_pt[pt] = lp

        pools = ctx['pitch_pools'].get(pt, {})
        d['velocity_pctl'] = _rank_in_mlb_pool(d['velocity'], pools.get('velocity') or [])
        nvp = _rank_in_mlb_pool(d['nVAA'], pools.get('nVAA') or [])
        # nVAA direction flips by pitch type (matches process_data's
        # VAA_NO_INVERT_TYPES): steeper is better except for FF/FC.
        if nvp is not None and pt not in ('FF', 'FC'):
            nvp = 100 - nvp
        d['nVAA_pctl'] = nvp
        d['stuffScore_pctl'] = _rank_in_mlb_pool(_stuff_rank_key(d['stuffScore']), pools.get('stuffScore') or [])
        pitch_lb[pt] = d

    # Per-hand Loc+ for the location-plot titles. Same integer atoms as every
    # other displayed grade (coherent canon), just filtered by the batter's
    # side. Rides on locplus_by_pt under keys no pitch type can collide with,
    # so no call signature changes; consumers that don't know about them (the
    # metrics table, which only ever does .get(pitch_type)) never see them.
    for _h in ('R', 'L'):
        _Lh = []
        for _p3 in pitches:
            if _p3.get('Bats') != _h:
                continue
            _s3, _l3 = _pitch_atoms(_p3)
            if _l3 is not None:
                _Lh.append(_l3)
        if _Lh:
            locplus_by_pt[f'_vs{_h}'] = round(sum(_Lh) / len(_Lh), 1)

    return row, pitch_lb, locplus_by_pt


# ═══════════════════════════════════════════════════════════════
# MAIN BATCH LOGIC
# ═══════════════════════════════════════════════════════════════
def _resolve_pitcher_teams(names, include_non_mlb=False):
    """Auto whole-season team resolution for --pitchers-without-a---team.

    Looks each requested pitcher up in the season pitcher leaderboard and returns
    (union_of_team_tabs_to_read, {pitcher_name: leaderboard_team_label}).

    A pitcher with MLB stints on more than one team resolves to all of those
    tabs with a 2TM/3TM label (matching the pipeline's combined leaderboard row),
    so a traded arm's full season is stitched together automatically. A pitcher
    with a single MLB stint resolves to that team; an arm with no MLB rows (e.g.
    AAA-only) resolves to nothing (a blank team is MLB only). Aggregate 2TM/3TM pseudo-teams are
    never read directly (they are not real worksheets).

    include_non_mlb=True (the --all-levels flag) also folds a pitcher's AAA (and
    any other non-MLB) stints into the combine, so an arm that split the year
    between MLB and AAA gets ONE cross-level card. Such an arm is labeled
    'MLB+AAA'; because no combined leaderboard row exists for it, the caller
    computes its grades/bubbles from the combined pitches instead."""
    MLB = AL_TEAMS | NL_TEAMS
    lb_path = os.path.join(os.path.dirname(METADATA_PATH), 'pitcher_leaderboard_rs.json')
    by_name = defaultdict(set)
    try:
        with open(lb_path) as f:
            for r in json.load(f):
                nm, tm = r.get('pitcher'), r.get('team')
                if nm and tm:
                    by_name[nm].add(tm)
    except Exception as e:
        print(f"  WARNING: could not load leaderboard for team auto-resolve: {e}")
    union, labels = set(), {}
    for nm in names:
        real = {t for t in by_name.get(nm, set()) if t not in ('2TM', '3TM')}
        mlb_stints = {t for t in real if t in MLB}
        # A blank team is an MLB card (2026-11-13, per Wally): an arm with no MLB row
        # resolves to nothing, never to his ROC/AAA tab. MiLB cards take team NEW, ROC or AAA.
        used = sorted(real) if include_non_mlb else sorted(mlb_stints)
        if not used:
            print(f"  WARNING: no MLB leaderboard row for '{nm}'. A blank team reads MLB data "
                  f"only; set team to NEW, ROC or AAA for his MiLB card")
            continue
        union.update(used)
        if mlb_stints and set(used) - MLB:
            labels[nm] = 'MLB+AAA'   # cross-level combine → grades from pitches
        else:
            labels[nm] = f"{len(used)}TM" if len(used) > 1 else used[0]
    return sorted(union), labels


def main(new_level=None):
    """new_level is set only by the NEW level dispatch below: 'AAA', 'MLB' or 'AFL'."""
    # ── Settings (edit these directly or override via command line) ──
    team            = ""
    start_date      = None    # Set to None for full season
    end_date        = None             # Set to a date for date range, or None for single day
    filter_pitchers = ""                 # Semicolon-separated "Last, First" names, or "" for all
    game_pk         = ""                 # Optional game PK for live/in-progress games
    display_team    = None               # Header team label override (display only)
    social          = True              # True = consolidated social card (daily/season by date mode) instead of the full card
    bats            = None               # Batter-handedness filter: "L", "R", or None for both
    rv_mode         = "per100"           # Season-card RV columns: "per100", "totals", or "both"
    velo_in_plot    = False              # PROTOTYPE: velo inside the plot discs, labels type-only
    card_height     = "fit"              # Season social card height: "fit" (follows the rows) or "fixed" (1350 px)
    stuff_place     = "strip"            # Social Stuff+: "strip" (once per pitch, under the plot) or "split" (a column in each hand table)
    xmove_basis     = "hitter"           # Expected-movement rings on the social card: "hitter" (slot, extension, velocity per pitch type; the default) or "physics" (the pitch itself, no pitch type read)
    social_pctl     = True               # Season social card: print each tile's percentile under it ("18th pctl")
    social_rv       = None               # Social-table run-value slot: None = daily "both" (RV, xRV) / season "xrv" (xRV/100); force "xrv", "rv", "both", or "xwobacon"
    pitch_qual      = None               # Min pitches for a pitch type's RV coloring (None = default 50)
    milb_corpus     = False              # True = read data/_milb2026 instead of Sheets; needs filter_pitchers. team is ignored
    milb_scope      = "all"              # Corpus games: "all" (spring and AFL included) or "regular" (regular season + playoffs)
    milb_levels     = None               # Levels, e.g. "AAA", "MLB", "AAA,MLB"; None = all corpus levels (AAA, Single-A, MLB-spring, Rookie, AFL, Prospect-event), no MLB
    milb_player_id  = None               # Corpus only: the mlbId when one name is two players
    new_levels      = "both"             # NEW tab: "both" = an AAA card from the PTeam AAA rows, an MLB card from the PTeam MLB rows and an AFL card from the PTeam AFL rows, for each arm with rows there; "AAA", "MLB" or "AFL" = that card only
    aaa_ruler       = False              # True = rank and grade against 2026 AAA, not MLB (scratch-tab or corpus season/range cards; needs data/_milb2026/pitcher_pool_AAA.json)
    output_dir      = OUTPUT_DIR

    # ── CLI overrides (optional — values above are used if no args passed) ──
    parser = argparse.ArgumentParser(description='Generate pitcher stat cards')
    parser.add_argument('--team', default=None, help='Team abbreviation')
    parser.add_argument('--start', default=None, help='Start date YYYY-MM-DD, or "none" for full season')
    parser.add_argument('--end', default=None, help='End date YYYY-MM-DD')
    parser.add_argument('--social', action='store_true',
                        help='Render the consolidated social card (daily or '
                             'season layout by date mode) instead of the full '
                             'card: the line, three hero tiles, movement plot, '
                             'usage, and grades — sized 1080x1350 for feeds')
    parser.add_argument('--pitchers', default=None, help='Semicolon-separated "Last, First" names')
    parser.add_argument('--game-pk', default=None, help='Game PK for live/in-progress games')
    parser.add_argument('--output-dir', default=None, help=f'Output directory (default: {OUTPUT_DIR})')
    parser.add_argument('--rv-mode', default=None, choices=['per100', 'totals', 'both'],
                        help='Season-card RV columns: per-100 rates (default), cumulative '
                             'totals (PitchRV/xPitchRV), or both pairs. Single-game cards '
                             'always show cumulative xPitchRV.')
    parser.add_argument('--xmove-basis', default=None, choices=['physics', 'hitter'],
                        help='Expected-movement rings on the social card: physics (default) or hitter')
    parser.add_argument('--no-social-pctl', action='store_true',
                        help='Season social card: leave out the percentile text under the tiles')
    parser.add_argument('--social-rv', default=None, choices=['xrv', 'rv', 'both', 'xwobacon'],
                        help='Social-table run-value slot(s); default: both (RV, xRV) on '
                             'a daily card, xwobacon (xwOBAcon) on a season card')
    parser.add_argument('--card-height', default=None, choices=['fixed', 'fit'],
                        help='Season social card height follows the row count, or stays 1350 px')
    parser.add_argument('--stuff-place', default=None, choices=['strip', 'split'],
                        help='Social Stuff+: once per pitch under the plot, or a column in each hand table')
    parser.add_argument('--velo-in-plot', action='store_true',
                        help='PROTOTYPE: velo inside the plot discs, labels type-only')
    parser.add_argument('--pitch-qual', type=int, default=None,
                        help='Min pitches for a pitch type\'s RV COLORING '
                             f'(default {CARD_COLOR_MIN_PITCHES}; values always render)')
    parser.add_argument('--display-team', default=None,
                        help='Team label shown in the card header (display '
                             'only — does not change which tab/team the '
                             'pitches are read from). Useful for scratch-tab '
                             'pulls, e.g. --team NEW --display-team WSH.')
    parser.add_argument('--bats', default=None, choices=['L', 'R'],
                        help='Only pitches to this batter hand. The card renders '
                             'from the filtered pitches (window context, bubbles, '
                             'tables); the boxscore strip (G/GS/IP/ERA) stays '
                             'whole-outing because runs cannot be split by hand.')
    parser.add_argument('--tab', default=None,
                        help='Read pitches from this scratch tab in the MiLB2026 '
                             'workbook (e.g. Sheet2) instead of a team tab. '
                             'Scratch data never touches the leaderboards; cards '
                             'render MiLB-style (no percentile bubbles).')
    parser.add_argument('--new-levels', default=None, choices=['both', 'AAA', 'MLB', 'AFL'],
                        help='NEW tab: every level card (AAA and AFL on the AAA ruler, MLB on '
                             'the MLB ruler) or one level only')
    parser.add_argument('--all-levels', action='store_true',
                        help='Auto whole-season mode only (no --team): also fold in '
                             'a pitcher\'s AAA/non-MLB stints so an arm split between '
                             'MLB and AAA gets ONE combined card. No combined '
                             'leaderboard row exists for a cross-level arm, so its '
                             'grades and percentile bubbles are computed from the '
                             'combined pitches vs the MLB pool; the card is labeled '
                             'MLB+AAA. Shape grades (Stuff+/Loc+/velo/movement) are '
                             'competition-agnostic; outcome bubbles (K%%, xwOBA, '
                             'Whiff%%...) blend AAA and MLB hitters.')
    parser.add_argument('--milb-corpus', action='store_true',
                        help='Read pitches from the 2026 MiLB corpus (data/_milb2026) '
                             'instead of Sheets. Needs --pitchers; --team is ignored. '
                             'Grades and bubbles are computed from the pitches against '
                             'the MLB pool, the scratch-tab path.')
    parser.add_argument('--milb-scope', default=None, choices=['all', 'regular'],
                        help='Corpus games: all (spring and AFL included), or regular '
                             '(regular season + playoffs). Default: all')
    parser.add_argument('--milb-levels', default=None,
                        help='Levels to include, comma-separated: AAA, Single-A, MLB-spring, '
                             'Rookie, AFL, Prospect-event, MLB. MLB is the regular season '
                             'and joins only when named (default: every corpus level)')
    parser.add_argument('--milb-player-id', default=None,
                        help='Corpus only: the mlbId when one name is two players')
    parser.add_argument('--aaa-ruler', action='store_true',
                        help='Rank and grade against 2026 AAA instead of MLB: AAA percentiles, '
                             'AAA tints for outcomes, Pitcher+ at 100 = AAA average; pitch metrics, Stuff+ and Loc+ read against MLB. Scratch-tab '
                             'or MiLB-corpus season and date-range cards only')
    args = parser.parse_args()

    if args.team is not None: team = args.team
    if args.start is not None: start_date = None if args.start.lower() == 'none' else args.start
    if args.end is not None: end_date = None if args.end.lower() == 'none' else args.end
    if args.pitchers is not None: filter_pitchers = args.pitchers
    if args.game_pk is not None: game_pk = args.game_pk
    if args.display_team is not None: display_team = args.display_team
    if args.output_dir is not None: output_dir = args.output_dir
    if args.social: social = True
    if args.bats is not None: bats = args.bats
    bats_filter = bats
    if args.rv_mode is not None: rv_mode = args.rv_mode
    if args.social_rv is not None: social_rv = args.social_rv
    if args.no_social_pctl: social_pctl = False
    if args.xmove_basis is not None: xmove_basis = args.xmove_basis
    if args.velo_in_plot: velo_in_plot = True
    if args.stuff_place: stuff_place = args.stuff_place
    if args.card_height: card_height = args.card_height
    if args.pitch_qual is not None: pitch_qual = args.pitch_qual
    if args.milb_corpus: milb_corpus = True
    if args.milb_scope is not None: milb_scope = args.milb_scope
    if args.milb_levels is not None: milb_levels = args.milb_levels
    if args.milb_player_id is not None: milb_player_id = args.milb_player_id
    if args.aaa_ruler: aaa_ruler = True
    if args.new_levels is not None: new_levels = args.new_levels

    # Parse filter_pitchers string into list
    if filter_pitchers:
        filter_pitchers = [p.strip() for p in filter_pitchers.split(';') if p.strip()]
    # ──────────────────────────────────────────────────────────

    # Teams: a comma-separated --team (e.g. TOR,LAD) combines a multi-team
    # pitcher's full season. Pitch data is read from each team's worksheet; the
    # bubbles use the pipeline's synthetic 2TM/3TM combined leaderboard row.
    # team = "NEW" or "R5" selects the scratch tab of the same name in the MiLB2026
    # workbook (pipeline.fetch.SCRATCH_TABS; neither can reach the site);
    # --tab overrides for other scratch tab names.
    from pipeline.fetch import SCRATCH_TABS as _SCRATCH_TABS, R5_TAB_NAME as _R5
    _team_up = str(team).strip().upper()
    scratch_tab = args.tab or (_team_up if _team_up in _SCRATCH_TABS else None)
    # NEW holds three levels in PTeam (AAA, MLB, AFL). With new_levels "both" the run makes
    # one pass per level (2026-11-13, per Wally; AFL added 2026-11-17 for an AFL-only arm,
    # Huggins): the AAA card from the AAA rows on the AAA ruler, the MLB card from the MLB
    # rows on MLB averages, the AFL card from the AFL rows on the AAA ruler. A pass with no
    # rows for the filtered arms ends with exit code 0, and the other passes still run.
    if scratch_tab == 'NEW' and new_level is None and not milb_corpus:
        if new_levels == 'both':
            for _lv in ('AAA', 'MLB', 'AFL'):
                print(f"\n{'═'*60}\nNEW {_lv} pass\n{'═'*60}")
                try:
                    main(new_level=_lv)
                except SystemExit as _e:
                    if _e.code not in (None, 0):
                        raise
            return
        new_level = new_levels
    # R5 (2026-11-24, per Wally) is one level: PTeam there is the PARENT CLUB, not a level,
    # and every game is Triple-A. It takes the NEW tab's AAA pass, with no PTeam filter.
    _new_lv = new_level if scratch_tab == 'NEW' else ('AAA' if scratch_tab == _R5 else None)
    # The corpus takes the scratch-tab path: pitches from outside the team tabs,
    # boxscores by PitchID gamePk, grades computed against the MLB pool.
    if milb_corpus:
        if not filter_pitchers:
            print("Error: the MiLB corpus needs filter_pitchers (--pitchers)")
            sys.exit(1)
        scratch_tab = 'MiLB'
    # Auto whole-season mode: pitchers given but no team. Resolve each
    # pitcher's stint team(s) from the leaderboard so multi-team arms combine
    # their full season automatically (see _resolve_pitcher_teams). Per-pitcher
    # lookups then use each arm's own leaderboard label via pitcher_team_label.
    #
    # WHO decides the team depends on HOW the script was invoked (2026-08-13,
    # per Wally). A CLI run (`--pitchers` without `--team`) auto-resolves even
    # though the Settings block always carries some leftover team. A
    # settings-block run (no CLI args at all) treats the Settings team as
    # authoritative: team="ROC" + filter_pitchers renders the ROC season, with
    # auto mode only when team is left empty. Keying purely on args.team broke
    # the day Jackson Kent debuted: team="ROC" in Settings was silently
    # discarded because args.team was None, auto-resolution found his new MLB
    # leaderboard row, and the "ROC season" run rendered his one WSH start.
    _cli_run = len(sys.argv) > 1
    auto_team = (not scratch_tab and bool(filter_pitchers)
                 and (args.team is None if _cli_run
                      else not str(team or '').strip()))
    # Cross-level combine (--all-levels): grades/bubbles must be computed from the
    # combined pitches (no leaderboard row spans MLB+AAA), via the scratch context.
    compute_from_pitches = bool(auto_team and args.all_levels)
    pitcher_team_label = {}   # pitcher_name -> leaderboard team label for per-pitcher lookups
    if scratch_tab:
        # Scratch-tab mode: pitch data comes from a non-team tab (never read
        # by the pipeline, so it can't leak to the site). MiLB-style render.
        teams = [scratch_tab]
        team = scratch_tab
        league = 'MiLB'
    elif auto_team:
        teams, pitcher_team_label = _resolve_pitcher_teams(
            filter_pitchers, include_non_mlb=args.all_levels)
        if not teams:
            print("Error: could not resolve any team for: " + ', '.join(filter_pitchers))
            sys.exit(1)
        team = 'Season'    # display placeholder; each card uses its own team label
        league = 'MLB'
        print("Auto whole-season teams: " + ", ".join(teams) + "  "
              + " ".join(f"[{n} -> {lbl}]" for n, lbl in pitcher_team_label.items()))
    else:
        teams = [t.strip() for t in str(team).split(',') if t.strip()]
        if not teams:
            print("Error: no team specified")
            sys.exit(1)
        for t in teams:
            if t not in AL_TEAMS and t not in NL_TEAMS and t not in MILB_TEAMS:
                print(f"Error: Unknown team '{t}'")
                sys.exit(1)
        if len(teams) > 1:
            league = 'MLB'
            team = f"{len(teams)}TM"   # combined label = leaderboard 2TM/3TM key
        else:
            team = teams[0]
            league = 'AL' if team in AL_TEAMS else ('NL' if team in NL_TEAMS else 'MiLB')
    # A same-day range (--start X --end X) is one game, not a multi-game span:
    # collapse it to a single date so it renders the daily card format.
    if end_date is not None and end_date == start_date:
        end_date = None

    # Resolve date range
    if start_date is None and end_date is None:
        # Full season — no date filter
        date_filter = None
        display_date = f"{datetime.now().year} Season"
        date_label = "full season"
        date_slug = "Season"
    elif end_date is None:
        # Single date
        date_filter = (start_date, start_date)
        date_obj = datetime.strptime(start_date, '%Y-%m-%d')
        display_date = date_obj.strftime('%B %d, %Y').replace(' 0', ' ')
        date_label = start_date
        date_slug = date_obj.strftime('%m%d%Y')
    else:
        # Date range
        date_filter = (start_date, end_date)
        start_obj = datetime.strptime(start_date, '%Y-%m-%d')
        end_obj = datetime.strptime(end_date, '%Y-%m-%d')
        display_date = f"{start_obj.strftime('%b %d').replace(' 0', ' ')} – {end_obj.strftime('%b %d, %Y').replace(' 0', ' ')}"
        date_label = f"{start_date} to {end_date}"
        date_slug = f"{start_obj.strftime('%m%d')}-{end_obj.strftime('%m%d%Y')}"

    if bats_filter:
        _hand_lbl = 'vs LHH' if bats_filter == 'L' else 'vs RHH'
        date_label = f"{date_label} {_hand_lbl}"
        display_date = f"{display_date}  ·  {_hand_lbl}"
    if filter_pitchers:
        print(f"═══ Generating cards for {', '.join(filter_pitchers)} ({team}) — {date_label} ({league}) ═══\n")
    else:
        print(f"═══ Generating cards for {team} — {date_label} ({league}) ═══\n")

    # Load league averages for percentile coloring
    league_avgs = {}
    overall_avgs = {}
    siera_constant = 5.77  # fallback
    # pipeline_fetch owns the FIP constant fallback; import it rather than
    # re-typing the number so the two cannot drift apart.
    from pipeline.fetch import FIP_CONSTANT_FALLBACK
    fip_constant = FIP_CONSTANT_FALLBACK
    era_plus_constants = None
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        league_avgs = meta.get('leagueAverages', {})
        overall_avgs = meta.get('pitcherLeagueAverages', {})
        siera_constant = meta.get('sieraConstant', 5.77)
        fip_constant = meta.get('fipConstant', FIP_CONSTANT_FALLBACK)
        # own name: `meta` is shadowed by fetch_player_metadata() inside the
        # per-pitcher loop, so the scratch hdERA/hpERA block must not read it
        era_plus_constants = meta.get('eraPlusConstants')

    # Pitcher leaderboard — source of the season percentile ranks (_pctl) that
    # feed the bubble panel. Indexed by mlbId (primary) and (pitcher, team).
    pctl_by_id, pctl_by_name = {}, {}
    _lb_path = os.path.join(os.path.dirname(METADATA_PATH), 'pitcher_leaderboard_rs.json')
    if os.path.exists(_lb_path):
        try:
            with open(_lb_path) as f:
                for _r in json.load(f):
                    if _r.get('mlbId') is not None:
                        pctl_by_id[str(int(_r['mlbId']))] = _r
                    pctl_by_name[(_r.get('pitcher'), _r.get('team'))] = _r
        except Exception as _e:
            print(f"  WARNING: could not load pitcher leaderboard for bubbles: {_e}")

    # Per-pitch-type Loc+ for the metrics table — from the pitch-level
    # leaderboard, keyed (pitcher, team) -> {pitchType: locPlus}.
    locplus_by_pitcher = defaultdict(dict)
    pitch_lb_by_pitcher = defaultdict(dict)   # ROC cards: nVAA, per-type velo, xRV from leaderboard
    _pl_path = os.path.join(os.path.dirname(METADATA_PATH), 'pitch_leaderboard_rs.json')
    if os.path.exists(_pl_path):
        try:
            with open(_pl_path) as f:
                for _r in json.load(f):
                    _lbkey = (_r.get('pitcher'), _r.get('team'))
                    _lbpt = _r.get('pitchType')
                    if _r.get('locPlus') is not None:
                        locplus_by_pitcher[_lbkey][_lbpt] = _r['locPlus']
                    pitch_lb_by_pitcher[_lbkey][_lbpt] = {
                        'nVAA': _r.get('nVAA'), 'nVAA_pctl': _r.get('nVAA_pctl'),
                        'nHAA': _r.get('nHAA'),
                        'velocity': _r.get('velocity'), 'velocity_pctl': _r.get('velocity_pctl'),
                        'count': _r.get('count'),
                        'xRunValue': _r.get('xRunValue'), 'xRv100': _r.get('xRv100'),
                        'rv100': _r.get('rv100'), 'runValue': _r.get('runValue'),
                        'xwOBAcon': _r.get('xwOBAcon'),
                        'stuffScore': _r.get('stuffScore'), 'stuffScore_pctl': _r.get('stuffScore_pctl'),
                        'xrvoe100': _r.get('xrvoe100'),
                        # Season baselines the daily card reads back: the
                        # self-baseline cell shading, the ghost movement
                        # centroid, and the velocity reference lines.
                        'indVertBrk': _r.get('indVertBrk'),
                        'horzBrk': _r.get('horzBrk'),
                        'spinRate': _r.get('spinRate'),
                        'usagePct': _r.get('usagePct'),
                        'maxVelo': _r.get('maxVelo'),
                        'relPosZ': _r.get('relPosZ'),
                        'relPosX': _r.get('relPosX'),
                        'extension': _r.get('extension'),
                    }
        except Exception as _e:
            print(f"  WARNING: could not load pitch leaderboard for Loc+: {_e}")

    # Multi-game mode: date range or full season
    is_multi_game = (start_date is None) or (end_date is not None)

    # Step 1: Load pitch data from Google Sheets (one worksheet per team)
    all_rows = []
    corpus_players = {}
    if milb_corpus:
        print("Step 1: Loading pitch data from the MiLB corpus...")
        from cards import milb_corpus as _mc
        corpus_players = _mc.load_players(
            'pitcher', filter_pitchers, _mc.parse_levels(milb_levels), milb_player_id,
            milb_scope)
        for _nm, _pl in corpus_players.items():
            # A pure MLB card has a real park and a real line; everything else is neutral.
            if _pl['mlb_only']:
                pitcher_team_label[_nm] = _pl['club']
        for _pl in corpus_players.values():
            all_rows.extend(_mc.as_sheet_rows(_pl['rows']))
    else:
        print("Step 1: Loading pitch data from Google Sheets...")
        gc = gspread.service_account()
    for t in ([] if milb_corpus else teams):
        from pipeline.fetch import DIVISION_WORKBOOK_IDS as _WB, NEW_TAB_WORKBOOK as _SCRATCH_WB
        ws = gc.open_by_key(_WB[_SCRATCH_WB] if scratch_tab else _workbook_id_for_team(t)).worksheet(t)
        for attempt in range(3):
            try:
                t_rows = ws.get_all_records()
                break
            except Exception as e:
                if attempt < 2:
                    print(f"  Sheets API error ({t}), retrying ({attempt+1}/3): {e}")
                    time_module.sleep(2 ** attempt)
                else:
                    raise
        if t == 'NEW':
            # The NEW tab holds both levels for an arm like Bryse Wilson (PTeam AAA and
            # MLB). Each pass keeps its own level's rows (new_levels in the settings).
            # R5 has no such filter: its PTeam is the parent club.
            _n_all = len(t_rows)
            t_rows = [r for r in t_rows if str(r.get('PTeam', '')).strip().upper() == _new_lv]
            print(f"  NEW: kept {len(t_rows)} PTeam {_new_lv} rows, left out {_n_all - len(t_rows)} other rows")
        if t in ('NEW', _R5):
            # A player-ID pull tags every non-MLB game PTeam AAA, so a rehab or
            # assignment start at a lower level rode along: Cornielle's Single-A start
            # (820266) made his card 18 G / 17 GS against an official 17 / 16 and put
            # 60 Single-A pitches on the AAA ruler (2026-11-13, per Wally). Keep the
            # Triple-A games only, by the schedule's sport id for each gamePk. An MLB pass
            # keeps MLB games (sport id 1) by the same rule.
            _lvl = _game_sport_ids({str(r.get('PitchID', '')).split('_')[0] for r in t_rows} - {''})
            _drop = {pk for pk, sid in _lvl.items() if sid != {'AAA': 11, 'MLB': 1, 'AFL': 17}[_new_lv]}
            if _drop:
                _n_aaa = len(t_rows)
                t_rows = [r for r in t_rows if str(r.get('PitchID', '')).split('_')[0] not in _drop]
                print(f"  {t}: left out {_n_aaa - len(t_rows)} rows from {len(_drop)} games not at "
                      f"the {_new_lv} level: " + ', '.join(f"{pk} (sportId {_lvl[pk]})" for pk in sorted(_drop)))
            # A blank xwOBA on NEW that the MiLB corpus has priced is filled from the
            # corpus by PitchID (2026-11-13, per Wally): two blanks put Cornielle's NEW
            # hdERA at 3.93 against 4.00 on his corpus card. hdERA reads xwOBA only, and the
            # card reads no xBA or xSLG. scripts/ops/fill_new_xwoba_from_corpus.py writes
            # the same values into the tab for the other readers.
            _blank = [r for r in t_rows if str(r.get('xwOBA', '')).strip() == '' and r.get('PitchID')]
            if _blank:
                from cards.milb_corpus import corpus_xwoba
                try:
                    _cx = corpus_xwoba(r['PitchID'] for r in _blank)
                except FileNotFoundError as _e:
                    _cx = None
                    print(f"  {t}: {len(_blank)} blank xwOBA cells left blank; the MiLB corpus "
                          f"is absent ({_e}). Rebuild it with scripts/builders/milb2026_pull.py.")
                if _cx:
                    for r in _blank:
                        if str(r['PitchID']) in _cx:
                            r['xwOBA'] = float(_cx[str(r['PitchID'])])
                    print(f"  {t}: filled {len(_cx)} blank xwOBA cells from the MiLB corpus "
                          f"({len(_blank) - len(_cx)} blank cells have no corpus value). Write them "
                          f"to the tab: scripts/ops/fill_new_xwoba_from_corpus.py --tab {t} --apply")
        for r in t_rows:
            r['_card_team'] = t      # tag source team for per-team boxscore fetch
        all_rows.extend(t_rows)
        print(f"  {t}: {len(t_rows)} rows")

    # The corpus rows are already in MLB currency, by level (cards/milb_corpus.py).
    if not milb_corpus:
        _apply_runexp_currency(all_rows)

    # Recompute InZone from the plate coordinates, exactly as process_data
    # does before any stat touches the rows. The sheet's InZone column is
    # stamped at scrape time from FEED coordinates, and the Savant
    # PlateX/PlateZ backfill (2026-08-29) corrects the coordinates but not
    # the stamped flag, so the stored column goes stale after every
    # supplement run. Derive it; never trust the stamp.
    from pipeline.utils import compute_in_zone as _ciz_all
    for _r in all_rows:
        _r['InZone'] = _ciz_all(_r)

    # A season card is the regular season, as FanGraphs and the leaderboard report it. The
    # ROC tab also holds Triple-A playoff games. A date card still reads them.
    from pipeline.utils import AAA_TEAMS as _AAA_T
    if date_filter is None and any(t in _AAA_T for t in teams):
        from pipeline.fetch import aaa_postseason_game_pks
        _aaa_post = aaa_postseason_game_pks()
        all_rows = [r for r in all_rows if str(r.get('PitchID') or '').split('_')[0] not in _aaa_post]

    # Filter by date range (and optionally by pitcher name)
    from pipeline.utils import is_no_pitch as _is_no_pitch
    pitches_by_pitcher = defaultdict(list)
    ibb_by_pitcher = defaultdict(int)   # no-pitch IBB markers: TBF, not pitches
    game_dates_seen = set()
    team_dates = defaultdict(set)   # source team -> game dates (per-team boxscores)
    dates_by_pitcher = defaultdict(set)   # his own game dates, for the header stamp
    for row in all_rows:
        row_date = row.get('Game Date', '')
        if date_filter is not None:
            if row_date < date_filter[0] or row_date > date_filter[1]:
                continue
        pitcher_name = row.get('Pitcher', '')
        if pitcher_name:
            if filter_pitchers and pitcher_name not in filter_pitchers:
                continue
            if bats_filter and row.get('Bats') != bats_filter:
                continue
            # No-pitch IBB marker rows (PitchID *_00) are real batters faced
            # but not pitches (2026-08-27 audit): keep them OUT of every
            # per-pitch denominator (a marker even counted as a strike in
            # Strike%), but LEDGER them so the PA-denominated rates can
            # reconcile to official TBF.
            if _is_no_pitch(row):
                ibb_by_pitcher[pitcher_name] += 1
                if row_date:
                    game_dates_seen.add(row_date)
                    team_dates[row.get('_card_team', team)].add(row_date)
                    dates_by_pitcher[pitcher_name].add(row_date)
                continue
            pitches_by_pitcher[pitcher_name].append(row)
            if row_date:
                game_dates_seen.add(row_date)
                team_dates[row.get('_card_team', team)].add(row_date)
                dates_by_pitcher[pitcher_name].add(row_date)

    for _nm, _pl in corpus_players.items():
        if _nm in pitches_by_pitcher:
            ibb_by_pitcher[_nm] = _mc.ibb_count(_pl, pitches_by_pitcher[_nm])
    if milb_corpus:
        date_slug = f"{_mc.file_slug(milb_scope, _mc.parse_levels(milb_levels))}-{date_slug}"

    pitcher_names = sorted(pitches_by_pitcher.keys())
    # The season label reads the data's year, not today's: on 2027-01-01 a 2026 card
    # would read 2027 SEASON.
    if date_filter is None and game_dates_seen:
        display_date = str(max(game_dates_seen))[:4] + display_date[4:]
    print(f"  Found {len(pitcher_names)} pitchers across {len(game_dates_seen)} game dates: {', '.join(pitcher_names)}")

    # Season per-hand usage for the daily usage-bar ticks: ALL of a card
    # pitcher's rows in the tabs read this run, not just the date window
    # (all_rows is the full tab, so this is free). Scope caveat: a midseason
    # acquisition's rows cover his time on this card's team tab only, while
    # the table's shading baselines come from the all-team leaderboard row.
    season_hand_usage_by_pitcher = {}
    for row in all_rows:
        nm = row.get('Pitcher', '')
        if not nm or nm not in pitches_by_pitcher:
            continue
        bh, pt = row.get('Bats', ''), row.get('Pitch Type', '')
        if bh in ('L', 'R') and pt:
            d = season_hand_usage_by_pitcher.setdefault(
                nm, {'L': defaultdict(int), 'R': defaultdict(int)})
            d[bh][pt] += 1
    for nm, d in season_hand_usage_by_pitcher.items():
        for bh in ('L', 'R'):
            tot = sum(d[bh].values())
            d[bh] = ({pt: c / tot for pt, c in d[bh].items()} if tot else {})

    # Season cards stamp "Through <date>" PER PITCHER, inside the card loop
    # (2026-09-13, per Wally). The stamp used to be the tab's latest game
    # date, so a NEW-tab arm whose data ends May 20 read "Through Sep 12"
    # off another arm's rows, and the full and social cards disagreed
    # whenever one run was filtered and the other was not.

    if not pitcher_names:
        print(f"  No pitch data found for {team} — {date_label}")
        if filter_pitchers:
            print(f"  (filter_pitchers was set to: {filter_pitchers})")
        sys.exit(0)

    # Scratch-tab season cards: build the computed MLB-style context (Stuff+,
    # Loc+, xRV anchoring, percentile pools, nVAA/nHAA regressions) once for
    # all card pitchers. Heavy (loads the MLB pitch pickle) — scratch only.
    scratch_ctx = None
    _aaa_pool = None
    # NEW runs its AAA, MLB and AFL passes in one process, and _install_aaa_pools swaps four
    # module-level pools for their AAA twins. Clear them at the start of every pass: a pass
    # without the ruler then builds its MLB pools again. Until 2026-11-23 nothing cleared them,
    # so the MLB card of a NEW run tinted Strike%, Whiff%, the run-value cell and the HR/FB
    # and PU bubbles against AAA (measured: a different image from a clean MLB render).
    # install_season clears them, and the caches of a past season as well.
    _yrs_by = {nm: {str(r.get('Game Date', ''))[:4] for r in pl} for nm, pl in pitches_by_pitcher.items()}
    _card_yrs = set().union(*_yrs_by.values())
    _past = None
    if _new_lv == 'MLB' and _card_yrs & SEASON_POOL_YEARS:
        if len(_card_yrs) > 1:
            sys.exit('These MLB rows are from more than one season: '
                     + '; '.join(f"{nm} {', '.join(sorted(y))}" for nm, y in sorted(_yrs_by.items()) if y & SEASON_POOL_YEARS)
                     + f". A card reads on one season's scale. Run the past-season pitchers on their own (--pitchers), one "
                       "season at a time (--start and --end).")
        _past = next(iter(_card_yrs))
        # Every grade is recomputed on the season's own models: a stamped cell is on the 2026 scale.
        for _pl in pitches_by_pitcher.values():
            for _r in _pl:
                _r['Stuff+'] = _r['Loc+'] = ''
    install_season(_past)
    if _past:
        fip_constant = _SEASON_POOL['fipConstant']
        era_plus_constants = _SEASON_POOL['eraPlusConstants']
    if aaa_ruler and _new_lv == 'MLB':
        # The NEW MLB pass is the MLB card: MLB rows on MLB averages.
        print("  AAA ruler off: NEW MLB pass (MLB rows on the MLB ruler)")
        aaa_ruler = False
    if aaa_ruler and not scratch_tab:
        # The settings block keeps aaa_ruler on for NEW cards; an MLB card (team "" or an
        # MLB team) and a ROC/AAA team-tab card read the shipped leaderboard instead.
        print("  AAA ruler off: this card reads a team tab (MLB ruler, shipped leaderboard)")
        aaa_ruler = False
    if aaa_ruler:
        if not (scratch_tab and is_multi_game):
            sys.exit('AAA ruler: scratch-tab (team NEW, R5 or a tab) or MiLB-corpus season and '
                     'date-range cards only. A single game reads the MLB outing pool, and a '
                     'team-tab card reads the shipped leaderboard.')
        _aaa_pool = load_aaa_pitcher_pool()
        # Every grade is recomputed on the AAA shift, so a stamped MLB cell is set aside.
        _n_cells = 0
        for _pl in pitches_by_pitcher.values():
            for _r in _pl:
                for _c in ('Stuff+', 'Loc+'):
                    if _r.get(_c) not in (None, ''):
                        _n_cells += 1
                    _r[_c] = ''
        if _n_cells:
            print(f"  AAA ruler: {_n_cells} MLB-anchored grade cells set aside, regraded vs AAA")
    if scratch_tab and is_multi_game:
        print("\nStep 1b: Computing scratch-tab " + ("AAA" if _aaa_pool else "MLB") + "-style context...")
        try:
            _norm = {nm: [_normalize_scratch_pitch(r) for r in pl]
                     for nm, pl in pitches_by_pitcher.items()}
            scratch_ctx = _build_scratch_league_context(_norm, stuff_k_shrink=K_SHRINK_DAILY,
                                                        aaa=_aaa_pool, keep_cont=bool(_aaa_pool))
            scratch_ctx['ibb_by_pitcher'] = dict(ibb_by_pitcher)
        except Exception as _e:
            import traceback; traceback.print_exc()
            print(f"  WARNING: scratch context failed ({_e}) — rendering MiLB-style")
    elif start_date is not None or compute_from_pitches:
        # WINDOW cards — single game OR partial date range (2026-07-18, per
        # Wally): Stuff+/Loc+ are computed from JUST the window's
        # pitches as the plain average of per-pitch grades (no shrink), scored
        # against the season league anchors. Full-season cards (start_date
        # None) keep the season leaderboard values — EXCEPT --all-levels
        # cross-level cards (compute_from_pitches), which have no combined
        # leaderboard row and so are graded from their combined pitches too.
        print("\nStep 1b: Computing Stuff+/Loc+ context from pitches...")
        try:
            _norm = {nm: [_normalize_scratch_pitch(r) for r in pl]
                     for nm, pl in pitches_by_pitcher.items()}
            scratch_ctx = _build_scratch_league_context(_norm, stuff_k_shrink=K_SHRINK_DAILY)
            scratch_ctx['ibb_by_pitcher'] = dict(ibb_by_pitcher)
        except Exception as _e:
            import traceback; traceback.print_exc()
            print(f"  WARNING: daily Stuff+/Loc+ context failed ({_e}) — omitting those columns")
    if _past and scratch_ctx is None:
        sys.exit(f'{_past} ruler: the context failed (traceback above), and a {_past} card must not '
                 'render on 2026 rulers. Fix the error and run it again.')
    if _aaa_pool and scratch_ctx is None:
        sys.exit('AAA ruler: the scratch context failed (traceback above), and a AAA card '
                 'must not render on MLB rulers. Fix the error and rerun.')
    if scratch_ctx is not None:
        # A single-game card fills RunExp and xwOBA from the league tables
        # before the backfill (see _compute_scratch_pitcher_context); season
        # and date-range cards never estimate.
        scratch_ctx['xrv_estimate'] = not is_multi_game

    # Step 2: Fetch boxscore stats (per source team, aggregated across game dates)
    print("\nStep 2: Fetching boxscore stats from MLB API...")
    box_stats = {}
    _single_date = len(game_dates_seen) == 1
    if scratch_tab:
        # Scratch-tab mode: the rows' PitchIDs embed the game_pks the data
        # came from (Pitcher2026 player_id pulls), so fetch exactly those
        # boxscores — works for MLB and MiLB feeds alike. WINDOW rows only:
        # summing every gamePk on the tab gave a 09-12 daily card the season
        # line (17.2 IP / 34 K) instead of the outing's (2026-09-13, per Wally).
        _pks = sorted({str(r.get('PitchID', '')).split('_')[0]
                       for _pl in pitches_by_pitcher.values() for r in _pl
                       if r.get('PitchID')} - {''})
        print(f"  Fetching {len(_pks)} boxscores from scratch-tab game IDs...")
        for _pk in _pks:
            _bx = fetch_boxscore(_pk) or {}
            for pbox in _bx.get('pitchers', []):
                nk = _normalize_name(pbox.get('name', ''))
                if not nk:
                    continue
                if nk not in box_stats:
                    box_stats[nk] = {k: 0 for k in ('outs', 'r', 'er', 'h', 'so', 'bb', 'hr', 'tbf', 'g', 'gs', 'wins', 'losses', 'saves', 'holds')}
                for k in ('outs', 'r', 'er', 'h', 'so', 'bb', 'hr', 'tbf', 'wins', 'losses', 'saves', 'holds'):
                    box_stats[nk][k] += pbox.get(k, 0)
                box_stats[nk]['g'] += 1
                if pbox.get('is_starter'):
                    box_stats[nk]['gs'] += 1
    for t in ([] if scratch_tab else teams):
      _t_dates = sorted(team_dates.get(t, ()))
      if not _t_dates:
          continue
      if game_pk and _single_date:
          # Explicit game PK (live/in-progress): the per-date path handles it.
          day_boxes = [fetch_boxscores_for_team(_t_dates[0], t, include_live=True, game_pk=game_pk)]
      else:
          day_boxes = fetch_boxscores_for_team_dates(_t_dates, t, include_live=bool(game_pk))
      for day_box in day_boxes:
        for pname, pbox in day_box.items():
            nk = _normalize_name(pname)
            if nk not in box_stats:
                box_stats[nk] = {k: 0 for k in ('outs', 'r', 'er', 'h', 'so', 'bb', 'hr', 'tbf', 'g', 'gs', 'wins', 'losses', 'saves', 'holds')}
            for k in ('outs', 'r', 'er', 'h', 'so', 'bb', 'hr', 'tbf', 'wins', 'losses', 'saves', 'holds'):
                box_stats[nk][k] += pbox.get(k, 0)
            box_stats[nk]['g'] += 1
            if pbox.get('is_starter'):
                box_stats[nk]['gs'] += 1
    print(f"  Found boxscore data for: {', '.join(box_stats.keys())}")

    # Step 3: Look up MLB IDs and metadata
    print("\nStep 3: Looking up MLB player IDs...")
    mlb_cache = load_mlb_id_cache()

    # Step 4: Generate cards
    # Expected-movement models: presence is the season-layout switch.
    xmove_models = load_xmove_models()
    print(f"  Loaded expected-movement models for {len(xmove_models)} pitch-type+hand groups")
    xmove_physics = load_xmove_physics() if xmove_basis == 'physics' else {}

    print("\nStep 4: Generating cards...")
    generated = []

    for pitcher_name in pitcher_names:
        # "Through <his last game>" on season cards: where HIS data ends,
        # not the tab's (see the note above the loop). Matches the hitter
        # card's "Through May 31". Dates are 'YYYY-MM-DD' strings.
        card_date = display_date
        if start_date is None and end_date is None and dates_by_pitcher.get(pitcher_name):
            try:
                _ld = datetime.strptime(max(dates_by_pitcher[pitcher_name]), '%Y-%m-%d')
                card_date = (f"{display_date}  ·  Through "
                             f"{_ld.strftime('%b %d').replace(' 0', ' ')}")
            except ValueError as _e:
                print(f"  [WARN] {pitcher_name}: unparseable Game Date "
                      f"{max(dates_by_pitcher[pitcher_name])!r} ({_e}); "
                      f"header carries no Through date")
        if pitcher_name in corpus_players:
            # The levels replace 'Season': the corpus is tracked games, not his year.
            card_date = card_date.replace(
                display_date, corpus_players[pitcher_name]['label']
                + (f"  ·  {display_date}" if date_filter is not None else ''), 1)
        if _new_lv == 'AFL':
            # '2026 AFL', as on a corpus AFL card: the AFL is not his season.
            card_date = card_date.replace(display_date, display_date[:4] + ' AFL', 1)
        if _aaa_pool:
            # Before any 'Through' date, so the social kicker (which drops it) keeps it.
            _head = card_date.split('  ·  Through')[0]
            card_date = card_date.replace(_head, _head + ' vs AAA', 1)
        pitches = pitches_by_pitcher[pitcher_name]
        print(f"\n  --- {pitcher_name} ({len(pitches)} pitches) ---")

        # Per-pitcher leaderboard key. In explicit / scratch mode this is the
        # single global team label (unchanged behavior); in auto whole-season
        # mode it is this arm's own resolved label (e.g. 2TM for a traded arm).
        eff_team = pitcher_team_label.get(pitcher_name, team)

        # Get hand from pitch data
        hand = pitches[0].get('Throws', 'R') if pitches else 'R'

        # Look up MLB ID
        mlb_id = (corpus_players[pitcher_name]['mlbId'] if pitcher_name in corpus_players
                  else lookup_mlb_id(pitcher_name, teams[0], mlb_cache))
        print(f"  MLB ID: {mlb_id}")

        # Get age from MLB API
        meta = fetch_player_metadata(mlb_id)
        age = meta['age']
        # Use hand from sheet data (more reliable for current game)
        if not hand: hand = meta['hand']

        # Get boxscore stats
        box = box_stats.get(_normalize_name(pitcher_name))
        if not box:
            if scratch_tab:
                # Scratch-tab data has no official boxscore trail — render the
                # card from pitch-level data with zeroed line-score fields.
                box = {'outs': 0, 'g': 0, 'gs': 0, 'w': 0, 'l': 0, 'sv': 0,
                       'er': 0, 'r': 0, 'h': 0, 'hr': 0, 'so': 0, 'bb': 0,
                       'hbp': 0, 'tbf': 0}
            else:
                print(f"  WARNING: No boxscore data found for {pitcher_name}, skipping")
                continue

        ip_str = outs_to_ip_str(box['outs'])
        ip_float = box['outs'] / 3.0
        pitch_count = len(pitches_by_pitcher[pitcher_name])
        outing_pp = (None, None)   # Pitching+ outing grade — single-game only
        social_atoms = None        # PitchID->atom fallbacks for the social card
        if scratch_ctx is not None:
            social_atoms = _social_atom_maps(
                scratch_ctx['norm_by_pitcher'].get(pitcher_name) or [], scratch_ctx)
            print(f"  Social atoms: {len(social_atoms['stuff'])} Stuff+, "
                  f"{len(social_atoms['loc'])} Loc+ of {pitch_count} pitches")

        if is_multi_game:
            # Season/range stat line: G, IP, ERA, SIERA, K%, BB%, Zone%, Whiff%, GB%
            era_val = round(box['er'] * 9 / ip_float, 2) if ip_float > 0 else None

            # Compute Zone%, Whiff%, GB% from pitch data
            pp = pitches
            iz_results = [compute_iz(p) for p in pp]
            iz_count = sum(1 for r in iz_results if r is True)
            total_p = sum(1 for r in iz_results if r is not None)
            swings = [p for p in pp if is_swing(p)]
            whiffs = [p for p in pp if p.get('Description') in WHIFF_DESCRIPTIONS]
            bip_all = [p for p in pp if p.get('BBType') and not str(p.get('BBType', '')).startswith('bunt')]
            gb_count = sum(1 for p in bip_all if p.get('BBType') == 'ground_ball')
            fb_count = sum(1 for p in bip_all if p.get('BBType') in ('fly_ball', 'popup'))
            n_bip = len(bip_all)

            zone_pct = iz_count / total_p if total_p > 0 else None
            whiff_pct = len(whiffs) / len(swings) if swings else None
            gb_pct = gb_count / n_bip if n_bip > 0 else None

            siera_val = compute_siera(box['so'], box['bb'], box['tbf'],
                                      gb_count, fb_count, box.get('gs', 0), box.get('g', 1),
                                      siera_constant)
            # FIP = (13*HR + 3*(BB+HBP) - 2*K) / IP + cFIP. Computed from the
            # box like ERA and SIERA, so it honours the card's date range
            # instead of pulling a season figure off the leaderboard.
            # It earns the slot because ERA and SIERA sit far apart (r = .44);
            # FIP is between them (.73 with ERA, .63 with SIERA).
            fip_val = (((13 * box.get('hr', 0)
                         + 3 * (box.get('bb', 0) + box.get('hbp', 0))
                         - 2 * box.get('so', 0)) / ip_float) + fip_constant
                       ) if ip_float > 0 else None

            # Headline strip = context (G/GS/IP) + the two rate stats that are
            # NOT bubbles (ERA/SIERA). Everything else (K%, BB%, Zone%, Whiff%,
            # GB%) lives only in the percentile bubbles — no duplication.
            stat_headers = ['G', 'GS', 'IP', 'ERA', 'FIP', 'SIERA']
            stat_values = [
                str(box.get('g', len(game_dates_seen))),
                str(box.get('gs', 0)),
                ip_str,
                f"{era_val:.2f}" if era_val is not None else '—',
                f"{fip_val:.2f}" if fip_val is not None else '—',
                f"{siera_val:.2f}" if siera_val is not None else '—',
            ]

            # Scratch-tab MiLB arms: the FIP/SIERA above used the MLB constants,
            # which the failure log measures +0.43 FIP low at AAA and does not
            # know for A+/AA, and FanGraphs publishes no minor-league SIERA at
            # all. Same rule as ROC rows: FIP and xFIP come from the FanGraphs
            # minors endpoint, IP-weighted across the levels he pitched at, and
            # xFIP takes SIERA's slot. Gated on the DATA: an MLB arm on a scratch
            # tab has no FG minors row and keeps the box trio. Every fallback
            # announces itself.
            # The corpus covers tracked games only, and the FG line covers his whole
            # minor league year, so the two would share a strip with different
            # samples. It shows ERA from the box and leaves FIP and SIERA blank.
            if pitcher_name in corpus_players and corpus_players[pitcher_name]['mlb_only']:
                pass
            elif milb_corpus:
                stat_headers = stat_headers[:4]
                stat_values = stat_values[:4]
            elif date_filter is None and eff_team in _AAA_T:
                # ROC season: FanGraphs' Rochester FIP and xFIP from the row. The box
                # formula above reads the MLB constant, and FanGraphs has no minor
                # league SIERA.
                _rocr = pctl_by_name.get((pitcher_name, eff_team)) or {}
                if _rocr.get('fip') is not None and _rocr.get('xFIP') is not None:
                    stat_headers = ['G', 'GS', 'IP', 'ERA', 'FIP', 'xFIP']
                    stat_values[4] = f"{_rocr['fip']:.2f}"
                    stat_values[5] = f"{_rocr['xFIP']:.2f}"
            # An AFL card keeps its box line: the FanGraphs minors line is his season
            # across levels, not the AFL.
            elif scratch_tab and mlb_id is not None and _new_lv not in ('MLB', 'AFL'):
                from pipeline.fg_overrides import fetch_milb_pitcher_line
                _yrs = [int(str(p.get('Game Date'))[:4]) for p in pitches
                        if str(p.get('Game Date', ''))[:4].isdigit()]
                _fgl = None
                try:
                    _fgl = fetch_milb_pitcher_line(int(mlb_id), max(_yrs) if _yrs else 2026)
                except (RuntimeError, OSError, ValueError, KeyError) as _e:
                    print(f"  FG minors line unavailable ({_e}); keeping box FIP/SIERA")
                if _fgl:
                    print(f"  FG minors line: {_fgl['ip']:.1f} IP across levels {_fgl['levels']}: "
                          f"ERA {_fgl['era']:.2f} FIP {_fgl['fip']:.2f} xFIP {_fgl['xfip']:.2f}"
                          + (f"  (box ERA {era_val:.2f})" if era_val is not None else ''))
                    stat_headers = ['G', 'GS', 'IP', 'ERA', 'FIP', 'xFIP']
                    stat_values[4] = f"{_fgl['fip']:.2f}"
                    stat_values[5] = f"{_fgl['xfip']:.2f}"
                else:
                    print("  FG minors: no row for this arm; keeping box FIP/SIERA")
        else:
            # Single-game stat line — xRV is now shown per-pitch-type as
            # PitchRV/xPitchRV in the metrics table; no need to duplicate it
            # in the box-score header.
            whiff_count = sum(1 for p in pitches if p.get('Description') in WHIFF_DESCRIPTIONS)
            # CSW% lives in the metrics table (per pitch type), not here.
            stat_headers = ['IP', 'P', 'TBF', 'R', 'ER', 'K', 'BB', 'Whiffs']
            stat_values = [ip_str, str(pitch_count), str(box['tbf']), str(box['r']),
                           str(box['er']), str(box['so']), str(box['bb']), str(whiff_count)]

            # Pitching+ — the outing grade, single-game cards only. Scored
            # from the normalized window pitches so the atom fallbacks (a
            # fresh game whose sheet grade cells are still blank) type-match
            # the pipeline scorers.
            if scratch_ctx is not None and scratch_ctx.get('outing_pool'):
                _np_ = scratch_ctx['norm_by_pitcher'].get(pitcher_name) or []
                _atoms = scratch_ctx.get('stuff_atoms_by_pid') or {}
                _lfn = scratch_ctx.get('loc_atom_fn')

                def _stuff_of(q):
                    v = sf(q.get('Stuff+'))
                    return v if v is not None else _atoms.get(str(q.get('PitchID')))

                def _loc_of(q):
                    v = sf(q.get('Loc+'))
                    if v is not None:
                        return v
                    return _lfn(q) if _lfn else None

                # The social renderer's atom maps are built above for every
                # scratch-context card (_social_atom_maps); _stuff_of/_loc_of
                # here resolve the same atoms for the outing grade.
                # The xRV slot before the backfill (2026-09-21, per Wally)
                # takes the same league-table fill the social table uses, so
                # the tile and the table read one xRV. Measured on 9,224
                # second-half 2026 outings with the tables fit on the first
                # half (scripts/research/cards/pplus_outing_xrv_estimate.py):
                # a league-average slot moved the rounded grade against the
                # next-day rerun on 46% of outings (68% of starts, 5.9% by
                # 2+ points); the fill moves 10% (17% of starts, none by
                # 2+), mean gap 0.10 pts, p95 0.30. A backfilled game passes
                # through untouched, so the rerun still self-corrects.
                _np_pp, _np_est = _xrv_fill_estimates(_np_)
                outing_pp = _outing_pitching_plus(
                    _np_pp, scratch_ctx['outing_pool'], _stuff_of, _loc_of)
                if outing_pp[0] is not None:
                    print(f"  Pitching+ (outing): {half_up(outing_pp[0])} "
                          f"({_ordinal(outing_pp[1])} pctl)")
                    # Every degrade announces itself: the fill stands in for
                    # the supplement until the rerun; with nothing to fill
                    # from, the slot scores league-average and the grade
                    # leans on process only.
                    if _np_est:
                        print(f"  xRV slot of Pitching+: {_np_est} of "
                              f"{len(_np_)} pitches estimated from feed "
                              "columns (Savant backfill pending)")
                    elif not _compute_pitch_xrv(_np_pp):
                        print("  [WARN] Pitching+ scored without xRV — no "
                              "RunExp/xwOBA on these pitches and nothing "
                              "to estimate from")
                    stat_headers = stat_headers + ['PITCHING+']
                    # Value only (2026-08-28, per Wally): the percentile
                    # lives in the cell tint, not the text.
                    stat_values = stat_values + [f"{half_up(outing_pp[0])}"]

        print(f"  Stat line: {' | '.join(f'{h}:{v}' for h,v in zip(stat_headers, stat_values))}")

        # Fetch headshot
        headshot = fetch_headshot(mlb_id)

        # Format display name
        parts = pitcher_name.split(', ')
        if len(parts) == 2:
            display_name = f"{parts[1]} {parts[0]}".upper()
            last_name = parts[0]
        else:
            display_name = pitcher_name.upper()
            last_name = pitcher_name

        # Percentile row for the bubble panel — match the exact (name, team)
        # FIRST, then fall back to mlbId. (name, team) must win: a pitcher with
        # rows on multiple teams (e.g. a ROC arm with an MLB call-up) shares ONE
        # mlbId, so a by-id lookup returns whichever row hashed last — often the
        # wrong team's tiny sample. Season cards only (single-game cards have no
        # season percentile context); pass None otherwise so the panel is empty.
        pctl_row = None
        scratch_pitch_lb, scratch_locplus = {}, {}
        if scratch_ctx is not None:
            # WINDOW context (single game, date range, or scratch tab): all
            # grades computed from just these pitches — plain averages of
            # per-pitch values vs the season league anchors.
            pctl_row, scratch_pitch_lb, scratch_locplus = \
                _compute_scratch_pitcher_context(pitcher_name, scratch_ctx)
            print(f"  Window context: Stuff+ {pctl_row.get('stuffScore')} | "
                  f"Loc+ {pctl_row.get('locPlus')}")
            # hdERA/hpERA for scratch season cards: scored from the window
            # row + published pool constants, the same pattern Pitcher+
            # uses just above (metadata pitcherPlusBaseline).
            _epc = era_plus_constants
            if _epc and pctl_row is not None:
                from pipeline.eraplus import score_scratch_row
                _dh, _ph = score_scratch_row(
                    (dict(pctl_row, stuffScore=pctl_row.get('_stuffScoreMLB'),
                          locPlus=pctl_row.get('_locPlusMLB'))
                     if _aaa_pool else pctl_row),
                    scratch_ctx['norm_by_pitcher'].get(pitcher_name) or [],
                    box.get('g'), box.get('gs'), eff_team, _epc)
                # The pipeline scores no hdERA on a ROC/AAA row: its xwOBA channel reads a
                # level shift of +0.77 runs. Every card with minor league rows follows.
                if pitcher_name in corpus_players and not corpus_players[pitcher_name]['mlb_only']:
                    _dh = None
                # Under the AAA ruler hdERA is rebuilt on the AAA scale instead: the AAA
                # pool's anchor and z statistics with the slope measured on AAA (DH_B_AAA).
                if _aaa_pool:
                    from pipeline.eraplus import N0_XW
                    _dh = None
                    _hd = _aaa_pool.get('hdera')
                    _xw, _pa = pctl_row.get('xwOBA'), pctl_row.get('pa') or 0
                    if not _hd:
                        print(f"  hdERA left blank: {AAA_PITCHER_POOL} has no hdERA scale. "
                              f"Rebuild it: {AAA_POOL_BUILD_CMD}")
                    elif _xw is not None and _pa > 0:
                        _shr = (_xw * _pa + N0_XW * _hd['lgXw']) / (_pa + N0_XW)
                        _dh = round(_hd['anchor'] + _hd['dhB'] * (_shr - _hd['m']) / _hd['sd'], 2)
                if _past:
                    _ph = None      # a forecast of the next season on 2026 constants: off a past-season card
                pctl_row['hdERA'] = _dh
                # ERA and hdERA tiles rank in the card's pool (MLB, or AAA under the ruler);
                # low is good, so both invert.
                _lp = scratch_ctx.get('pitcher_pools') or {}
                pctl_row['era_pctl'] = _rank_in_mlb_pool(era_val if is_multi_game else None,
                                                          _lp.get('era') or [], invert=True)
                pctl_row['hdERA_pctl'] = _rank_in_mlb_pool(_dh, _lp.get('hdERA') or [], invert=True)
                pctl_row['hpERA'] = _ph
                # hdWAR of an earlier season (2026-12-03, per Wally): MLB cards only.
                if is_multi_game and not bats_filter and not _aaa_pool and (
                        corpus_players[pitcher_name]['mlb_only'] if pitcher_name in corpus_players
                        else _new_lv == 'MLB'):
                    _pw = _past_hdwar(mlb_id, pitches, box.get('outs'))
                    if _pw:
                        pctl_row['hWAR'], pctl_row['hWAR_pctl'] = _pw['hWAR'], _pw['hWAR_pctl']
                        # The hdERA that hdWAR is built on, so the two tiles agree (the pool holds the same one).
                        pctl_row['hdERA'] = _dh = _pw['hdERA']
                        pctl_row['hdERA_pctl'] = _rank_in_mlb_pool(_dh, _lp.get('hdERA') or [], invert=True)
                print(f"  Window context: hdERA {_dh} | hpERA {_ph}")
        elif is_multi_game:
            # (name, eff_team) wins over mlbId: a traded/called-up arm shares one
            # mlbId across team rows, so the by-name key targets the right row
            # (the combined 2TM/3TM row in auto whole-season mode).
            pctl_row = pctl_by_name.get((pitcher_name, eff_team)) \
                       or (pctl_by_id.get(str(int(mlb_id))) if mlb_id is not None else None)

        # Multi-game cards: the headline strip shows hdERA/hpERA in place of
        # FIP/SIERA. Season cards read them off the leaderboard row; date-range
        # cards use the window-scored pair from score_scratch_row above
        # (2026-08-24, per Wally — range cards previously kept the box-derived
        # FIP/SIERA trio).
        if pctl_row is not None and is_multi_game:
            _dh = pctl_row.get('hdERA')
            _ph = pctl_row.get('hpERA')
            if _dh is not None or _ph is not None:
                stat_headers = ['G', 'GS', 'IP', 'ERA', 'hdERA', 'hpERA']
                stat_values = [
                    str(box.get('g', len(game_dates_seen))),
                    str(box.get('gs', 0)),
                    ip_str,
                    f"{era_val:.2f}" if era_val is not None else '—',
                    f"{_dh:.2f}" if _dh is not None else '—',
                    f"{_ph:.2f}" if _ph is not None else '—',
                ]

        # hpERA from minor league pitches leaves the card (2026-11-17, per Wally). The card scores
        # it on the MLB scale with no level correction, and scripts/research/milb_fa/hpera_band.py
        # measured it as a weak MLB forecast whatever the sample (1,407 AAA arms 2023-2025:
        # next-season ERA on the MLB scale ran 1.1 runs above it on average, with a 10th-90th
        # miss of -0.7 to +3.4 that did not narrow from 100 to 400+ batters faced). A "rough
        # estimate" marker shipped first; next to a pitcher's MLB card it still read as a 4.05
        # projection beside a 7.11 ERA, so the tile and the header-strip column now go.
        # Gated on where the inputs came from.
        from pipeline.utils import AAA_TEAMS as _AAA_HP
        _cp = corpus_players.get(pitcher_name) if corpus_players else None
        if _cp is not None and not _cp['mlb_only']:
            _hp_src = 'AAA' if set(_cp['levels']) <= {'AAA', 'MLB'} else 'MiLB'
        elif scratch_tab and _new_lv == 'AFL':
            _hp_src = 'MiLB'
        elif scratch_tab and (_aaa_pool or _new_lv == 'AAA'):
            _hp_src = 'AAA'
        elif eff_team in _AAA_HP:
            _hp_src = 'AAA'
        else:
            _hp_src = None
        if (_hp_src or _past) and 'hpERA' in stat_headers:
            _i = stat_headers.index('hpERA')
            stat_headers = stat_headers[:_i] + stat_headers[_i + 1:]
            stat_values = stat_values[:_i] + stat_values[_i + 1:]
        # Build config
        config = {
            'hp_src': _hp_src,
            'display_name': display_name,
            'hand': hand,
            # display_team overrides the header label only; every data lookup
            # above stays keyed on eff_team (the tab/leaderboard identity).
            # A scratch-tab card under the AAA ruler reads AAA, not the tab name.
            'team': display_team or (corpus_players[pitcher_name]['club']
                                     if pitcher_name in corpus_players
                                     else ('AFL' if _new_lv == 'AFL'
                                           else ('AAA' if _aaa_pool and scratch_tab
                                                 else ('MLB' if _new_lv == 'MLB' else eff_team)))),
            'age': age,
            'game_date': card_date,
            'stat_headers': stat_headers,
        'drop_empty_bubbles': bool(scratch_tab),
            'stat_values': stat_values,
            # The social daily line reads H/ER/K/BB straight from the box.
            'social_box': dict(box) if box else {},
            'headshot': headshot,
            'mlb_id': mlb_id,
            'league_avgs': (scratch_ctx['league_avgs'] if _aaa_pool or _past else league_avgs),
            'overall_avgs': (scratch_ctx['overall_avgs'] if _aaa_pool or _past else overall_avgs),
            'pitcher_league_avgs': (scratch_ctx['overall_avgs'] if _aaa_pool or _past else overall_avgs),
            'aaa_ruler': bool(_aaa_pool),
            'past_season': _past,
            # xmove_models stays empty for daily → is_season False → daily layout
            # (RelZ/RelX kept, no RV pair). Stuff+/Loc+/nVAA/nHAA come
            # from the computed context maps below regardless.
            'xmove_models': xmove_models if is_multi_game else {},
            # Date-range card: season layout, but the zone panels take the
            # 1.3x window like a single game (2026-08-22, per Wally).
            'is_date_range': bool(is_multi_game and date_filter is not None),
            'pctl_row': pctl_row,
            # Pitching+ outing grade (value, percentile) — single-game daily
            # cards only; (None, None) elsewhere.
            'outing_pitching': outing_pp,
            'social_atoms': social_atoms,
            'pitch_locplus': (scratch_locplus if scratch_ctx is not None
                              else locplus_by_pitcher.get((pitcher_name, eff_team), {})),
            'pitch_lb': (scratch_pitch_lb if scratch_ctx is not None
                         else pitch_lb_by_pitcher.get((pitcher_name, eff_team), {})),
            'rv_mode': rv_mode,
            'social_rv': social_rv,
            'social_pctl': social_pctl,
            'social_xmove': xmove_models,
            'social_xmove_physics': xmove_physics,
            'xmove_basis': xmove_basis,
            'velo_in_plot': velo_in_plot,
            'stuff_place': stuff_place,
            'card_height': card_height,
            'pitch_qual': pitch_qual,
            # DAILY ONLY — his own season baselines (see _season_pitch_lb_for).
            'season_pitch_lb': _season_pitch_lb_for(pitcher_name, eff_team,
                                                    pitch_lb_by_pitcher),
            # DAILY ONLY — season per-hand usage for the usage-bar ticks.
            'season_hand_usage': season_hand_usage_by_pitcher.get(pitcher_name, {}),
            'opponent': _opponent_label(pitches),
        }

        # Output file — DateSlug-LastFirst format
        # Build LastFirst from pitcher_name ("Last, First" -> "LastFirst")
        if len(parts) == 2:
            name_slug = f"{parts[0]}{parts[1]}".replace(' ', '')
        else:
            name_slug = pitcher_name.replace(' ', '').replace(',', '')
        _hs = f"-vs{bats_filter}" if bats_filter else ""
        # The NEW MLB card takes its own suffix, so it never overwrites a team-tab MLB card.
        # The AFL card takes its own part too, or it overwrites the AAA card (both are -vsAAA).
        _aaa_s = (("-AFL" if _new_lv == 'AFL' else "")
                  + ("-vsAAA" if _aaa_pool else ("-NEWMLB" if _new_lv == 'MLB' else "")))
        output_file = os.path.join(output_dir, f"{date_slug}-{name_slug}{_hs}{_aaa_s}.png")

        # Render
        if social:
            output_file = os.path.join(output_dir,
                                       f"Social-{date_slug}-{name_slug}{_hs}{_aaa_s}.png")
            success = render_social_card(config, pitches, output_file)
        else:
            success = render_card(config, pitches, output_file)
        if success:
            print(f"  ✅ Saved: {output_file}")
            generated.append(output_file)
        else:
            print(f"  ❌ Failed to render")

    # Save MLB ID cache
    save_mlb_id_cache(mlb_cache)

    # Summary
    print(f"\n{'═'*60}")
    print(f"Generated {len(generated)} cards for {team} — {date_label}:")
    for f in generated:
        print(f"  {os.path.basename(f)}")
    print(f"{'═'*60}")


if __name__ == '__main__':
    main()

"""Resolve the released / elected-FA transaction rows to MLB person ids.

Input: data/_milb_fa/released_raw.csv and elected_fa_raw.csv (exported from
~/Downloads/released.numbers and "elected fa.numbers"). Each row is looked up
in the MLB transactions API on its own date; the name only picks the move out
of that day's list (same rule as scripts/builders/build_free_agents.py).
A row with no id, or more than one, is written to the unresolved file, never guessed.

    python3 scripts/research/milb_fa/resolve_ids.py
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from scripts.builders.build_free_agents import norm_name, transaction_ids  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')

# Rows the date + name lookup cannot settle, matched by hand on 2026-11-06 from
# that day's affiliate transactions (date, list name, team) -> id. Most are
# 'P.J.'-style names the list cut to one letter; position and level confirm each.
HAND = {
    ('2026-08-10', 'P', 'Boston Red Sox'): 686623,        # P.J. Labriola, LHP Greenville (A+)
    ('2026-08-05', 'P', 'Pittsburgh Pirates'): 680713,    # P.J. Hilson, OF Indianapolis (AAA)
    ('2026-08-04', 'Hwan Bae, Ji', 'New York Mets'): 678225,  # Jihwan Bae, CF Syracuse
    ('2026-08-04', 'D', 'St. Louis Cardinals'): 681884,   # D.J. Carpenter, RHP Springfield (AA)
    ('2026-07-31', 'Rodriguez, Luis', 'Houston Astros'): 812160,  # RHP Asheville (A+)
    ('2026-07-30', 'J', 'Houston Astros'): 641585,        # J.P. France, RHP Sugar Land (AAA)
    ('2026-07-29', 'D, Jose', 'Los Angeles Dodgers'): 691559,  # Jose D. Hernandez, SS Great Lakes
    ('2026-07-20', 'J', 'Seattle Mariners'): 686793,      # J.T. Arruda, SS Arkansas (AA)
    ('2026-07-19', 'T', 'Chicago White Sox'): 690996,     # T.J. McCants, OF Birmingham (AA)
    ('2026-07-05', 'C', 'San Diego Padres'): 702448,      # C.J. Widger, LHP Fort Wayne (A+)
    ('2026-06-11', 'T', 'Boston Red Sox'): 674674,        # T.J. Sikkema, LHP Worcester (AAA)
    ('2026-05-20', 'Miranda, Jose', 'San Diego Padres'): 669304,  # 3B El Paso (AAA)
    ('2026-03-26', 'E', 'Atlanta Braves'): 802991,        # E.J. Exposito, SS Columbus (AA)
    ('2026-03-26', 'J', 'Pittsburgh Pirates'): 685364,    # J.P. Massey, RHP Greensboro (A+)
    ('2026-11-02', 'Zavala, Samuel', 'Chicago White Sox'): 694214,  # no move listed; the only Samuel Zavala, CF
    ('2026-11-02', 'Rodriguez, Luis', 'Cleveland Guardians'): 800170,  # SS, per the move text
    ('2026-11-02', 'Ramos, Jose', 'New York Mets'): 682947,  # CF, per the move text
    ('2026-11-02', 'Rodriguez, Carlos', 'San Diego Padres'): 692025,  # C, per the move text
    ('2026-11-02', 'Rodríguez, Carlos', 'San Diego Padres'): 677578,  # RF, per the move text
    # offseason-sheet spellings, matched to that day's elected-FA moves
    ('2026-11-02', 'Santigo Espinal', 'Arizona Diamondbacks'): 669289,
    ('2026-11-02', 'Connor Capel', 'Colorado Rockies'): 668843,      # Conner Capel
    ('2026-11-02', 'Bria Metoyer', 'New York Mets'): 682260,         # already on the list
    ('2026-11-02', 'Adaum Boucher', 'Washington Nationals'): 694780,  # Adam Boucher
    # sheet-only, no elected-FA move in the API yet; the only active player of the name,
    # whose latest move is with that club
    ('2026-11-02', 'Brandon Leibrandt', 'Cincinnati Reds'): 605335,   # Louisville, 09-17
    ('2026-11-02', 'Anthony Banda', 'Minnesota Twins'): 607455,       # MIN, 10-29
    ('2026-11-02', 'Jason Foley', 'San Francisco Giants'): 671345,    # outrighted by SFG 10-29
    ('2026-11-02', 'Albert Pacheco', 'Colorado Rockies'): 691436,     # Alberto Pacheco, LHP (per Wally, milb.com)
}

rows = pd.concat([pd.read_csv(os.path.join(D, f'{f}_raw.csv'), dtype=str).assign(source=s)
                  for f, s in (('released', 'released'), ('elected_fa', 'elected FA'))],
                 ignore_index=True)
tx = transaction_ids(set(rows['Date']))
ids, why = [], []
for _, r in rows.iterrows():
    hand = HAND.get((r['Date'], r['Player'], r['Team']))
    hit = {hand} if hand else tx.get((r['Date'], norm_name(r['Player'])), set())
    ids.append(next(iter(hit)) if len(hit) == 1 else None)
    why.append('' if len(hit) == 1 else ('no transaction on that date' if not hit
                                         else 'ambiguous: ' + ','.join(map(str, sorted(hit)))))
rows['mlbId'] = pd.array(ids, dtype='Int64')
rows['unresolved'] = why

# Elected-MiLB-FA entries on Wally's 2026/27 offseason sheet that the Numbers lists
# lack are added (per Wally 2026-11-06), resolved by id the same way: that day's
# transactions only (a name search found the wrong Albert Pacheco, born 1970s).
import re  # noqa: E402
import urllib.parse  # noqa: E402
import urllib.request  # noqa: E402

import openpyxl  # noqa: E402

from pipeline.fetch import TEAM_NAME_TO_ABBREV  # noqa: E402

ABBR_TO_NAME = {}
for full, ab in TEAM_NAME_TO_ABBREV.items():
    if full in set(rows.Team):
        ABBR_TO_NAME[ab] = full
CELL = re.compile(r'^\s*(?:(\d{1,2})/(\d{1,2}):\s*)?([A-Z0-9/]+)\s+(.+?)(\*?)\s*(?:\(([^)]*)\))?\s*$')
known = set(zip(rows.Team.map(TEAM_NAME_TO_ABBREV), rows.Player.map(norm_name)))
known_names = set(rows.Player.map(norm_name))
wb = openpyxl.load_workbook(os.path.join(D, 'offseason_2026_27.xlsx'), data_only=True)
add, add_dates = [], set()
for tab in wb.sheetnames:
    if tab not in ABBR_TO_NAME:
        continue
    sh = list(wb[tab].iter_rows(values_only=True))
    hdr = [str(h or '').strip() for h in sh[1]]
    j = hdr.index('Elected MiLB FA')
    for r in sh[2:]:
        m = CELL.match(str(r[j] or ''))
        if not r[j] or not m:
            continue
        mo, dy, pos, name, _, lvl = m.groups()
        nn = norm_name(name)
        if (tab, nn) in known or nn in known_names:
            continue
        date = f'2026-{int(mo):02d}-{int(dy):02d}' if mo else ''
        add.append({'Date': date, 'Transaction Type': 'elected free agency', 'Player': name.strip(),
                    'Position': pos, 'Team': ABBR_TO_NAME[tab], 'Level': lvl or '', 'source': 'sheet elected FA'})
        if date:
            add_dates.add(date)
tx2 = transaction_ids(add_dates) if add_dates else {}
for a in add:
    hand = HAND.get((a['Date'], a['Player'], a['Team']))
    hit = {hand} if hand else tx2.get((a['Date'], norm_name(a['Player'])), set())
    a['mlbId'] = next(iter(hit)) if len(hit) == 1 else None
    a['unresolved'] = '' if len(hit) == 1 else ('sheet entry: no id' if not hit else
                                                 'sheet entry: ambiguous ' + ','.join(map(str, sorted(hit))))
if add:
    add = pd.DataFrame(add)
    add['mlbId'] = pd.array(add['mlbId'], dtype='Int64')
    add = add[~add.mlbId.isin(rows.mlbId.dropna())]
    print(f'sheet-only elected FA entries: {len(add)}, resolved {add.mlbId.notna().sum()}')
    rows = pd.concat([rows, add], ignore_index=True)
tmp = os.path.join(D, '_resolved.tmp.csv')
rows.to_csv(tmp, index=False)
os.replace(tmp, os.path.join(D, 'resolved.csv'))
print(f'{rows.mlbId.notna().sum()} of {len(rows)} rows resolved, '
      f'{rows.mlbId.dropna().nunique()} unique players')
print(rows.loc[rows.mlbId.isna(), ['Date', 'Player', 'Team', 'source', 'unresolved']].to_string())

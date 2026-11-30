"""Positions from Wally's 2026/27 MLB Offseason sheet (one tab per club).

Reads data/_milb_fa/offseason_2026_27.xlsx (a Drive export of the sheet),
the 'Elected MLB FA/Non-tendered', 'Elected MiLB FA' and 'Released' columns, each cell 'MM/DD: POS Name (LEVEL)',
with the cell to its right being 'New Team'. Matches each entry to an mlbId on
the FA list by club plus normalized name (a name that matches two ids, or none,
is printed and skipped). Writes data/_milb_fa/sheet_positions.csv:
mlbId, SheetPos, SheetNewTeam, SheetResigned.

    python3 scripts/research/milb_fa/sheet_positions.py
"""
import os
import re
import sys

import openpyxl
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline.fetch import TEAM_NAME_TO_ABBREV  # noqa: E402
from scripts.builders.build_free_agents import norm_name  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
CELL = re.compile(r'^\s*(?:\d{1,2}/\d{1,2}:\s*)?([A-Z0-9/]+)\s+(.+?)(\*?)\s*(?:\(([^)]*)\))?\s*$')

res = pd.read_csv(os.path.join(D, 'resolved.csv'), dtype={'mlbId': 'Int64'})
res['abbr'] = res.Team.map(TEAM_NAME_TO_ABBREV).fillna(res.Team)
res['nn'] = res.Player.map(norm_name)
key = res.groupby(['abbr', 'nn']).mlbId.agg(lambda s: set(int(x) for x in s))
by_name = res.groupby('nn').mlbId.agg(lambda s: set(int(x) for x in s))

wb = openpyxl.load_workbook(os.path.join(D, 'offseason_2026_27.xlsx'), data_only=True)
out, miss = [], []
for tab in wb.sheetnames:
    if len(tab) != 3:
        continue
    ws = wb[tab]
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(h or '').strip() for h in rows[1]]
    for col in ('Elected MLB FA/Non-tendered', 'Elected MiLB FA', 'Released'):
        if col not in hdr:
            print(f'{tab}: no {col!r} column')
            continue
        j = hdr.index(col)
        for r in rows[2:]:
            cell = r[j]
            if not cell:
                continue
            m = CELL.match(str(cell))
            if not m:
                miss.append((tab, col, cell, 'unparsed'))
                continue
            pos, name, star, lvl = m.groups()
            ids = key.get((tab, norm_name(name)), set()) or (by_name.get(norm_name(name), set())
                                                             if len(by_name.get(norm_name(name), set())) == 1 else set())
            if len(ids) != 1:
                miss.append((tab, col, cell, 'no id' if not ids else f'ambiguous {sorted(ids)}'))
                continue
            out.append({'mlbId': next(iter(ids)), 'SheetPos': pos, 'SheetLevel': lvl or '',
                        'SheetNewTeam': (str(r[j + 1]).strip() if j + 1 < len(r) and r[j + 1] else ''),
                        'SheetResigned': bool(star), 'SheetCol': col, 'SheetTab': tab})
df = pd.DataFrame(out)
# a player listed twice keeps one entry: MLB FA, then elected MiLB FA, then released
order = {'Elected MLB FA/Non-tendered': 0, 'Elected MiLB FA': 1, 'Released': 2}
df = df.assign(_o=df.SheetCol.map(order)).sort_values('_o').drop_duplicates('mlbId', keep='first').drop(columns='_o')
df.to_csv(os.path.join(D, 'sheet_positions.csv'), index=False)
print(len(df), 'players with a sheet position;', len(miss), 'entries not matched')
print(df.SheetPos.value_counts().to_dict())
print('with a New Team:', (df.SheetNewTeam != '').sum(), ' re-signed (*):', df.SheetResigned.sum())
for m in miss[:40]:
    print('  ', m)

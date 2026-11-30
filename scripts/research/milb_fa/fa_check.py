"""Who on the FA list is NOT actually a free agent. Writes data/_milb_fa/not_free.csv.

A player is dropped when any of these says he is under contract or gone:
  * the MLB transactions API by id (signing_status.py): an affiliated signing,
    selected contract, claim, trade or purchase after his last list move, with
    no later release / free-agency move; or a later retirement
  * Wally's offseason sheet: a 'New Team' beside his elected / released entry
  * the hand-kept SIGNED / RETIRED / REMOVED ids in scripts/builders/build_free_agents.py
~/Downloads/milb_transactions_master.csv is the CROSS-CHECK: it has no ids, so a
name match there never drops anyone by itself; disagreements with the API are printed.

    python3 scripts/research/milb_fa/fa_check.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from scripts.builders.build_free_agents import REMOVED, RETIRED, SIGNED, norm_name  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
BIND = {'signing', 'signed', 'selected contract', 'claimed', 'traded', 'acquired', 'purchased'}
FREE = {'released', 'elected free agency'}

res = pd.read_csv(os.path.join(D, 'resolved.csv'), dtype={'mlbId': 'Int64'})
res = res[res.mlbId.notna()]
last = res.sort_values('Date').groupby('mlbId').tail(1).set_index('mlbId')
api = pd.read_csv(os.path.join(D, 'signing_status.csv')).set_index('mlbId')
sheet = pd.read_csv(os.path.join(D, 'sheet_positions.csv')).set_index('mlbId')

# sheet New Team, including entries whose spelling did not match an id: last name within the club tab
import openpyxl  # noqa: E402
from pipeline.fetch import TEAM_NAME_TO_ABBREV  # noqa: E402
import re  # noqa: E402
CELL = re.compile(r'^\s*(?:\d{1,2}/\d{1,2}:\s*)?([A-Z0-9/]+)\s+(.+?)(\*?)\s*(?:\(([^)]*)\))?\s*$')
res['abbr'] = res.Team.map(TEAM_NAME_TO_ABBREV)
res['nn'] = res.Player.map(norm_name)
res['last'] = res.nn.str.split().str[-1]
wb = openpyxl.load_workbook(os.path.join(D, 'offseason_2026_27.xlsx'), data_only=True)
newteam = {}
for tab in wb.sheetnames:
    if len(tab) != 3:
        continue
    sh = list(wb[tab].iter_rows(values_only=True))
    hdr = [str(h or '').strip() for h in sh[1]]
    for col in ('Elected MLB FA/Non-tendered', 'Elected MiLB FA', 'Released'):
        j = hdr.index(col)
        for r in sh[2:]:
            nt = r[j + 1] if j + 1 < len(r) else None
            m = CELL.match(str(r[j] or ''))
            if not (r[j] and nt and m):
                continue
            nn = norm_name(m.group(2))
            cand = res[(res.abbr == tab) & (res.nn == nn)].mlbId.unique()
            if len(cand) != 1:
                cand = res[(res.abbr == tab) & (res['last'] == nn.split()[-1])].mlbId.unique()
            if len(cand) == 1:
                newteam[int(cand[0])] = f'{m.group(2).strip()} -> {str(nt).strip()}'
            else:
                print(f'  sheet New Team not matched: {tab} {r[j]!r} -> {nt!r}')

mt = pd.read_csv(os.path.expanduser('~/Downloads/milb_transactions_master.csv'))
mt['nn'] = mt.Player.map(norm_name)
mt['t'] = mt['Transaction Type'].str.lower()

rows = []
for mid, l in last.iterrows():
    mid = int(mid)
    why = []
    a = api.loc[mid] if mid in api.index else None
    if a is not None and a.signedAfter:
        why.append(f'API: {a.signedMove} ({a.signedDate})')
    if a is not None and a.retired:
        why.append(f'API: retired ({a.lastMove})')
    if mid in newteam:
        why.append(f'sheet New Team: {newteam[mid]}')
    for d, lab in ((SIGNED, 'SIGNED'), (RETIRED, 'RETIRED'), (REMOVED, 'REMOVED')):
        if mid in d:
            why.append(f'{lab}: {d[mid]}')
    later = mt[(mt.nn == norm_name(l.Player)) & (mt.Date > l.Date)].sort_values('Date')
    b, f = later[later.t.isin(BIND)], later[later.t.isin(FREE)]
    csv_bound = (not b.empty) and (f.empty or b.Date.iloc[-1] >= f.Date.iloc[-1])
    rows.append({'mlbId': mid, 'Player': l.Player, 'lastListMove': f'{l.Date} {l.source} ({l.Team})',
                 'notFree': bool(why), 'why': '; '.join(why),
                 'csvSaysBound': csv_bound,
                 'csvMove': f'{b.Date.iloc[-1]} {b.t.iloc[-1]} ({b.Team.iloc[-1]})' if csv_bound else ''})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(D, 'not_free.csv'), index=False)
print(f'{out.notFree.sum()} of {len(out)} players are not free agents')
dis = out[out.csvSaysBound & ~out.notFree]
print(f'\nmaster CSV says bound, nothing else does ({len(dis)}):')
print(dis[['mlbId', 'Player', 'lastListMove', 'csvMove']].to_string())
dis2 = out[~out.csvSaysBound & out.why.str.startswith('API')]
print(f'\nAPI says bound, master CSV does not ({len(dis2)}):')
print(dis2[['mlbId', 'Player', 'why']].to_string(max_colwidth=90))

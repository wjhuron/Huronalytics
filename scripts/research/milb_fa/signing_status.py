"""For each FA-list player: did an affiliated club sign him after his last list move?

A signing, selected contract, waiver claim, trade or purchase by an affiliated
club puts him under contract unless a later release / free-agency move frees
him again. A later retirement is flagged too. Reads every
MLB transaction from the first list date to today, keeps the moves after each
player's last list move, and writes data/_milb_fa/signing_status.csv with his
last such move. Winter-league and foreign clubs do not count as a signing.

    python3 scripts/research/milb_fa/signing_status.py
"""
import json
import os
import urllib.request
from datetime import date, timedelta

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', '_milb_fa')


def get(u):
    with urllib.request.urlopen(u, timeout=120) as r:
        return json.load(r)


parent = {}
for s in (1, 11, 12, 13, 14, 16):
    for t in get(f'https://statsapi.mlb.com/api/v1/teams?sportId={s}&season=2026')['teams']:
        parent[t['id']] = t.get('parentOrgName') or t['name']
r = pd.read_csv(os.path.join(D, 'resolved.csv'), dtype={'mlbId': 'Int64'})
last = r.sort_values('Date').groupby('mlbId').tail(1).set_index('mlbId')
ids = set(int(i) for i in last.index)
moves = []
start = date.fromisoformat(r.Date.min())
while start <= date.today():
    end = min(start + timedelta(days=30), date.today())
    for t in get(f'https://statsapi.mlb.com/api/v1/transactions?startDate={start}&endDate={end}')['transactions']:
        pid = (t.get('person') or {}).get('id')
        if pid in ids:
            moves.append({'mlbId': pid, 'date': t.get('date'), 'type': t.get('typeDesc', ''),
                          'toTeam': (t.get('toTeam') or {}).get('id'),
                          'desc': t.get('description', '')})
    start = end + timedelta(days=1)
mv = pd.DataFrame(moves).drop_duplicates()
mv = mv[mv.apply(lambda m: m.date > last.loc[m.mlbId, 'Date'], axis=1)].sort_values('date')
BIND = ('Signed', 'Selected', 'Claimed', 'Trade', 'Purchase', 'Acquired')   # puts him under contract (Acquired: bought from an independent club)
FREE = ('Release', 'Free Agen', 'Declared')                      # frees him again
rows = []
for mid in ids:
    m = mv[mv.mlbId == mid]
    bind = m[m.type.str.contains('|'.join(BIND)) & m.toTeam.map(lambda t: t in parent)]
    free = m[m.type.str.contains('|'.join(FREE)) & ~m.type.str.contains('Signed')]
    retired = m[m.type.str.contains('Retired')]
    signed = (not bind.empty) and (free.empty or bind.date.iloc[-1] >= free.date.iloc[-1])
    rows.append({'mlbId': mid, 'signedAfter': signed,
                 'signedWith': parent.get(bind.toTeam.iloc[-1]) if signed else '',
                 'signedDate': bind.date.iloc[-1] if signed else '',
                 'signedMove': bind.desc.iloc[-1] if signed else '',
                 'retired': (not retired.empty) and (free.empty or retired.date.iloc[-1] >= free.date.iloc[-1]),
                 'lastMove': m.desc.iloc[-1] if len(m) else ''})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(D, 'signing_status.csv'), index=False)
print(len(out), 'players;', int(out.signedAfter.sum()), 'signed, selected, claimed or traded by an affiliated club after their last list move;',
      int(out.retired.sum()), 'retired')
print(out[out.signedAfter].signedWith.value_counts().head(10).to_dict())

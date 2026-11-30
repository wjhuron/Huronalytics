"""Cache MLB Stats API fielding splits (games and innings by position, DH included)
for 2021-2026 at MLB, AAA, AA, A+ and A, for the positional test. One request per
(season, level): /api/v1/stats?stats=season&group=fielding&playerPool=ALL.
Writes data/_milb_fa/backtest/fld_{season}_{sportId}.json; a cached file is reused.

    python3 scripts/research/milb_fa/bt_fielding_pull.py
"""
import json
import os
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', '_milb_fa', 'backtest')
for yr in range(2021, 2027):
    for sport in (1, 11, 12, 13, 14):
        path = os.path.join(D, f'fld_{yr}_{sport}.json')
        if os.path.exists(path):
            continue
        url = (f'https://statsapi.mlb.com/api/v1/stats?stats=season&group=fielding&season={yr}'
               f'&sportId={sport}&playerPool=ALL&limit=20000')
        with urllib.request.urlopen(url, timeout=180) as r:
            st = json.load(r)['stats'][0]
        rows = [{'mlbId': sp['player']['id'], 'pos': sp['position']['abbreviation'],
                 'g': sp['stat'].get('gamesPlayed', 0), 'inn': float(sp['stat'].get('innings') or 0)}
                for sp in st['splits'] if sp.get('player') and sp.get('position')]
        if len(rows) < 1000 or len(rows) < st.get('totalSplits', 0):
            raise SystemExit(f'{yr} {sport}: {len(rows)} of {st.get("totalSplits")} splits; stopping.')
        with open(path + '.tmp', 'w') as f:
            json.dump(rows, f)
        os.replace(path + '.tmp', path)
        print(yr, sport, len(rows), 'splits')
        time.sleep(1)

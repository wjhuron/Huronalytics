"""Cache FanGraphs season lines for the MiLB FA backtest: 2021-2026, AAA/AA/A+/A
(levels 1-4) and MLB, batting and pitching, one JSON per (season, level, side)
under data/_milb_fa/backtest/. A cached file is reused.

    python3 scripts/research/milb_fa/bt_pull.py
"""
import json
import os
import sys
import time
import urllib.error



def get(url, tries=5):
    """FanGraphs answers 429 to a fast loop; back off and retry, then stop."""
    for i in range(tries):
        try:
            out = F._http_get_json(url, timeout=120)
            time.sleep(4)
            return out
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            print(f'  429, waiting {60 * (i + 1)}s')
            time.sleep(60 * (i + 1))


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline import fg_overrides as F  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa', 'backtest')
for yr in range(2021, 2027):
    for side in ('bat', 'pit'):
        for lvl in (0, 1, 2, 3, 4):
            path = os.path.join(D, f'{yr}_{side}_L{lvl}.json')
            if os.path.exists(path):
                continue
            if lvl == 0:   # MLB
                url = (f'{F.FG_API}?pos=all&stats={side}&lg=all&qual=0&type=0&season={yr}&seasonEnd={yr}'
                       f'&ind=0&pageitems=5000&pagenum=1&month=0')
                rows = get(url)['data']
            else:
                url = (f'{F.FG_MILB_API}?pos=all&level={lvl}&lg=&stats={side}&qual=0&type=0'
                       f'&season={yr}&seasonEnd={yr}&org=&ind=0&splitTeam=false&pageitems=10000&pagenum=1')
                rows = get(url)
            if not isinstance(rows, list) or len(rows) < 300:
                sys.exit(f'{yr} {side} L{lvl}: bad response; stopping.')
            with open(path + '.tmp', 'w') as f:
                json.dump(rows, f)
            os.replace(path + '.tmp', path)
            ids = [r.get('xMLBAMID') for r in rows if r.get('xMLBAMID') is not None]
            print(yr, side, lvl, len(rows), 'rows', len(ids) - len(set(ids)), 'duplicate ids')

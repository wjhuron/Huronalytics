#!/usr/bin/env python3
"""aaa_loc_value_build.py: Triple-A Loc+ for 2023-2025 on TODAY'S Loc+ design (2026-11-30, per Wally).

data/_aaa_battery.json (2026-11-11) holds each Triple-A pitcher's mean `score_pitch`: the expected value of the pitch,
which carries the count and the hand level. Since 2026-11-18 Loc+ grades `location_value` (the expected value minus the
league mean for the situation). Pitcher+ on the Triple-A weights puts .33 on Loc+, so a next-season test of it on
2023-2025 needs the same quantity the 2026 pool has. This reruns scripts/research/era/aaa_battery_build.season_pass
with one change, the per-pitch score, and keeps every other step (MLB surfaces of the same season, the Triple-A run
currency, the 300-pitch floor). The battery rates and xRV come back unchanged and are checked against the stored file.

One known gap: the adapter carries no pitch movement, so `location_value` uses the group surface for every pitch; the
2026 pool also blends a shape-class surface for FF, CH, SI and FC (SHAPE_W .5 / .5 / .25 / .25). The class level is
removed from Loc+ by design, so the gap is in the within-class location read only.

  PYTHONHASHSEED=0 .venv/bin/python scripts/research/milb_fa/aaa_loc_value_build.py [2023 2024 2025]
Output: data/_milb_fa/_aaa_loc_value.json  {season: {pid: {'v': mean location value, 'n': pitches, 'old': the stored score_pitch mean}}}
(about 10 to 15 minutes a season, alone on this machine)
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'research', 'era'))

import aaa_battery_build as AB  # noqa: E402

OUT = os.path.join(ROOT, 'data', '_milb_fa', '_aaa_loc_value.json')
STORED = os.path.join(ROOT, 'data', '_aaa_battery.json')


def loc_value_scores(pitches, S):
    """pid -> (mean location_value, n): the Loc+ grade input of today's design."""
    byp = defaultdict(list)
    for p in pitches:
        byp[p['Pitcher']].append(p)
    out = {}
    for pid, ps in byp.items():
        v = [s for s in (AB.lp.location_value(p, S) for p in ps) if s is not None]
        if len(v) >= AB.MIN_N:
            out[pid] = (sum(v) / len(v), len(v))
    return out


def main():
    seasons = [int(a) for a in sys.argv[1:]] or [2023, 2024, 2025]
    stored = json.load(open(STORED))
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    AB.loc_scores = loc_value_scores
    for y in seasons:
        res = AB.season_pass(y)
        if not res:
            sys.exit(f'{y}: no result; nothing written for it')
        old = stored[str(y)]
        # the unchanged parts must reproduce the stored battery, or the two files describe different pitch sets
        diff = [pid for pid, e in res.items() if pid in old and abs((e['battery'].get('k_pct') or 0) - (old[pid]['battery'].get('k_pct') or 0)) > 1e-9]
        xd = [pid for pid, e in res.items() if pid in old and 'xrv' in e and 'xrv' in old[pid] and abs(e['xrv']['v'] - old[pid]['xrv']['v']) > 1e-6]
        print(f'{y}: {len(res)} pitchers; K% differs from the stored battery for {len(diff)}; xRV differs for {len(xd)}', flush=True)
        out[str(y)] = {pid: {'v': e['loc']['v'], 'n': e['loc']['n'], 'old': (old.get(pid, {}).get('loc') or {}).get('v')}
                       for pid, e in res.items() if 'loc' in e}
        with open(OUT + '.tmp', 'w') as f:
            json.dump(out, f)
        os.replace(OUT + '.tmp', OUT)
        print(f'{y}: wrote {len(out[str(y)])} Loc+ values -> {os.path.relpath(OUT, ROOT)}', flush=True)


if __name__ == '__main__':
    main()

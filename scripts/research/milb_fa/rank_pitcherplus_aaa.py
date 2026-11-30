#!/usr/bin/env python3
"""rank_pitcherplus_aaa.py: does Pitcher+ on the TRIPLE-A weights forecast the next season? (2026-11-30, per Wally)

The Triple-A weights (pipeline/pitcherplus.py COMPONENTS_AAA, Loc+ .33) were fit inside one season, on split halves of
2026. The "AAA 2027" column on the tabs claims a next-season read. This puts that claim on the next-season harness that
exists: rank_backtest.py, three Hawk-Eye pairs (2023, 2024, 2025 bases -> the next season's RA9 at every level on the
Triple-A scale, weighted by batters faced, within role, pool = Triple-A primary and age 25+). On it the shipped
free-agent projection reads .293 and Pitcher+ on the MLB weights read .171 (2026-11-11).

Arms (each fills the harness's extra-grade slot, so its "Stuff+ alone" row is the arm alone and "SHIPPED + Stuff+" is
the projection with the arm as a seventh input):
  stored      the 2026-11-11 file as it is: MLB weights, score_pitch Loc+, and Loc+ entered with the WRONG SIGN (the raw
              location value is hitter-perspective, lower is better; pplus_aaa_build.py passed it as higher = better).
              Must reproduce .171 before any other arm is read.
  mlb_old     MLB weights, score_pitch Loc+, sign fixed
  mlb_new     MLB weights, location_value Loc+ (today's design; aaa_loc_value_build.py)
  aaa_new     Triple-A weights, location_value Loc+      <- the number on the tabs
  aaa_old     Triple-A weights, score_pitch Loc+
The Triple-A weights were fit on 2026, which is in none of the three base seasons, so all three pairs are unseen by
them. Stuff+ is the target-clean grade of rank_stuff_clean.py ('s_r'), as in the 2026-11-11 test.

  PYTHONHASHSEED=0 .venv/bin/python scripts/research/milb_fa/rank_pitcherplus_aaa.py
Output: console + data/_milb_fa/_pplus/rank_pitcherplus_aaa.json
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import rank_backtest as RB  # noqa: E402
from pipeline.pitcherplus import COMPONENTS, COMPONENTS_AAA, QUAL_N, SCALE_K  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
OUT = os.path.join(D, '_pplus', 'rank_pitcherplus_aaa.json')
SEASONS = ('2023', '2024', '2025')
ARMS = {'mlb_old': (COMPONENTS, 'old', -1), 'mlb_new': (COMPONENTS, 'new', -1), 'aaa_new': (COMPONENTS_AAA, 'new', -1),
        'aaa_old': (COMPONENTS_AAA, 'old', -1), 'stored_rebuilt': (COMPONENTS, 'old', +1)}


def build(comps, loc_src, loc_sign):
    bat = json.load(open(os.path.join(ROOT, 'data', '_aaa_battery.json')))
    stuff = json.load(open(os.path.join(D, '_rank_stuff_clean.json')))
    locv = json.load(open(os.path.join(D, '_aaa_loc_value.json')))
    out = {'AAA': {}}
    for y in SEASONS:
        rows = []
        for pid, e in bat[y].items():
            b = e['battery']
            zc = b.get('zcon_pct')
            xr = (e.get('xrv') or {}).get('v')
            lv = (locv[y].get(pid) or {}).get('v') if loc_src == 'new' else (e.get('loc') or {}).get('v')
            rows.append({'pid': pid, 'n': b.get('pitches') or 0, 'stuffScore': (stuff.get(y, {}).get(pid) or {}).get('s_r'),
                         'locPlus': None if lv is None else loc_sign * lv, 'kPct': b.get('k_pct'),
                         'izWhiffPct': None if zc is None else 1 - zc, 'xRv100': None if xr is None else -xr, 'gbPct': b.get('gb_pct')})
        f = pd.DataFrame(rows)
        q = f[f.n >= QUAL_N]
        comp = pd.Series(0.0, index=f.index)
        ok = pd.Series(True, index=f.index)
        for key, w, k in comps:
            mu, sd = q[key].astype(float).mean(), q[key].astype(float).std()
            ok &= f[key].notna()
            comp += w * (f[key].astype(float) - mu) / sd * f.n / (f.n + k)
        comp[~ok] = np.nan
        cq = comp[f.n >= QUAL_N]
        pp = 100 + SCALE_K * (comp - cq.mean()) / cq.std()
        out['AAA'][y] = {r.pid: {'v': float(v), 'n': int(r.n)} for r, v in zip(f.itertuples(), pp) if v == v}
    return out


def run(src_rel):
    RB.STUFF_SRC = src_rel
    RB.OUT = os.path.join(D, '_pplus', '_tmp_rank_arm.json')
    with contextlib.redirect_stdout(io.StringIO()):
        RB.main()
    res = json.load(open(RB.OUT))
    os.remove(RB.OUT)
    return res


def main():
    out = {}
    arms = [('stored', os.path.join('_pplus', 'aaa_pitcherplus.json'))]
    for name, (comps, loc_src, sign) in ARMS.items():
        rel = os.path.join('_pplus', f'_arm_{name}.json')
        with open(os.path.join(D, rel), 'w') as f:
            json.dump(build(comps, loc_src, sign), f)
        arms.append((name, rel))
    print(f'{"arm":16s} {"target":8s} | alone: within r (d vs shipped, SE, wins)   SP r    RP r   | shipped + arm: d (SE, wins)   | shipped')
    for name, rel in arms:
        res = run(rel)
        out[name] = {}
        for tgt in ('nRA9', 'K-BB%', 'mlbRA9'):
            t = res.get(f'{tgt}|stuff')
            if not t:
                continue
            a, s, sh = t['Stuff+ alone'], t['SHIPPED + Stuff+'], t['SHIPPED projection']
            out[name][tgt] = {'alone': a, 'added': s, 'shipped': sh}
            print(f'{name:16s} {tgt:8s} | {a["within"]["mean"]:.3f} ({a["within"]["d"]:+.3f}, {a["within"]["se"]:.3f}, {a["within"]["wins"]}/3)   '
                  f'{a["SP"]["mean"]:.3f}  {a["RP"]["mean"]:.3f}   | {s["within"]["d"]:+.4f} ({s["within"]["se"]:.4f}, {s["within"]["wins"]}/3)   | {sh["within"]["mean"]:.3f}'
                  f'   by pair alone {" ".join(f"{x:.2f}" for x in a["within"]["r"])}')
    for name, _rel in arms[1:]:
        os.remove(os.path.join(D, '_pplus', f'_arm_{name}.json'))
    with open(OUT + '.tmp', 'w') as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + '.tmp', OUT)
    print(f'wrote {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()

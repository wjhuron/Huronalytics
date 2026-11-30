#!/usr/bin/env python3
"""hpwar_ranges.py: how wide is the outcome around an hpWAR projection? (2026-11-30, per Wally; research only)

hpWAR is one number. This reads the held-out projections of hpwar_total_backtest.py (the assembled hpWAR of
2026-11-04, each target season projected by fits that left it out) against the WAR that followed, and reports the spread
of outcomes by projected level: the 10th, 25th, 50th, 75th and 90th percentile of actual total WAR. A player who did
not play in the target season counts with 0, as in the backtest.

Limits. The held-out model is the 2026-11-04 assembly: it has no catcher x age term, no under-24 term, the one-part
playing-time model and no free-agent correction, all shipped later. Those moved the centre of some projections; the
WIDTH of the outcomes is mostly what no model sees (health, role), so the widths here are a fair first read and the
centres are not a calibration of the shipped model. Hitters: T 2018, 2019, 2021-2026. Pitchers: T 2022-2026, target
fWAR (FIP-based), where hpWAR projects runs allowed.

  PYTHONHASHSEED=0 .venv/bin/python scripts/research/projection/hpwar_ranges.py
Output: console + data/_proj/_hpwar_ranges.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hpwar_total_backtest as HB

HB.NB = 5                       # the backtest's own bootstrap is not read here
CAPT = {}
_paired = HB.paired


def _cap(rows, *a, **k):
    CAPT.setdefault(CAPT['_side'], rows)
    return _paired(rows, *a, **k)


HB.paired = _cap
Q = (10, 25, 50, 75, 90)


def table(name, R, key, tgt, edges, unit):
    x = np.array([r[key] for r in R], float)
    y = np.array([r[tgt] for r in R], float)
    print(f'\n{name}: {len(R)} held-out player-seasons; actual {unit} by projected {unit}')
    print(f'   {"projected":>14s} {"n":>5s} {"mean proj":>10s} {"mean act":>9s} ' + ' '.join(f'p{q:<4d}' for q in Q) + '  middle-50% width   SD of error')
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() < 40:
            continue
        qs = np.percentile(y[m], Q)
        out.append({'lo': lo, 'hi': hi, 'n': int(m.sum()), 'proj': float(x[m].mean()), 'act': float(y[m].mean()), 'q': qs.tolist(),
                    'sd_err': float((y[m] - x[m]).std())})
        print(f'   {lo:>6.1f} to {hi:<5.1f} {int(m.sum()):>5d} {x[m].mean():>10.2f} {y[m].mean():>9.2f} ' + ' '.join(f'{v:5.1f}' for v in qs)
              + f'  {qs[3] - qs[1]:>10.1f} {(y[m] - x[m]).std():>16.2f}')
    return out


def main():
    res = {}
    CAPT['_side'] = 'hit'
    HB.hitters()
    CAPT['_side'] = 'pit'
    HB.pitchers()
    H = [r for T in CAPT['hit'] for r in CAPT['hit'][T] if r.get('hp') is not None]
    Pp = [r for T in CAPT['pit'] for r in CAPT['pit'][T] if r.get('hp') is not None]
    print('\n' + '=' * 100)
    res['hitters_total'] = table('HITTERS, total WAR', H, 'hp', 'wT', [-1, 0, 0.5, 1, 1.5, 2, 3, 4, 9], 'WAR')
    tk = 'wT' if 'wT' in Pp[0] else next(k for k in Pp[0] if k.lower().startswith('wt'))
    res['pitchers_total'] = table(f'PITCHERS, total WAR (target key {tk})', Pp, 'hp', tk, [-1, 0, 0.25, 0.5, 1, 1.5, 2.5, 9], 'WAR')
    # the rate, for players who played: per 600 PA, PA-weighted quantiles are not used; rows with 200+ PA in T are shown
    # as a description only (a gate on the target; it is not a forecast test)
    Hr = [r for r in H if r.get('wT600') is not None and r['paT'] >= 200]
    res['hitters_rate_200pa'] = table('HITTERS who reached 200 PA in T (description only): WAR per 600', Hr, 'hp600', 'wT600', [-2, 0, 1, 2, 3, 4, 9], 'WAR/600')
    fn = os.path.join(HB.P, '_hpwar_ranges.json')
    with open(fn + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(fn + '.tmp', fn)
    print('\nwrote data/_proj/_hpwar_ranges.json')


if __name__ == '__main__':
    main()

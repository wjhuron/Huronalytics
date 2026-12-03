"""stuff_nvaa_refit_midpoint.py: NVAA_SLOPES for v21, every season on the midpoint plane (2026-12-02).

Per-type least-squares slope of VAA on PlateZ and the mean PlateZ, pooled over 2021-2026, on the
values train_stuff reads: the NEUTRAL VAA, and PlateZ after train_stuff.prior_to_midpoint. Prints
the new constants beside the shipped ones, the shift they give an nVAA, and each single season's
slope. Types under SLOPE_MIN pitches get no constant, as before.

    .venv/bin/python scripts/research/stuff/stuff_nvaa_refit_midpoint.py
"""
import gc, os, pickle, sys
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0, ROOT)
import stuff_plus.train_stuff as T
SLOPE_MIN = 2000


def season(y):
    if y == 2026:
        D = [p for p in pickle.load(open(T.PKL, 'rb')) if p.get('_source') == 'MLB']
    else:
        D = T.prior_to_midpoint(pickle.load(open(os.path.join(ROOT, 'data', f'_pitches{y}_training.pkl'), 'rb')))
    d = pd.DataFrame({'pt': [p.get('Pitch Type') for p in D], 'v': [T.sf(p.get('VAA')) for p in D], 'z': [T.sf(p.get('PlateZ')) for p in D]})
    del D; gc.collect()
    d = d.astype({'v': 'float64', 'z': 'float64'}).dropna()
    return d[d.pt.isin(T.SUPPORTED)].assign(y=y)


d = pd.concat([season(y) for y in range(2021, 2027)], ignore_index=True)
print(len(d), 'pitches')
for pt, g in sorted(d.groupby('pt')):
    if len(g) < SLOPE_MIN:
        print(f'{pt}: {len(g)} pitches, no constant'); continue
    f = lambda q: np.polyfit(q.z - q.z.mean(), q.v, 1)[0]
    sl, zb = f(g), g.z.mean(); o = T.NVAA_SLOPES.get(pt)
    sh = '' if o is None else f'nVAA shift mean {np.mean((o[0] * (g.z - o[1])) - (sl * (g.z - zb))):+.3f} sd {np.std((o[0] - sl) * g.z):.4f}'
    print(f"    '{pt}': ({sl:.4f}, {zb:.4f}),   was {o}  {sh}  n {len(g)}  by season " + ' '.join(f'{y % 100}:{f(q):.3f}' for y, q in g.groupby('y') if len(q) >= SLOPE_MIN))

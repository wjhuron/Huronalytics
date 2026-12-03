"""stuff_new_pitcher_rule.py: which bundle model grades a pitcher the bundle never saw in 2026?

Pitchers in no training fold are the only honest case: ROC and AAA-tab rows of pitchers with no
2026 MLB row. Compare fold 0 (the old MLB rule), the full model (cards, ROC / AAA / NEW rows) and
the mean of the 8 folds, all on the live MLB anchors. Reported: the pitcher-level gap, and r with the
other half of his own 2026 xRV (descriptive; n is small).

    PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/stuff_new_pitcher_rule.py
"""
import os, pickle, sys, gc
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path[:0] = [R, os.path.join(R, 'stuff_plus')]
import train_stuff as T
B = pickle.load(open(os.path.join(R, 'stuff_plus', 'stuff_models.pkl'), 'rb')); lg, _ = T.live_scales(B)
fold = {p for f in B['fold_pitchers'] for p in f}
P = pickle.load(open(os.path.join(R, 'data', 'all_pitches_rs_cache.pkl'), 'rb'))
P = [p for p in P if p.get('_source') != 'MLB' and p.get('Pitcher') not in fold]; gc.collect()
d = T.build_df(P); d = d[d.arm_angle.notna()].reset_index(drop=True); print(len(d), 'pitches', d.pitcher.nunique(), 'pitchers in no fold; sources', pd.Series([p.get('_source') for p in P]).value_counts().to_dict())
X = T.design(d).reindex(columns=B['features'], fill_value=0); F = np.array([-m.predict(X) for m in B['fold_models']])
raw = {'fold0': F[0], 'full': -B['model'].predict(X), 'meanfold': F.mean(0), **{f'fold{k}': F[k] for k in range(1, 8)}}
mu = d.pitch_type.map(lambda t: lg.get(t, {}).get('mu', np.nan)).values; sd = d.pitch_type.map(lambda t: lg.get(t, {}).get('sd', np.nan)).values
for k, v in raw.items(): d['g_' + k] = np.round(100 + T.K_SCALE * (v - mu) / sd)
c = [k for k in d if k.startswith('g_')]; g = d.groupby('pitcher'); m = g[c].mean()[g.size() >= 100]; print(len(m), 'pitchers with 100+ pitches')
for a, b in (('fold0', 'full'), ('fold0', 'meanfold'), ('full', 'meanfold'), ('fold0', 'fold1')):
    e = m['g_' + a] - m['g_' + b]; print(f'{a} - {b}: mean {e.mean():+.2f} sd {e.std():.2f} mean abs {e.abs().mean():.2f} max {e.abs().max():.1f} 1+ pt {100*(e.abs()>=1).mean():.0f}%')
if d.target_xrv.notna().any():
    q = g.size() >= 100; t = -g.target_xrv.mean()[q]; print('same-season r with -xRV (target):', {k[2:]: round(m[k].corr(t), 4) for k in ('g_fold0', 'g_full', 'g_meanfold')}, 'n', len(t))

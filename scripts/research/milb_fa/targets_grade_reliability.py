"""Split-half reliability of Stuff+, Loc+ and Command+ by tracked-pitch count, to set the
small-sample flag for the PitcherTargets sort (the pitch-count twin of card_min_breakeven).

For each N and each 2026 MLB pitcher with >= N pitches: draw N of his pitches at random, split
odd/even, grade each half (Stuff+ and Loc+ = mean of the per-pitch atoms, the coherent canon;
Command+ = pipeline/commandplus.score_misses refit on the half, production cells), correlate the
halves across pitchers, step up to N with Spearman-Brown. Five seeds. The break-even N is where
the stepped-up r crosses .5 (half signal, half noise).

    python3 scripts/research/milb_fa/targets_grade_reliability.py
"""
import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline.commandplus import score_misses, is_eligible  # noqa: E402

rows = pd.read_pickle(os.path.join(ROOT, 'data', 'all_pitches_rs_cache.pkl'))
keep = ['Pitcher', 'PTeam', 'Throws', 'Pitch Type', 'PlateX', 'PlateZ', 'Bats', 'Count', 'Description',
        'Event', 'Stuff+', 'Loc+']
recs = [{k: r.get(k) for k in keep} for r in rows if r.get('_source') == 'MLB']
del rows
by = {}
for r in recs:
    by.setdefault((r['Pitcher'], r['Throws']), []).append(r)
NS = [100, 150, 200, 300, 400, 600, 800, 1000]
out = {}
for N in NS:
    res = {'stuff': [], 'loc': [], 'cmd': []}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        A, B = {}, {}
        for k, v in by.items():
            if len(v) < N:
                continue
            idx = rng.choice(len(v), N, replace=False)
            A[k] = [v[i] for i in idx[0::2]]
            B[k] = [v[i] for i in idx[1::2]]
        if len(A) < 30:
            break
        for g, col in (('stuff', 'Stuff+'), ('loc', 'Loc+')):
            a = [np.nanmean(pd.to_numeric(pd.Series([p[col] for p in A[k]]), errors='coerce')) for k in A]
            b = [np.nanmean(pd.to_numeric(pd.Series([p[col] for p in B[k]]), errors='coerce')) for k in A]
            r = pd.Series(a).corr(pd.Series(b))
            res[g].append(2 * r / (1 + r))
        sa = score_misses({k: [p for p in v if is_eligible(p)] for k, v in A.items()})
        sb = score_misses({k: [p for p in v if is_eligible(p)] for k, v in B.items()})
        ks = [k for k in A if k in sa and k in sb]
        r = pd.Series([-sa[k]['raw_miss'] for k in ks]).corr(pd.Series([-sb[k]['raw_miss'] for k in ks]))
        res['cmd'].append(2 * r / (1 + r))
    if res['stuff']:
        out[N] = {g: (float(np.mean(v)), float(np.std(v))) for g, v in res.items()} | {'pitchers': len(A)}
        print(N, len(A), {g: f'{v[0]:.3f}±{v[1]:.3f}' for g, v in out[N].items() if g != 'pitchers'}, flush=True)
json.dump(out, open(os.path.join(ROOT, 'data', '_milb_fa', '_targets_grade_reliability.json'), 'w'), indent=1)

"""stuff_fit_count_prod.py: how much a 2026 grade moves between two retrains, by number of averaged fits.

Production form (8 pitcher folds, all priors, every season on the plate midpoint). Seeds 0 and 1 come
from prod_2026.pkl; this adds seeds 2-5. read compares the means of disjoint sets of N seeds (N = 1-3)
and fits the 1/sqrt(N) law for larger N. Anchors are each set's own.

    PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/stuff_fit_count_prod.py run|read
"""
import gc, os, sys, time
from itertools import combinations
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stuff_gate_v2 as G
import stuff_platez_plane_gate as Z
import stuff_platez_plane_prod as PR
OUT = os.path.join(Z.NEW, 'prod_2026_seeds.pkl')


def run():
    F = {y: Z.mid(Z.frame(y), y) for y in G.SEASONS}; G.set_arm_side_sign(list(F.values())); feats = G.variant_feats({}); sl = G.fit_vaa_slopes(list(F.values()))
    res = pd.read_pickle(PR.OUT)[['pitcher', 'pitch_type', 'date', 'target_xrv', 'rv_raw', 'MATCH0', 'MATCH1']].rename(columns={'MATCH0': 'S0', 'MATCH1': 'S1'})
    if os.path.exists(OUT): res = pd.read_pickle(OUT)
    assert len(res) == len(F[2026]) and (res.pitcher.values == F[2026].pitcher.values).all()
    pits = np.array(sorted(res.pitcher.unique())); fy = res.pitcher.map(dict(zip(pits, np.random.default_rng(7).permutation(len(pits)) % PR.K))).values
    Xs, ys = [], []
    for y in range(2021, 2026):
        p = G.prepare(F.pop(y), sl); Xs.append(G.design(p, {}, feats)); ys.append(p.target_xrv.values); del p
    p = G.prepare(F.pop(2026), sl); X6 = G.design(p, {}, feats).reset_index(drop=True); y6 = p.target_xrv.values; del p
    Xp = pd.concat(Xs, ignore_index=True); yp = np.concatenate(ys); del Xs, ys; gc.collect()
    for s in range(2, 6):
        if f'S{s}' in res: continue
        pred = np.full(len(X6), np.nan, 'float32'); t0 = time.time()
        for k in range(PR.K):
            tr = fy != k; pred[~tr] = G.fit_predict(pd.concat([Xp, X6[tr]], ignore_index=True), np.concatenate([yp, y6[tr]]), X6[~tr], {}, s); gc.collect()
        res[f'S{s}'] = -pred; res.to_pickle(OUT + '.tmp'); os.replace(OUT + '.tmp', OUT); print('seed', s, f'{time.time()-t0:.0f}s', flush=True)


def read():
    r = pd.read_pickle(OUT); cache = {}
    def grade(c):
        if c not in cache:
            d = r.assign(stuff=r[[f'S{i}' for i in c]].mean(axis=1)); d['g'] = G.atoms(d, G.anchors_for(d))
            cache[c] = {k: d.groupby(k).g.mean() for k in ('pitcher',)} | {'pt': d.groupby(['pitcher', 'pitch_type']).g.mean()}
        return cache[c]
    n = {'pitcher': r.groupby('pitcher').size(), 'pt': r.groupby(['pitcher', 'pitch_type']).size()}; sd1 = {}
    for u, mn in (('pitcher', 300), ('pt', 100)):
        ix = n[u][n[u] >= mn].index
        for N in (1, 2, 3):
            D = [(grade(a)[u] - grade(b)[u])[ix] for a in combinations(range(6), N) for b in combinations(range(6), N) if a < b and not set(a) & set(b)]
            sd = np.sqrt(np.mean([d.var() for d in D])); sd1.setdefault(u, sd)
            print(f'{u} n={len(ix)} N={N}: retrain-to-retrain sd {sd:.3f} (1/sqrt(N) law {sd1[u]/np.sqrt(N):.3f}) 1+ pt {100*np.mean([(d.abs()>=1).mean() for d in D]):.1f}% 2+ pt {100*np.mean([(d.abs()>=2).mean() for d in D]):.1f}% max (mean over pairs) {np.mean([d.abs().max() for d in D]):.1f}  [{len(D)} set pairs]')
        print('   law for larger N:', ' '.join(f'N{N} {sd1[u]/np.sqrt(N):.3f}' for N in (4, 5, 6, 8, 10)))


if __name__ == '__main__':
    {'run': run, 'read': read}[sys.argv[1]]()

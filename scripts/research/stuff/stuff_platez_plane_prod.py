"""stuff_platez_plane_prod.py: 2026 Stuff+ under the production fit, mixed
planes against every season on the midpoint (2026-12-02).

Production form: pitcher-grouped folds over 2026, every fold trains on all of
2021-2025 plus the other 2026 pitchers. MIXED = today's data with the frozen
NVAA_SLOPES. MATCH = 2021-2025 converted to the midpoint, slopes refit. Two
seeds an arm: the seed gap is the noise floor. Grades are rendered atoms on
each arm's own 2026 anchors. Arms run on the same folds.

    PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/stuff_platez_plane_prod.py run|read
"""
import gc, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stuff_gate_v2 as G
import stuff_platez_plane_gate as Z
OUT = os.path.join(Z.NEW, 'prod_2026.pkl')
K = 8


def run():
    F = {y: Z.frame(y) for y in G.SEASONS}; G.set_arm_side_sign(list(F.values())); feats = G.variant_feats({})
    res = F[2026][['pitcher', 'pitch_type', 'date', 'target_xrv', 'rv_raw']].reset_index(drop=True)
    pits = np.array(sorted(res.pitcher.unique())); fo = dict(zip(pits, np.random.default_rng(7).permutation(len(pits)) % K)); fy = res.pitcher.map(fo).values
    for arm in ('MIXED', 'MATCH'):
        ft = {y: (Z.mid(F[y], y) if arm == 'MATCH' else F[y]) for y in G.SEASONS}
        sl = G.fit_vaa_slopes(list(ft.values())) if arm == 'MATCH' else dict(G.T.NVAA_SLOPES)
        Xs, ys = [], []
        for y in range(2021, 2026):
            p = G.prepare(ft[y], sl); Xs.append(G.design(p, {}, feats)); ys.append(p.target_xrv.values); del p; ft[y] = None
        p = G.prepare(ft[2026], sl); X6 = G.design(p, {}, feats).reset_index(drop=True); y6 = p.target_xrv.values; del p, ft
        Xp = pd.concat(Xs, ignore_index=True); yp = np.concatenate(ys); del Xs, ys; gc.collect()
        for s in (0, 1):
            pred = np.full(len(X6), np.nan, 'float32')
            for k in range(K):
                t0 = time.time(); tr = fy != k
                pred[~tr] = G.fit_predict(pd.concat([Xp, X6[tr]], ignore_index=True), np.concatenate([yp, y6[tr]]), X6[~tr], {}, s)
                gc.collect(); print(arm, s, k, f'{time.time()-t0:.0f}s', flush=True)
            res[f'{arm}{s}'] = -pred; res.to_pickle(OUT + '.tmp'); os.replace(OUT + '.tmp', OUT)
        del Xp, X6; gc.collect()


def read():
    r = pd.read_pickle(OUT); C = ['MIXED0', 'MIXED1', 'MATCH0', 'MATCH1']
    r['MIXED'], r['MATCH'] = (r.MIXED0 + r.MIXED1) / 2, (r.MATCH0 + r.MATCH1) / 2
    for c in C + ['MIXED', 'MATCH']:
        d = r.assign(stuff=r[c]); r['g' + c] = G.atoms(d, G.anchors_for(d))
    print('pitch-level r with -target:', {c: round(np.corrcoef(r[c], -r.target_xrv)[0, 1], 5) for c in C + ['MIXED', 'MATCH']})
    for key, mn, nm in ((['pitcher'], 300, 'pitcher'), (['pitcher', 'pitch_type'], 100, 'pitch-type row')):
        g = r.groupby(key)[['g' + c for c in C + ['MIXED', 'MATCH']]].mean(); g['n'] = r.groupby(key).size(); g = g[g.n >= mn]
        for a, b in (('gMATCH', 'gMIXED'), ('gMATCH0', 'gMIXED0'), ('gMIXED0', 'gMIXED1'), ('gMATCH0', 'gMATCH1')):
            d = g[a] - g[b]; print(f'{nm} n={len(g)} {a[1:]} - {b[1:]}: mean {d.mean():+.3f} sd {d.std():.2f} max {d.abs().max():.1f} 1+ pt {100*(d.abs()>=1).mean():.1f}% spearman {g[a].corr(g[b], "spearman"):.4f}')
    g = r.groupby('pitch_type'); print((g.gMATCH.mean() - g.gMIXED.mean()).round(2).to_dict())
    h = (r.date.map({x: i for i, x in enumerate(sorted(r.date.unique()))}) % 2).values
    r['neg'] = -r.target_xrv
    a, b = r[h == 0].groupby('pitcher'), r[h == 1].groupby('pitcher'); ok = a.size()[lambda s: s >= 200].index.intersection(b.size()[lambda s: s >= 200].index)
    rng = np.random.default_rng(0); t = b.neg.mean()[ok].values; x, z = a.gMATCH.mean()[ok].values, a.gMIXED.mean()[ok].values
    f = lambda i: np.corrcoef(x[i], t[i])[0, 1] - np.corrcoef(z[i], t[i])[0, 1]; n = len(ok)
    print('2026 halves, rendered grade against the other half: MATCH - MIXED %+.4f SE %.4f n %d' % (f(np.arange(n)), np.std([f(rng.integers(0, n, n)) for _ in range(1000)]), n))


if __name__ == '__main__':
    {'run': run, 'read': read}[sys.argv[1]]()

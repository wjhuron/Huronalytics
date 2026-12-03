"""stuff_input_step_gate.py: correct the season steps in arm angle and extension (2026-12-02).

Same pitcher x pitch type, the mean moves at one season boundary in every month, both hands
and every type (scripts/research/level_shift/input_step_anatomy.py): arm angle -2.95 deg from
2021 to 2022, extension +.075 ft from 2022 to 2023. Every arm stands on the MATCH design
(all seasons on the plate midpoint), whose aggregates stuff_platez_plane_gate.py wrote.
  AA     2021 arm angle on the 2022 level
  EXT    2021 and 2022 extension on the 2023 level
  BOTH   the two together
  ALIGN  every season of both columns chained to the 2026 level
The shifts come from the inputs only, never from a result. Extra MATCH seeds 3-5 feed the fit-count curve.

    PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/stuff_input_step_gate.py run|read
"""
import gc, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stuff_gate_v2 as G
import stuff_platez_plane_gate as Z
ARMS = ('AA', 'EXT', 'BOTH', 'ALIGN')


def steps(F):
    """{col: {y: mean change y -> y+1, same pitcher x type, 100+ pitches in both}}"""
    S = {}
    for y, d in F.items():
        g = d.groupby(['pitcher', 'pitch_type'], observed=True); m = g[['arm_angle', 'extension']].mean(); S[y] = m[g.size() >= 100]
    out = {c: {} for c in ('arm_angle', 'extension')}
    for y in range(2021, 2026):
        j = S[y].join(S[y + 1], lsuffix='_a', rsuffix='_b', how='inner')
        for c in out: out[c][y] = float((j[c + '_b'] - j[c + '_a']).mean())
    return out


def shift(arm, y, st):
    """(arm angle add, extension add) for season y"""
    a = e = 0.0
    if arm == 'ALIGN': return tuple(sum(st[c][k] for k in range(y, 2026)) for c in ('arm_angle', 'extension'))
    if arm in ('AA', 'BOTH') and y == 2021: a = st['arm_angle'][2021]
    if arm in ('EXT', 'BOTH') and y <= 2022: e = st['extension'][2022]
    return a, e


def apply(d, y, arm, st):
    d = Z.mid(d, y); a, e = shift(arm, y, st) if arm != 'MATCH' else (0.0, 0.0)
    if a or e:
        d = d.copy(); d['arm_angle'] = (d.arm_angle + a).astype('float32'); d['extension'] = (d.extension + e).astype('float32')
    return d


def run():
    F = {y: Z.frame(y) for y in G.SEASONS}; G.set_arm_side_sign(list(F.values())); feats = G.variant_feats({}); st = steps(F)
    print('steps', st, flush=True)
    for a in ARMS: print(a, {y: tuple(round(v, 3) for v in shift(a, y, st)) for y in G.SEASONS}, flush=True)
    for arm, seeds in [(a, (0, 1, 2)) for a in ('BOTH', 'AA', 'EXT', 'ALIGN')] + [('MATCH', (3, 4, 5))]:
        for Y, Y1 in G.PAIRS:
            todo = [s for s in seeds if not os.path.exists(Z.agg_path(arm, Y, s))]
            if not todo: continue
            t0 = time.time(); ft = {y: apply(F[y], y, arm, st) for y in G.SEASONS if y not in (Y, Y1)}; sl = G.fit_vaa_slopes(list(ft.values()))
            parts, yy = [], []
            for y in list(ft):
                p = G.prepare(ft.pop(y), sl); parts.append(G.design(p, {}, feats)); yy.append(p.target_xrv.values); del p
            X = pd.concat(parts, ignore_index=True); del parts, ft; gc.collect()
            yv = np.concatenate(yy); P = G.prepare(apply(F[Y], Y, arm, st), sl); XY = G.design(P, {}, feats)
            for s in todo:
                a = G.aggregates(P.assign(stuff=-G.fit_predict(X, yv, XY, {}, s)), F[Y1]); m = G.metrics_from(a); q = Z.agg_path(arm, Y, s)
                pd.to_pickle(a, q + '.tmp'); os.replace(q + '.tmp', q)
                print(f'{Y} {arm} s{s} nxt raw {m["nxt_r"]:.4f} rend {m["nxt_r_rend"]:.4f} [{time.time()-t0:.0f}s]', flush=True)
            del X, XY, P, yv; gc.collect()


def tab(arm, Y, seeds=(0, 1, 2)):
    t = [G.nxt_table(Z.rd(arm, Y, s)) for s in seeds]; j = t[0].copy()
    for c in ('s', 's_r'): j[c] = sum(x[c].loc[j.index] for x in t) / len(t)
    return j


def read():
    rng = np.random.default_rng(0)
    for a in ARMS:
        for g in ('s', 's_r'):
            for tg in ('t', 'rv'):
                ds, ses = [], []
                for Y, _ in G.PAIRS:
                    x, z = tab(a, Y), tab('MATCH', Y); i0 = x.index.intersection(z.index); x, z = x.loc[i0], z.loc[i0]
                    f = lambda i: np.corrcoef(x[g].values[i], x[tg].values[i])[0, 1] - np.corrcoef(z[g].values[i], z[tg].values[i])[0, 1]
                    n = len(x); ds.append(f(np.arange(n))); ses.append(np.std([f(rng.integers(0, n, n)) for _ in range(500)]))
                print(f'{a} - MATCH  {"raw" if g=="s" else "rendered"}, next {"xRV" if tg=="t" else "actual RV"}: ' + ' '.join(f'{d:+.4f}' for d in ds)
                      + f' | mean {np.mean(ds):+.4f} SE {np.sqrt(np.sum(np.square(ses)))/5:.4f} wins {sum(d>0 for d in ds)}/5')
    for a in ARMS:
        for Y in (2021, 2025):
            T = {k: pd.concat([Z.rd(k, Y, s)['py'][['s_r', 'n']] for s in range(3)]).groupby(level=0).mean() for k in (a, 'MATCH')}
            d = (T[a].s_r - T['MATCH'].s_r)[T['MATCH'].n >= 300]; print(f'{a} graded {Y}: pitcher move sd {d.std():.2f} max {d.abs().max():.1f} 1+ pt {100*(d.abs()>=1).mean():.1f}%')
    print('\nnext-season r of the mean of N fits (MATCH, six seeds, mean over all subsets, five pairs)')
    from itertools import combinations
    for g in ('s', 's_r'):
        r = []
        for N in range(1, 7):
            v = []
            for Y, _ in G.PAIRS:
                t = [G.nxt_table(Z.rd('MATCH', Y, s)) for s in range(6)]; S = np.array([x.loc[t[0].index, g].values for x in t]); y = t[0].t.values
                v.append(np.mean([np.corrcoef(S[list(c)].mean(0), y)[0, 1] for c in combinations(range(6), N)]))
            r.append(np.mean(v))
        print({'s': 'raw', 's_r': 'rendered'}[g], ' '.join(f'N{i+1} {x:.5f}' for i, x in enumerate(r)))


if __name__ == '__main__':
    {'run': run, 'read': read}[sys.argv[1]]()

"""stuff_platez_plane_gate.py: what the mixed PlateZ plane does to Stuff+ (2026-12-02).

Savant's MLB plate_z is on the FRONT of the plate (y = 17/12 ft) in 2021-2025 and
on the MIDPOINT (8.5/12) in 2026. The nVAA feature reads it; VAA itself is at the
front plane everywhere. mid = front + .7083 * tan(VAA), per pitch.

Arms on the five gate pairs (Y -> Y+1, model fit on neither), 3 seeds:
  SHIPPED  the stored baseline: 2021-2025 front, 2026 midpoint
  MATCH    every season on the midpoint
  PRODSIM  the production case in replicate: the GRADED season Y on the
           midpoint, its training seasons as shipped (front, 2026 midpoint)
CHK re-runs SHIPPED (seed 0) and must reproduce the stored aggregates.

    PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/stuff_platez_plane_gate.py size|run|read
"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stuff_gate_v2 as G

OLD = os.path.join(G.ROOT, 'data', '_gate_v2', 'pre_v21_1202')   # the v20 baseline, moved at the v21 release
NEW = os.path.join(G.ROOT, 'data', '_gate_v2_midz')
DY_FT = (17 - 8.5) / 12
os.makedirs(NEW, exist_ok=True)


def mid(d, y):
    if y == 2026: return d
    d = d.copy()
    d['plate_z'] = (d['plate_z'].astype('float64') + DY_FT * np.tan(np.radians(d['vaa_raw'].astype('float64')))).astype('float32')
    return d


def frame(y): return G.load_frame(y, plane='front')   # as stored; load_frame itself converts since 2026-12-02


def size():
    """exactness of the conversion against the 2025 cache trajectory, and the nVAA shift"""
    F = {y: frame(y) for y in G.SEASONS}
    raw = G.fit_vaa_slopes(list(F.values())); M = {y: mid(F[y], y) for y in F}; new = G.fit_vaa_slopes(list(M.values()))
    print('slopes / zbar, mixed (refit) vs frozen vs all midpoint')
    for pt in ('FF', 'SI', 'FC', 'SL', 'ST', 'CH', 'FS', 'CU'):
        f = G.T.NVAA_SLOPES.get(pt); print(f'  {pt} mixed {raw[pt][0]:.4f} {raw[pt][1]:.4f} | frozen {f} | midpoint {new[pt][0]:.4f} {new[pt][1]:.4f}')
    out = []
    for pt in ('FF', 'SI', 'FC', 'SL', 'ST', 'CH', 'FS', 'CU'):
        for y in G.SEASONS:
            a, b = F[y][F[y].pitch_type == pt], M[y][M[y].pitch_type == pt]
            na = a.vaa_raw - raw[pt][0] * (a.plate_z - raw[pt][1]); nb = b.vaa_raw - new[pt][0] * (b.plate_z - new[pt][1])
            u = pd.DataFrame({'p': a.pitcher.values, 'a': na.values, 'b': nb.values}).groupby('p').agg(a=('a', 'mean'), b=('b', 'mean'), n=('a', 'size'))
            u = u[u.n >= 100]
            out.append((pt, y, na.mean(), nb.mean(), (u.b - u.a).std(), u.a.std()))
    o = pd.DataFrame(out, columns=['pt', 'y', 'mixed', 'matched', 'sd_shift_between_pitchers', 'sd_pitchers'])
    for c in ('mixed', 'matched'): print('\nmean nVAA,', c); print(o.pivot(index='pt', columns='y', values=c).round(3).to_string())
    o['2026 offset'] = np.nan
    for pt, g in o.groupby('pt'):
        w = g.y == 2026
        print(f'{pt}: 2026 minus 2025 nVAA: mixed {float(g.mixed[w].iloc[0]-g.mixed[g.y==2025].iloc[0]):+.3f}  matched {float(g.matched[w].iloc[0]-g.matched[g.y==2025].iloc[0]):+.3f}'
              f'  | between-pitcher SD of nVAA {g.sd_pitchers.mean():.3f}, SD of the per-pitcher change 2025 {g.sd_shift_between_pitchers[g.y==2025].iloc[0]:.3f}')


def agg_path(n, Y, s): return os.path.join(NEW, f'agg_{n}_{Y}_s{s}.pkl')


def run():
    F = {y: frame(y) for y in G.SEASONS}
    G.set_arm_side_sign(list(F.values()))
    feats = G.variant_feats({})
    for Y, Y1 in G.PAIRS:
        tr = [y for y in G.SEASONS if y not in (Y, Y1)]
        for arm, seeds in (('CHK', (0,)), ('MATCH', (0, 1, 2)), ('PRODSIM', (0, 1, 2))):
            todo = [s for s in seeds if not os.path.exists(agg_path(arm, Y, s))]
            if not todo: continue
            t0 = time.time()
            ft = {y: (mid(F[y], y) if arm == 'MATCH' else F[y]) for y in tr}
            fy = F[Y] if arm == 'CHK' else mid(F[Y], Y)
            sl = G.fit_vaa_slopes(list(ft.values()))
            parts, yy = [], []
            for y in tr:
                p = G.prepare(ft[y], sl); parts.append(G.design(p, {}, feats)); yy.append(p.target_xrv.values); del p
            X = pd.concat(parts, ignore_index=True); del parts, ft; gc.collect()
            yv = np.concatenate(yy); P = G.prepare(fy, sl); XY = G.design(P, {}, feats)
            for s in todo:
                pr = G.fit_predict(X, yv, XY, {}, s)
                a = G.aggregates(P.assign(stuff=-pr), F[Y1]); m = G.metrics_from(a)
                pd.to_pickle(a, agg_path(arm, Y, s) + '.tmp'); os.replace(agg_path(arm, Y, s) + '.tmp', agg_path(arm, Y, s))
                print(f'{Y} {arm} s{s} nxt raw {m["nxt_r"]:.4f} rend {m["nxt_r_rend"]:.4f} fut {m["fut_r"]:.4f} rel {m["rel"]:.4f} [{time.time()-t0:.0f}s]', flush=True)
            del X, XY, P, yv; gc.collect()


def rd(arm, Y, s): return pd.read_pickle(os.path.join(OLD, f'agg_SHIPPED_{Y}_s{s}.pkl') if arm == 'SHIPPED' else agg_path(arm, Y, s))


def read():
    print('CHK against stored SHIPPED, seed 0 (nxt_r):', ' '.join(f'{Y}: {G.metrics_from(rd("CHK", Y, 0))["nxt_r"]:.5f}/{G.metrics_from(rd("SHIPPED", Y, 0))["nxt_r"]:.5f}' for Y, _ in G.PAIRS))
    rng = np.random.default_rng(0)
    def tab(arm, Y):
        t = [G.nxt_table(rd(arm, Y, s)) for s in range(3)]
        j = t[0].copy()
        for c in ('s', 's_r'): j[c] = sum(x[c] for x in t) / 3
        return j
    for a, b in (('MATCH', 'SHIPPED'), ('MATCH', 'PRODSIM'), ('PRODSIM', 'SHIPPED')):
        for g in ('s', 's_r'):
            for tg in ('t', 'rv'):
                ds, ses = [], []
                for Y, _ in G.PAIRS:
                    x, z = tab(a, Y), tab(b, Y); z = z.loc[x.index]
                    f = lambda i: np.corrcoef(x[g].values[i], x[tg].values[i])[0, 1] - np.corrcoef(z[g].values[i], z[tg].values[i])[0, 1]
                    n = len(x); ds.append(f(np.arange(n))); ses.append(np.std([f(rng.integers(0, n, n)) for _ in range(500)]))
                print(f'{a} - {b}  grade {"raw" if g=="s" else "rendered"}, next-season {"xRV" if tg=="t" else "actual RV"}: ' + ' '.join(f'{d:+.4f}' for d in ds)
                      + f' | mean {np.mean(ds):+.4f} SE {np.sqrt(np.sum(np.square(ses)))/len(ses):.4f}, wins {sum(d > 0 for d in ds)}/5')
    print('\nhow far a rendered pitcher grade moves (300+ pitches), 3-seed means; noise = seed 0 against seed 1 of MATCH')
    for Y, _ in G.PAIRS:
        T = {a: pd.concat([rd(a, Y, s)['py'][['s_r', 'n']] for s in range(3)]).groupby(level=0).mean() for a in ('MATCH', 'PRODSIM')}
        n0, n1 = rd('MATCH', Y, 0)['py'], rd('MATCH', Y, 1)['py']; k = T['MATCH'].n >= 300
        d = (T['MATCH'].s_r - T['PRODSIM'].s_r)[k]; e = (n0.s_r - n1.s_r)[n0.n >= 300] / np.sqrt(3)
        print(f'{Y}: MATCH minus PRODSIM mean {d.mean():+.2f} sd {d.std():.2f} max {d.abs().max():.2f}, 1+ point {100*(d.abs()>=1).mean():.1f}% | 3-seed noise sd {e.std():.2f}')


if __name__ == '__main__':
    {'size': size, 'run': run, 'read': read}[sys.argv[1]]()

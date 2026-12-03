"""stuff_seed_average_read.py: next-season r of one fit against the mean of three fits,
from stored gate aggregates (stuff_platez_plane_gate.py). No fit runs here."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stuff_gate_v2 as G
import stuff_platez_plane_gate as Z
rng = np.random.default_rng(0)
for arm in ('SHIPPED', 'MATCH', 'PRODSIM'):
    for g in ('s', 's_r'):
        for tg in ('t', 'rv'):
            o, se = [], []
            for Y, _ in G.PAIRS:
                t = [G.nxt_table(Z.rd(arm, Y, s)) for s in range(3)]
                t = [x.loc[t[0].index] for x in t]; S = np.array([x[g].values for x in t]); y = t[0][tg].values
                f = lambda i: np.corrcoef(S.mean(0)[i], y[i])[0, 1] - np.mean([np.corrcoef(s[i], y[i])[0, 1] for s in S])
                n = len(y); o.append(f(np.arange(n))); se.append(np.std([f(rng.integers(0, n, n)) for _ in range(500)]))
            print(arm, {'s': 'raw', 's_r': 'rendered'}[g], {'t': 'xRV', 'rv': 'actual RV'}[tg], ' '.join(f'{d:+.4f}' for d in o), f'| mean {np.mean(o):+.4f} SE {np.sqrt(np.sum(np.square(se)))/5:.4f} wins {sum(d>0 for d in o)}/5')

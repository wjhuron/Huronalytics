"""End-to-end check of the age curve: does the whole chain price later seasons better?

tradevalue_age_decay_test.py chose the age curve on WAR. The engine does not
use decayed WAR directly: the price curve (tradevalue_pricecurve.py) maps a
decayed projection at horizon k to expected outcome dollars, and it is rebuilt
on the same decay. So the pooled chain and the age chain each get their own
curve here, and the objective is the engine's own currency:

    MSE of  curve_k(decayed projection)  against  step dollars of realized WAR

at horizons k = 1..3, leave one base season out (the curve of each chain is
fitted without the held-out season). Sample and gates are the price curve's.

Run from the repo root:
    .venv/bin/python scripts/tradevalue/tradevalue_age_chain_test.py
Research only: it writes nothing.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tradevalue_snapshot as snap  # noqa: E402
import tradevalue_pricecurve as pc  # noqa: E402
from tradevalue_engine import CONFIG, retain  # noqa: E402

POOLED = 0.21                         # the rate the age curve replaced
H = 0.4                               # the price curve's own window (its LOSO optimum)


def build(ctx):
    """rows (season, k, pooled projection, age projection, realized WAR, age)."""
    steamer = snap.load_steamer()
    rows = []
    for mlbam, hist in ctx["warhist"].items():
        for s in pc.SEASONS:
            st = steamer.get((s, mlbam))
            if s in pc.SKIP or st is None or (s - 1) not in hist:
                continue
            prev = hist[s - 1].get("age")
            age = prev + 1 if prev is not None else None
            for k in range(1, pc.HORIZONS):
                tgt = s + k
                if tgt in pc.SKIP or tgt > pc.SEASONS[-1]:
                    continue
                real = (hist.get(tgt) or {}).get("war", 0.0)
                w = max(0.0, st)
                rows.append((s, k, w * (1 - POOLED) ** k, w * retain(age, k, w), real,
                             age if age is not None else np.nan))
    return np.array(rows)


def main():
    a = build(snap.load_context())
    y = np.array([pc.step_m(x) for x in a[:, 4]])
    pred = {2: np.zeros(len(a)), 3: np.zeros(len(a))}
    seasons = sorted({int(s) for s in a[:, 0]})
    for s in seasons:
        for k in range(1, pc.HORIZONS):
            tr = (a[:, 0] != s) & (a[:, 1] == k)
            te = (a[:, 0] == s) & (a[:, 1] == k)
            if not te.any():
                continue
            for col in (2, 3):
                cv = pc.curve(a[tr][:, [0, 1, col, 4]], H)
                pred[col][te] = np.interp(a[te, col], pc.P_GRID, cv)
    e = {c: (pred[c] - y) ** 2 for c in pred}
    print(f"rows {len(a)}, horizons 1-{pc.HORIZONS - 1}, held-out season curves")
    print(f"all            pooled {e[2].mean():8.3f}  age {e[3].mean():8.3f}")
    wins = sum(e[3][a[:, 0] == s].mean() < e[2][a[:, 0] == s].mean() for s in seasons if (a[:, 0] == s).any())
    n_s = sum((a[:, 0] == s).any() for s in seasons)
    print(f"age chain wins {wins}/{n_s} held-out seasons")
    for k in range(1, pc.HORIZONS):
        m = a[:, 1] == k
        print(f"k={k} n {int(m.sum()):5d}  pooled {e[2][m].mean():8.3f}  age {e[3][m].mean():8.3f}")
    print("by age and projection: n, realized $M, pooled chain $M, age chain $M")
    for lo, hi in ((18, 25), (26, 28), (29, 31), (32, 34), (35, 45)):
        for wlo, whi in ((0, 2), (2, 4), (4, 99)):
            w0 = a[:, 2] / (1 - POOLED) ** a[:, 1]
            m = (a[:, 5] >= lo) & (a[:, 5] <= hi) & (w0 >= wlo) & (w0 < whi)
            if m.sum() < 30:
                continue
            print(f"  age {lo}-{hi} war {wlo}-{whi:<2} n {int(m.sum()):5d}  real {y[m].mean():6.2f}  "
                  f"pooled {pred[2][m].mean():6.2f}  age {pred[3][m].mean():6.2f}")


if __name__ == "__main__":
    main()

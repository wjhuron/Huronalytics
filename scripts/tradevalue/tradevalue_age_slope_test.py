"""Does a better player age on a flatter slope?

tradevalue_age_decay_test.py found the yearly WAR decline
    rate = clip(l0 + b * (age - 29))
and found no gain from a talent term on the LEVEL of the rate. The dollar
check (tradevalue_age_chain_test.py) then showed that the age-only form puts
players projected for 4+ WAR at ages 29 to 34 well under their realized value.
This tests a talent term on the SLOPE:
    rate = clip(l0 + (b + c * (min(war1, 6) - 2)) * (age - 29))

Same sample and objective as the age test: MSE against realized WAR 1 to 4
seasons ahead, a missing season counts as 0, leave one base season out.

Run from the repo root:
    .venv/bin/python scripts/tradevalue/tradevalue_age_slope_test.py
Research only: it writes nothing.
"""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tradevalue_age_decay_test as T  # noqa: E402

G_L0 = np.round(np.arange(0.12, 0.201, 0.01), 2)
G_B = np.round(np.arange(0.03, 0.0851, 0.0025), 4)
G_C = np.round(np.arange(-0.024, 0.0001, 0.002), 3)
G_B0 = np.round(np.arange(0.02, 0.0551, 0.0025), 4)      # the age-only form's own grid


def retain(p, age, w, h):
    cur, out = np.ones(len(age)), np.empty((len(age), h))
    tal = np.minimum(w, T.TALCAP) - T.TAL0
    for t in range(1, h + 1):
        cur = cur * (1 - np.clip(p[0] + (p[1] + p[2] * tal) * (age + t - T.AGE0), 0.0, 0.95))
        out[:, t - 1] = cur
    return out


def mse(p, d, h=T.H_FIT):
    return float(np.nanmean((d["w"][:, None] * retain(p, d["age"], d["w"], h) - d["real"][:, :h]) ** 2))


def main():
    d = T.load_sample()
    d = T.keep(d, ~np.isnan(d["age"]))
    grid = list(itertools.product(G_L0, G_B, G_C))
    grid0 = [(l, b, 0.0) for l in G_L0 for b in G_B0]
    best = min(grid, key=lambda p: mse(p, d))
    print(f"sample {len(d['w'])}; best (l0, b, c) = {best}  mse {mse(best, d):.5f}; "
          f"age only {mse(min(grid0, key=lambda p: mse(p, d)), d):.5f}")
    print("c curve:", " ".join(f"{c:.3f}:{mse((best[0], best[1], c), d):.5f}" for c in G_C))
    print("b curve:", " ".join(f"{b:.4f}:{mse((best[0], b, best[2]), d):.5f}" for b in G_B[::2]))
    wins = 0
    for s in T.BASE_SEASONS:
        tr, te = T.keep(d, d["s"] != s), T.keep(d, d["s"] == s)
        p, p0 = min(grid, key=lambda q: mse(q, tr)), min(grid0, key=lambda q: mse(q, tr))
        a, b = mse(p, te), mse(p0, te)
        wins += a < b
        print(f"  held-out {s}: slope form {p} {a:.4f} | age only {p0} {b:.4f}")
    print(f"slope form beats age only in {wins}/{len(T.BASE_SEASONS)}")


if __name__ == "__main__":
    main()

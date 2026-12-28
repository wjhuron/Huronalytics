"""Do young stars keep their projected WAR longer than the engine assumes?

Research only: changes nothing in the model. The engine cuts WAR by riskDecay
0.21 a season for every player. baseballtradevalues shows far higher values than
the engine for stars of 27-28 on long contracts (Soto, Guerrero Jr., Witt Jr.).
This script asks the realized record whether a "young star" class has its own,
slower decline.

Class: projected WAR >= W_CUT and age <= A_CUT in the base season. Both cuts are
conventions; the script prints a grid of them so the result can be read across
cuts, not at one chosen cut.

Form for the class: w * (1 - lam)^t, lam fitted on realized WAR 1 to 4 seasons
ahead (a missing season counts as 0, as stage 1 of tradevalue_market.py).
Validation: leave one base season out. Out-of-fit check: seasons 5 to 8 ahead.

Run from the repo root:  .venv/bin/python scripts/tradevalue/tradevalue_star_decay_test.py
"""
import json
from pathlib import Path

import numpy as np

import tradevalue_age_decay_test as A

OUT = A.DATA / "_tradevalue_star_decay_test.json"
G = np.round(np.arange(0.0, 0.45, 0.01), 2)
SHIPPED = 0.21
AGE3 = (0.15, 0.0225)          # the age curve fitted on war1 >= 3 (tradevalue_age_decay_test.py)


def pred_const(d, lam, H):
    return d["w"][:, None] * (1 - lam) ** np.arange(1, H + 1)[None, :]


def pred_age(d, H, p=AGE3):
    out, cum = [], np.ones(len(d["w"]))
    for k in range(1, H + 1):
        cum = cum * (1 - np.clip(p[0] + p[1] * (d["age"] + k - 29), 0, 0.95))
        out.append(d["w"] * cum)
    return np.array(out).T


def mse(pred, d, lo=1, hi=4):
    e = (pred[:, lo - 1:hi] - d["real"][:, lo - 1:hi]) ** 2
    return float(np.nanmean(e))


def fit(d):
    m = [mse(pred_const(d, l, 4), d) for l in G]
    i = int(np.argmin(m))
    return float(G[i]), m[i], 0 < i < len(G) - 1


def main():
    d = A.load_sample()
    d = A.keep(d, ~np.isnan(d["age"]))
    res = {"grid": {}}
    print("retention = mean realized WAR t seasons ahead / mean projected WAR")
    for label, m in [("star, age <= 28 (w >= 4)", (d["w"] >= 4) & (d["age"] <= 28)),
                     ("star, age 29+   (w >= 4)", (d["w"] >= 4) & (d["age"] >= 29)),
                     ("w 2-4, age <= 28", (d["w"] >= 2) & (d["w"] < 4) & (d["age"] <= 28)),
                     ("all w >= 1", d["w"] >= 1)]:
        g = A.keep(d, m)
        r = np.nanmean(g["real"], axis=0) / g["w"].mean()
        n = (~np.isnan(g["real"])).sum(axis=0)
        print(f"  {label:26s} n={len(g['w']):4d}  " + " ".join(f"{x:.2f}" for x in r)
              + "   n by t: " + " ".join(str(x) for x in n))
    print("  engine 0.21              " + " " * 9 + " ".join(f"{0.79**t:.2f}" for t in range(1, 9)))

    print("\nclass rate by cut: lam (interior?), n, held-out wins against 0.21 and against the age curve")
    for wc in (3.0, 3.5, 4.0, 4.5, 5.0):
        for ac in (26, 27, 28, 29, 30):
            g = A.keep(d, (d["w"] >= wc) & (d["age"] <= ac))
            if len(g["w"]) < 40:
                continue
            lam, m, interior = fit(g)
            w21 = wage = 0
            for s in A.BASE_SEASONS:
                tr, te = A.keep(g, g["s"] != s), A.keep(g, g["s"] == s)
                if len(te["w"]) < 3:
                    continue
                l, _, _ = fit(tr)
                e = mse(pred_const(te, l, 4), te)
                w21 += e < mse(pred_const(te, SHIPPED, 4), te)
                wage += e < mse(pred_age(te, 4), te)
            late = A.keep(g, g["s"] <= 2018)
            far = (mse(pred_const(late, lam, 8), late, 5, 8), mse(pred_const(late, SHIPPED, 8), late, 5, 8),
                   mse(pred_age(late, 8), late, 5, 8)) if len(late["w"]) >= 10 else (np.nan,) * 3
            res["grid"][f"{wc}_{ac}"] = {"n": len(g["w"]), "lam": lam, "interior": interior,
                                        "wins21": int(w21), "winsAge": int(wage), "far": far}
            print(f"  w >= {wc}  age <= {ac}  n={len(g['w']):4d}  lam {lam:.2f} {'int ' if interior else 'EDGE'}"
                  f"  MSE {m:.3f} (0.21: {mse(pred_const(g, SHIPPED, 4), g):.3f}, age: {mse(pred_age(g, 4), g):.3f})"
                  f"  wins {w21}/6 vs 0.21, {wage}/6 vs age   5-8 ahead: {far[0]:.2f} / {far[1]:.2f} / {far[2]:.2f}")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

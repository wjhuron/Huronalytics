"""What is a pitcher worth in the seasons AFTER a season he misses?

The engine starts every later season from the projection of the current
season. When that projection holds no games (a pitcher out for the season),
war1 is 0 and every later season is 0 too (2027: Hunter Greene, Cole Ragans).

Rule under test, for the seasons after the missed one:
    pred(s + k) = m * marcel(s) * retain(age_s, k)        k = 1..3
marcel(s) is the engine's Marcel talent from the three seasons before s, and
retain is the engine's age curve. m is the share of that talent that returns.

Sample (gate on the base only): pitchers who were on the 60-day injured list
at Jul 31 of season s and threw under 10 innings in s, with a Marcel talent
above 0. A missing later season counts as 0 WAR. 2020 is out as s.
Objective: MSE against realized WAR. Leave one season out.

Run from the repo root:
    .venv/bin/python scripts/tradevalue/tradevalue_missed_season_test.py
Research only: it writes data/_tradevalue_missed_season_test.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tradevalue_snapshot as snap  # noqa: E402
from tradevalue_engine import retain  # noqa: E402
from il_discount_fit import load_il, on_il  # noqa: E402

SEASONS = [2016, 2017, 2018, 2019, 2021, 2022, 2023]
LAST = 2026
H = 3
MAX_IPOUTS = 30                      # under 10 innings: the definition of a missed season
G_M = np.round(np.arange(0.0, 1.51, 0.05), 2)


def build():
    ctx = snap.load_context()
    il = load_il()
    rows = []
    for mlbam, hist in ctx["warhist"].items():
        for s in SEASONS:
            rec = hist.get(s) or {}
            if rec.get("ipouts", 0.0) >= MAX_IPOUTS or rec.get("pa", 0.0) >= 30:
                continue
            flag, kind = on_il(il.get(mlbam, []), f"{s}-07-31")
            if not flag or kind != "60":
                continue
            prev = [hist[y] for y in (s - 1, s - 2, s - 3) if y in hist]
            if not prev or sum(r.get("ipouts", 0.0) for r in prev) <= 0:
                continue                     # pitchers only
            age = next((hist[y]["age"] + (s - y) for y in (s - 1, s - 2, s - 3)
                        if y in hist and hist[y].get("age") is not None), None)
            base = snap.marcel(hist, s, age)
            if base <= 0:
                continue
            for k in range(1, H + 1):
                if s + k > LAST:
                    continue
                real = (hist.get(s + k) or {}).get("war", 0.0)
                rows.append((s, k, base * retain(age, k, base), real, mlbam))
    return np.array(rows)


def mse(a, m):
    return float(np.mean((m * a[:, 2] - a[:, 3]) ** 2))


def best(a):
    return float(min(G_M, key=lambda m: mse(a, m)))


def main():
    a = build()
    n_p = len({(r[0], r[4]) for r in a})
    print(f"sample: {n_p} missed pitcher-seasons, {len(a)} season-horizons")
    m_all = best(a)
    print("curve:", " ".join(f"{m:.2f}:{mse(a, m):.4f}" for m in G_M[::2]))
    print(f"optimum m = {m_all:.2f}" + ("  (GRID EDGE)" if m_all in (G_M[0], G_M[-1]) else "  (interior)"))
    for k in range(1, H + 1):
        g = a[a[:, 1] == k]
        print(f"  k={k} n={len(g)} predicted {g[:, 2].mean():.3f} realized {g[:, 3].mean():.3f} "
              f"ratio {g[:, 3].sum() / g[:, 2].sum():.2f}")
    wins0 = wins1 = 0
    out = []
    for s in SEASONS:
        tr, te = a[a[:, 0] != s], a[a[:, 0] == s]
        if not len(te):
            continue
        m = best(tr)
        f, z, o = mse(te, m), mse(te, 0.0), mse(te, 1.0)
        wins0 += f < z
        wins1 += f < o
        out.append({"season": s, "n": int(len(te)), "m": m, "fit": f, "zero": z, "one": o})
        print(f"  held-out {s} n={len(te):3d}: m={m:.2f} mse {f:.4f} | m=0 (engine now) {z:.4f} | m=1 {o:.4f}")
    print(f"fitted m beats m=0 in {wins0}/{len(out)}, beats m=1 in {wins1}/{len(out)}")
    (snap.DATA / "_tradevalue_missed_season_test.json").write_text(json.dumps(
        {"m": m_all, "n": n_p, "curve": {f"{m:.2f}": mse(a, m) for m in G_M}, "loso": out}, indent=1))


if __name__ == "__main__":
    main()

"""Field-value curve: expected dollars for a projected WAR, by horizon.

The price scale (CONFIG["dollarsPerWarTiers"], Clemens 2026) prices an
OUTCOME: a season over 2 WAR earns $13M a win on all of its wins. The
engine applied that step to the point PROJECTION, so 1.99 projected WAR
was worth $16.9M and 2.01 was worth $26.1M, and a projection over 2 WAR
was priced as if the player were certain to stay over 2. The prospect FV
table already averages outcome dollars through the scale; this gives MLB
projections the same treatment:

    value_k(p) = mean over similar player-seasons of  step(p + residual)

with residual = realized WAR - projected WAR at horizon k (k = 0 is the
projected season, k = 1 the season after, ...), taken from every
player-season whose projection is within H of p. Projections are
preseason Steamer, cut by the CONFIG ageDecay curve per season like the engine.

Sample gate is on the BASE period only (an MLB season in the year before
the projection); a player with no season at the horizon counts as 0 WAR.
2020 is out as a base and as a target (60-game WAR scaled to 162 is too
wide). Output: data/tradevalue_price_curve.json, read by
tradevalue_engine.field_value (engine + snapshot share it).

Run: python3 scripts/tradevalue/tradevalue_pricecurve.py
Prints the leave-one-season-out test (step vs marginal brackets vs this
curve, on realized outcome dollars) and the sweep that decides H.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tradevalue_snapshot as snap  # noqa: E402
from tradevalue_engine import CONFIG, retain  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
OUT_PATH = BASE / "data" / "tradevalue_price_curve.json"
SEASONS = list(range(2017, 2027))     # preseason Steamer vintages
SKIP = {2020}
HORIZONS = 4                          # k = 0..3; later years reuse k = 3
H_GRID = [0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2]
P_GRID = [round(0.05 * i, 2) for i in range(0, 161)]   # 0 .. 8 WAR
MIN_N = 40                            # widen the window below this


def step_m(w):
    """Outcome dollars ($M) on the source's tier scale."""
    w = max(0.0, w)
    for cap, rate in CONFIG["dollarsPerWarTiers"]:
        if cap is None or w < cap:
            return rate * w / 1e6
    raise AssertionError("tier table has no open tier")


def marg_m(w):
    w, v, lo = max(0.0, w), 0.0, 0.0
    for cap, rate in CONFIG["dollarsPerWarTiers"]:
        hi = w if cap is None else min(w, cap)
        v += rate * max(0.0, hi - lo) / 1e6
        if cap is None or w < cap:
            break
        lo = cap
    return v


def build_sample(ctx):
    """rows (base season, horizon k, projected WAR, realized WAR)."""
    steamer = snap.load_steamer()
    rows = []
    for mlbam, hist in ctx["warhist"].items():
        for s in SEASONS:
            st = steamer.get((s, mlbam))
            if s in SKIP or st is None or (s - 1) not in hist:
                continue
            prev_age = hist[s - 1].get("age")     # the engine's age curve, on his age in season s
            age = prev_age + 1 if prev_age is not None else None
            for k in range(HORIZONS):
                tgt = s + k
                if tgt in SKIP or tgt > SEASONS[-1]:
                    continue
                real = (hist.get(tgt) or {}).get("war", 0.0)
                rows.append((s, k, max(0.0, st) * retain(age, k, st), real))
    return np.array(rows)


def curve(train, h):
    """value ($M) on P_GRID from the rows of one horizon; monotone."""
    p, r = train[:, 2], train[:, 3]
    order = np.argsort(p)
    p, res = p[order], (r - p)[order]
    out = []
    for g in P_GRID:
        lo, hi = np.searchsorted(p, g - h), np.searchsorted(p, g + h, "right")
        if hi - lo < MIN_N:          # sparse top end: nearest MIN_N rows
            mid = min(max(np.searchsorted(p, g), MIN_N // 2),
                      len(p) - MIN_N // 2)
            lo, hi = mid - MIN_N // 2, mid + MIN_N // 2
        out.append(float(np.mean([step_m(g + e) for e in res[lo:hi]])))
    return np.maximum.accumulate(np.array(out))   # never falls as p rises


def main():
    ctx = snap.load_context()
    rows = build_sample(ctx)
    print(f"player-season-horizons: {len(rows)}")
    seasons = sorted({int(s) for s in rows[:, 0]})

    # --- leave one base season out: which form predicts outcome dollars
    print("\nLOSO MSE of realized outcome $M, horizon 0 "
          "(A step on projection | B marginal brackets | C curve by H)")
    r0 = rows[rows[:, 1] == 0]
    table = {h: [] for h in H_GRID}
    a_all, b_all = [], []
    for s in seasons:
        tr, te = r0[r0[:, 0] != s], r0[r0[:, 0] == s]
        y = np.array([step_m(x) for x in te[:, 3]])
        a_all.append(np.mean((np.array([step_m(x) for x in te[:, 2]]) - y) ** 2))
        b_all.append(np.mean((np.array([marg_m(x) for x in te[:, 2]]) - y) ** 2))
        for h in H_GRID:
            c = np.interp(te[:, 2], P_GRID, curve(tr, h))
            table[h].append(np.mean((c - y) ** 2))
    print(f"  A {np.mean(a_all):.2f}   B {np.mean(b_all):.2f} "
          f"(beats A in {sum(b < a for a, b in zip(a_all, b_all))}/{len(seasons)})")
    for h in H_GRID:
        w = sum(c < a for a, c in zip(a_all, table[h]))
        print(f"  C H={h:<4} {np.mean(table[h]):.3f}  beats A in {w}/{len(seasons)}")
    best_h = min(H_GRID, key=lambda h: np.mean(table[h]))
    edge = best_h in (H_GRID[0], H_GRID[-1])
    print(f"  best H = {best_h}" + ("  (GRID EDGE: extend the grid)" if edge else ""))

    # --- final curves on every season, all horizons
    curves = {}
    print("\ncalibration, all seasons in sample ($M): "
          "horizon, projection band, n, realized, step, curve")
    for k in range(HORIZONS):
        rk = rows[rows[:, 1] == k]
        cv = curve(rk, best_h)
        curves[str(k)] = [round(float(v), 4) for v in cv]
        for lo, hi in ((0, .5), (.5, 1.5), (1.5, 2.5), (2.5, 4), (4, 99)):
            m = (rk[:, 2] >= lo) & (rk[:, 2] < hi)
            if m.sum() < 20:
                continue
            real = np.mean([step_m(x) for x in rk[m, 3]])
            st = np.mean([step_m(x) for x in rk[m, 2]])
            print(f"  k={k} {lo:>3}-{hi:<3} n {int(m.sum()):5d}  real {real:6.2f}  "
                  f"step {st:6.2f}  curve {np.mean(np.interp(rk[m, 2], P_GRID, cv)):6.2f}")

    out = {
        "note": "expected outcome dollars ($M, base-season prices) for a "
                "projected WAR at horizon k; see tradevalue_pricecurve.py",
        "tiers": CONFIG["dollarsPerWarTiers"],
        "ageDecay": CONFIG["ageDecay"],
        "window": best_h, "pGrid": P_GRID, "valueMM": curves,
        "nRows": int(len(rows)), "seasons": seasons,
        "loso": {"step": round(float(np.mean(a_all)), 3),
                 "marginal": round(float(np.mean(b_all)), 3),
                 "curve": {str(h): round(float(np.mean(table[h])), 3)
                           for h in H_GRID}},
    }
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(OUT_PATH)
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

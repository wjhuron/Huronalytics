"""Does the WAR decline in the engine need an age term or a horizon shape?

The engine cuts projected WAR by one pooled rate (riskDecay 0.21) each season,
for every player at every age. tradevalue_market.py stage 1 chose it on realized
WAR 1 to 4 seasons ahead. Two limits of that fit are tested here:

  1. Age. load_warhist() drops the age column, so stage 1 saw every player at
     CONFIG["defaultAge"]. This script reads the real age from the CSV.
  2. Horizon. The fit stops at 4 seasons, and the engine applies the rate to
     contracts of 10 seasons. Base seasons 2016-2018 have 5 to 8 seasons of
     realized WAR, which no model here is fitted to.

Forms (w = the shipped war1, t = seasons ahead, a = age in the base season):
  POOLED   w * (1-lam)^t
  AGE      w * prod_k (1 - clip(l0 + b*(a+k-29)))          k = 1..t
  STEP     w * (1-f) * (1-r)^(t-1)
  STEPAGE  w * (1-f) * prod_k (1 - clip(r0 + b*(a+k-29)))  k = 2..t
  AGETAL   w * prod_k (1 - clip(l0 + b*(a+k-29) + c*(min(w,6)-2)))   k = 1..t

Objective: MSE against realized WAR, a missing season counts as 0 (as stage 1).
Validation: leave one base season out, each form refitted on the other seasons.

Run from the repo root:  .venv/bin/python scripts/tradevalue/tradevalue_age_decay_test.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tradevalue_snapshot as snap  # noqa: E402
from tradevalue_engine import CONFIG  # noqa: E402

BASE = Path(__file__).resolve().parent.parent.parent
DATA = BASE / "data"
BASE_SEASONS = [2016, 2017, 2018, 2019, 2021, 2022]
LAST = 2026
H_FIT, H_MAX = 4, 8
BALLAST = 2
AGE0 = 29
G_LAM = np.round(np.arange(0.0, 0.45, 0.01), 2)
G_B = np.round(np.arange(-0.01, 0.0501, 0.0025), 4)
G_F = np.round(np.arange(0.0, 0.45, 0.01), 2)
G_C = np.round(np.arange(-0.08, 0.0201, 0.01), 2)
TAL0, TALCAP = 2.0, 6.0


def load_sample():
    ages = {}
    for r in csv.DictReader(open(DATA / "tradevalue_warhist.csv")):
        if r["age"]:
            ages[(int(r["mlbam"]), int(r["season"]))] = int(float(r["age"]))
    ctx = snap.load_context()
    steamer = snap.load_steamer()
    rows = []
    for mlbam, hist in ctx["warhist"].items():
        for s in BASE_SEASONS:
            if s not in hist:
                continue
            st = steamer.get((s, mlbam))
            acc, tw = 0.0, 0
            for w, back in zip(snap.MARCEL_WEIGHTS, (1, 2, 3)):
                rec = hist.get(s - back)
                if rec is not None:
                    acc += w * rec["war"]
                    tw += w
            if st is None and tw == 0:
                continue
            if st is not None:
                war1 = st
            else:                     # exactly as stage 1: default age for the Marcel step
                war1 = (acc / tw) * (tw / (tw + BALLAST))
                if CONFIG["defaultAge"] >= 28:
                    war1 += snap.MARCEL_AGE_STEP
            real = [(hist.get(s + t) or {}).get("war", 0.0) if s + t <= LAST else np.nan
                    for t in range(1, H_MAX + 1)]
            rows.append((s, max(0.0, war1), ages.get((mlbam, s), np.nan), *real))
    a = np.array(rows, dtype=float)
    return {"s": a[:, 0].astype(int), "w": a[:, 1], "age": a[:, 2], "real": a[:, 3:]}


def keep(d, m):
    return {k: v[m] for k, v in d.items()}


def retain(form, p, age, H, w=None):
    """Share of war1 that remains at t = 1..H, one row for each player."""
    n = len(age)
    out = np.empty((n, H))
    if form == "POOLED":
        for t in range(1, H + 1):
            out[:, t - 1] = (1 - p[0]) ** t
        return out
    if form == "STEP":
        for t in range(1, H + 1):
            out[:, t - 1] = (1 - p[0]) * (1 - p[1]) ** (t - 1)
        return out
    cur = np.ones(n)
    if form == "AGETAL":
        for t in range(1, H + 1):
            cur = cur * (1 - np.clip(p[0] + p[1] * (age + t - AGE0) + p[2] * (np.minimum(w, TALCAP) - TAL0), 0.0, 0.95))
            out[:, t - 1] = cur
        return out
    for t in range(1, H + 1):
        if form == "AGE" or t > 1:
            l0, b = (p[0], p[1]) if form == "AGE" else (p[1], p[2])
            cur = cur * (1 - np.clip(l0 + b * (age + t - AGE0), 0.0, 0.95))
        else:
            cur = cur * (1 - p[0])
        out[:, t - 1] = cur
    return out


def mse(form, p, d, lo=1, hi=H_FIT):
    pred = d["w"][:, None] * retain(form, p, d["age"], hi, d["w"])
    e = (pred - d["real"][:, :hi])[:, lo - 1:]
    return float(np.nanmean(e ** 2))


GRIDS = {
    "POOLED": [(l,) for l in G_LAM],
    "AGE": [(l, b) for l in G_LAM for b in G_B],
    "STEP": [(f, r) for f in G_F for r in G_LAM],
    "STEPAGE": [(f, r, b) for f in G_F[::2] for r in G_LAM[::2] for b in G_B],
    "AGETAL": [(l, b, c) for l in G_LAM[::2] for b in G_B[4:] for c in G_C],
}


def fit(form, d):
    best = min(GRIDS[form], key=lambda p: mse(form, p, d))
    return tuple(float(x) for x in best)


def edge(form, p):
    axes = {"POOLED": [G_LAM], "AGE": [G_LAM, G_B], "STEP": [G_F, G_LAM],
            "STEPAGE": [G_F[::2], G_LAM[::2], G_B], "AGETAL": [G_LAM[::2], G_B[4:], G_C]}[form]
    return ["edge" if (v <= ax[0] + 1e-9 or v >= ax[-1] - 1e-9) else "interior"
            for v, ax in zip(p, axes)]


def main():
    d = load_sample()
    d = keep(d, ~np.isnan(d["age"]))
    print(f"sample: {len(d['w'])} player-seasons with an age, base seasons {BASE_SEASONS}")
    print(f"shipped POOLED 0.21: mse {mse('POOLED', (0.21,), d):.5f}")

    print("\n== full-sample fits (t = 1..4) ==")
    full = {}
    for form in GRIDS:
        full[form] = fit(form, d)
        print(f"{form:8s} {full[form]}  {edge(form, full[form])}  mse {mse(form, full[form], d):.5f}")
    print("\nPOOLED curve:", " ".join(f"{l:.2f}:{mse('POOLED', (l,), d):.4f}" for l in G_LAM[12:32:2]))
    l0 = full["AGE"][0]
    print("AGE slope curve at best l0:", " ".join(f"{b:.4f}:{mse('AGE', (l0, b), d):.4f}" for b in G_B[::2]))

    lb = full["AGETAL"]
    print("AGETAL talent curve at best l0, b:", " ".join(f"{c:.2f}:{mse('AGETAL', (lb[0], lb[1], c), d):.4f}" for c in G_C))
    print("\n== leave one base season out (refit on the others, score on the held season) ==")
    wins = {f: 0 for f in GRIDS if f != "POOLED"}
    wins21 = {f: 0 for f in GRIDS}
    for s in BASE_SEASONS:
        tr, te = keep(d, d["s"] != s), keep(d, d["s"] == s)
        res = {f: (fit(f, tr)) for f in GRIDS}
        sc = {f: mse(f, res[f], te) for f in GRIDS}
        m21 = mse("POOLED", (0.21,), te)
        for f in wins:
            wins[f] += sc[f] < sc["POOLED"]
        for f in wins21:
            wins21[f] += sc[f] < m21
        print(f"  {s} n={len(te['w'])}: shipped {m21:.4f} | " + " | ".join(f"{f} {sc[f]:.4f} {res[f]}" for f in GRIDS))
    print("wins against refitted POOLED:", wins, "of", len(BASE_SEASONS))
    print("wins against shipped 0.21:   ", wins21, "of", len(BASE_SEASONS))

    print("\n== seasons 5 to 8 ahead, base 2016-2018 (no form is fitted to these) ==")
    far = keep(d, d["s"] <= 2018)
    forms = {"SHIPPED": ("POOLED", (0.21,)), **{f: (f, full[f]) for f in GRIDS}}
    for name, (f, p) in forms.items():
        print(f"  {name:8s} mse t5-8 {mse(f, p, far, 5, H_MAX):.5f}")

    def table(label, m):
        g = keep(far, m)
        if not len(g["w"]):
            return
        print(f"  {label} (n={len(g['w'])}, mean war1 {g['w'].mean():.2f})")
        print("     t:        " + " ".join(f"{t:6d}" for t in range(1, H_MAX + 1)))
        print("     realized  " + " ".join(f"{x:6.2f}" for x in np.nanmean(g["real"], axis=0)))
        for name, (f, p) in forms.items():
            pr = (g["w"][:, None] * retain(f, p, g["age"], H_MAX, g["w"])).mean(axis=0)
            print(f"     {name:9s} " + " ".join(f"{x:6.2f}" for x in pr))

    print("\n== mean WAR by seasons ahead, base 2016-2018 ==")
    table("all players", np.ones(len(far["w"]), bool))
    for lo, hi in [(0, 26), (27, 29), (30, 32), (33, 99)]:
        table(f"age {lo}-{hi}", (far["age"] >= lo) & (far["age"] <= hi))
    table("war1 >= 4, age <= 29", (far["w"] >= 4) & (far["age"] <= 29))
    table("war1 >= 4, age >= 30", (far["w"] >= 4) & (far["age"] >= 30))
    table("war1 >= 3, age <= 29", (far["w"] >= 3) & (far["age"] <= 29))

    out = DATA / "_tradevalue_age_decay_test.json"
    out.write_text(json.dumps({"full": full, "winsVsPooled": wins, "winsVsShipped": wins21}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

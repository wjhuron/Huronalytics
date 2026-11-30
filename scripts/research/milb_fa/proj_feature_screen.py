"""Max out the FA pitcher projection: which extra inputs improve it? (2026-11-17, per Wally: "add
lots of different metrics and stats to the projection to see if there are others that improve
the projection? i want to max it out").

Same harness as rank_backtest.py: pool = AAA-primary pitcher-seasons, age 25+; target = season Y+1
RA9 over every level, translated to AAA, sign flipped (T_nRA9), weighted by Y+1 batters faced;
objective = weighted r WITHIN role (SP, RP demeaned apart), on held-out pairs; fits are
leave-one-pair-out weighted least squares (bt_run.fit_predict, shipped K = 25 shrink on the
translated inputs). Secondary target: Y+1 translated K-BB%.

Candidates
  BOX (FanGraphs minor-league lines, translated all-level the way the shipped inputs are,
       five pairs 2021-2025): K%, BB%, HR/9, HR/FB, BABIP, LOB%, ERA, FIP, LD%, FB%, IFFB%, Pull%,
       Oppo%, Cent%, WHIP, K/BB, strike%, pitches per BF, HBP%, WP%, own RA9, age^2, workload
       (log BF, games, IP per game), prior season (Y-1) K-BB% and RA9, height.
  TRACK (AAA only, three Hawk-Eye pairs 2023-2025, untranslated, unshrunk): every per-pitcher
       column of data/_aaa_battery.json (CSW, SwStr, whiff, zone, chase, z-contact, called
       strike, first-pitch strike, EV, hard-hit, barrel, xwOBAcon, xwOBA, wOBA, RV/100, velo,
       max velo, FF velo/IVB/spin/VAA/nVAA, extension, arm angle, Loc raw, xRV), target-clean
       Stuff+, AAA hpERA (hpera_aaa_build.py), AAA Pitcher+ (pplus_aaa_build.py).

Stage 1, one at a time: SHIPPED + candidate vs SHIPPED on the rows where the candidate exists, per
held-out pair, paired bootstrap SE (players resampled within pair). Pooled fit and the RP and SP
slices of it.
Stage 2, forward selection with an honest estimate: for each OUTER held-out pair, greedy forward
selection runs on the other pairs only (inner leave-one-pair-out; add the candidate with the best
mean inner delta, stop when none improves the mean inner r by more than STOP or wins fewer than all
but one inner pair), then the chosen set is scored on the outer pair. The nested r is the number to
believe; the set chosen on all pairs is reported beside it.
    PYTHONHASHSEED=0 python3 scripts/research/milb_fa/proj_feature_screen.py
Writes data/_milb_fa/_proj_screen/screen.json.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bt_run as BT  # noqa: E402
import bt_features as BF  # noqa: E402
import rank_backtest as RB  # noqa: E402

D = os.path.join(BT.ROOT, 'data', '_milb_fa')
OUT = os.path.join(D, '_proj_screen')
SHIP = RB.SHIP
B1 = 300            # bootstrap draws in the screen
STOP = 0.002        # minimum mean inner gain in r to keep adding (a convention; reported)
NUM = ['K%', 'BB%', 'HR/9', 'HR/FB', 'BABIP', 'LOB%', 'ERA', 'FIP', 'LD%', 'FB%', 'IFFB%', 'Pull%', 'Oppo%',
       'Cent%', 'WHIP', 'K/BB', 'Strikes', 'Pitches', 'HBP', 'WP', 'TBF', 'G', 'GS', 'IP', 'R']
BOX = ['K%', 'BB%', 'HR/9', 'HR/FB', 'BABIP', 'LOB%', 'ERA', 'FIP', 'LD%', 'FB%', 'IFFB%', 'Pull%', 'Oppo%',
       'Cent%', 'WHIP', 'K/BB', 'Str%', 'P/BF', 'HBP%', 'WP%']
_load = BT.load


def load(yr, side):
    df = _load(yr, side)
    if side == 'pit':
        for c in NUM:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df['Str%'] = df.Strikes / df.Pitches
        df['P/BF'] = df.Pitches / df.TBF
        df['HBP%'] = df.HBP / df.TBF
        df['WP%'] = df.WP / df.TBF
    return df


BT.load = load


def frame():
    BT.H = 1
    fr, _, _ = BT.build('pit', extra=BOX)
    fr['isSP'] = (fr.role == 'SP').astype(float)
    data = {y: BT.load(y, 'pit') for y in sorted(fr.pair.unique())}
    fr = BF.add_agerel(fr, data)
    fr = BF.add_xallm(fr, RB.STATS + ['nRA9'] + BOX, data)
    fr['age2'] = (fr.age - 28) ** 2
    fr['logBF'] = np.log(fr.nAll)
    # workload and prior season, from the raw lines
    for y in sorted(fr.pair.unique()):
        d = data[y]
        mi = d[d.lvl != 'MLB'].groupby('mlbId')[['G', 'GS', 'IP']].sum()
        m = fr.pair == y
        fr.loc[m, 'G_all'] = fr.loc[m, 'mlbId'].map(mi.G)
        ip = mi.IP.apply(lambda v: np.floor(v) + (v - np.floor(v)) * 10 / 3)
        fr.loc[m, 'IPperG'] = fr.loc[m, 'mlbId'].map(ip / mi.G)
        prev = fr[fr.pair == y - 1].set_index('mlbId')
        for s in ('xall_K-BB%', 'xall_nRA9'):
            fr.loc[m, 'prev_' + s] = fr.loc[m, 'mlbId'].map(prev[s]) if len(prev) else np.nan
    # MLB exposure: this season's share, and career MLB batters faced since 2021 through season Y
    fr['mlbShare'] = fr.mlbN / (fr.nAll + fr.mlbN)
    fr['anyMLB'] = (fr.mlbN > 0).astype(float)
    car = {}
    for y in sorted(fr.pair.unique()):
        cum = pd.concat([BT.load(yy, 'pit').query("lvl == 'MLB'")[['mlbId', 'w']] for yy in range(2021, y + 1)])
        car[y] = cum.groupby('mlbId').w.sum()
        m = fr.pair == y
        fr.loc[m, 'careerMLB'] = fr.loc[m, 'mlbId'].map(car[y]).fillna(0)
    fr['careerAnyMLB'] = (fr.careerMLB > 0).astype(float)
    h = json.load(open(os.path.join(BT.ROOT, 'data', '_gate_v2', 'pitcher_height.json')))['height_in']
    h.update({k: v for k, v in json.load(open(os.path.join(D, '_aaa_heights.json'))).items() if k not in h})
    fr['height'] = fr.mlbId.astype(str).map(h).astype(float)
    # tracking, AAA only
    bat = json.load(open(os.path.join(BT.ROOT, 'data', '_aaa_battery.json')))
    clean = json.load(open(os.path.join(D, '_rank_stuff_clean.json')))
    hp = json.load(open(os.path.join(D, '_hpera', 'aaa_hpera.json')))['AAA']
    pp = json.load(open(os.path.join(D, '_pplus', 'aaa_pitcherplus.json')))['AAA']
    keys = ['csw_pct', 'swstr_pct', 'whiff_pct', 'zone_pct', 'chase_pct', 'zcon_pct', 'cstr_pct', 'fps_pct',
            'ev', 'hh_pct', 'brl_pct', 'xwobacon', 'xwoba', 'woba', 'rv100', 'velo', 'velo_max', 'ff_velo',
            'ff_ivb', 'ff_spin', 'ff_vaa', 'ff_nvaa', 'ext', 'arm']
    for y in ('2023', '2024', '2025'):
        m = fr.pair == int(y)
        ids = fr.loc[m, 'mlbId'].astype(str)
        for k in keys:
            fr.loc[m, 't_' + k] = ids.map({p: e['battery'].get(k) for p, e in bat[y].items()})
        fr.loc[m, 't_loc'] = ids.map({p: e.get('loc', {}).get('v') for p, e in bat[y].items()})
        fr.loc[m, 't_xrv'] = ids.map({p: e.get('xrv', {}).get('v') for p, e in bat[y].items()})
        fr.loc[m, 't_n'] = ids.map({p: e['battery'].get('pitches') for p, e in bat[y].items()})
        fr.loc[m, 't_stuff'] = ids.map({p: v['s_r'] for p, v in clean.get(y, {}).items()})
        fr.loc[m, 't_hpERA'] = ids.map({p: v['v'] for p, v in hp[y].items()})
        fr.loc[m, 't_pplus'] = ids.map({p: v['v'] for p, v in pp[y].items()})
    for c in [c for c in fr if c.startswith('t_')]:
        fr[c] = pd.to_numeric(fr[c], errors='coerce')
    return fr


def heldout(fr, sc, cols, pairs, t, split=False):
    col = pd.Series(np.nan, index=sc.index)
    train_all = fr[fr.tw > 0]
    for hp in pairs:
        te = sc[sc.pair == hp]
        tr = train_all[(train_all.pair != hp) & train_all.pair.isin(pairs)].dropna(subset=[c for c in cols if c not in SHIP])
        col[te.index] = RB.predict(tr, te, cols, t, split)
    return col


def per_pair_r(sc, col, t, pairs, role=None):
    out = []
    for hp in pairs:
        m = (sc.pair == hp) & col.notna()
        if role:
            m &= sc.role == role
        d = sc[m]
        out.append(RB.wr(col[m], d['T_' + t], d.tw, d.role))
    return np.array(out)


def boot_delta(sc, a, b, t, pairs, role=None, B=B1, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        ds = []
        for hp in pairs:
            m = (sc.pair == hp) & a.notna() & b.notna()
            if role:
                m &= sc.role == role
            idx = np.flatnonzero(m.values)
            i = rng.choice(idx, len(idx))
            d = sc.iloc[i]
            ds.append(RB.wr(a.iloc[i], d['T_' + t], d.tw, d.role) - RB.wr(b.iloc[i], d['T_' + t], d.tw, d.role))
        out.append(np.mean(ds))
    return float(np.std(out))


def stage1(fr, sc, cands, pairs, t):
    rows = []
    base_all = heldout(fr, sc, SHIP, pairs, t)
    for c in cands:
        has = sc[c].notna()
        s2 = sc[has]
        if s2.pair.nunique() < len(pairs) or len(s2) < 100:
            continue
        base = heldout(fr, s2, SHIP, pairs, t)
        add = heldout(fr, s2, SHIP + [c], pairs, t)
        rec = {'cand': c, 'n': int(len(s2)), 'cover': round(float(has.mean()), 3)}
        for role in (None, 'RP', 'SP'):
            rb, ra = per_pair_r(s2, base, t, pairs, role), per_pair_r(s2, add, t, pairs, role)
            k = role or 'all'
            rec[k] = {'d': round(float(np.mean(ra - rb)), 4), 'wins': int((ra > rb).sum()),
                      'se': round(boot_delta(s2, add, base, t, pairs, role), 4)}
        rows.append(rec)
        a = rec['all']
        print(f"  {c:22s} n {rec['n']:5d}  all {a['d']:+.4f} (SE {a['se']:.4f}, {a['wins']}/{len(pairs)})  "
              f"RP {rec['RP']['d']:+.4f} ({rec['RP']['wins']})  SP {rec['SP']['d']:+.4f} ({rec['SP']['wins']})", flush=True)
    return sorted(rows, key=lambda r: -r['all']['d'] / max(r['all']['se'], 1e-4))


def forward(fr, sc, cands, pairs, t, max_k=8):
    """Greedy forward selection scored by leave-one-pair-out within `pairs`."""
    chosen = []
    base = per_pair_r(sc, heldout(fr, sc, SHIP, pairs, t), t, pairs)
    path = []
    while len(chosen) < max_k:
        best = None
        for c in cands:
            if c in chosen:
                continue
            r = per_pair_r(sc, heldout(fr, sc, SHIP + chosen + [c], pairs, t), t, pairs)
            gain = r - base
            if best is None or gain.mean() > best[1].mean():
                best = (c, gain, r)
        if best is None or best[1].mean() < STOP or (best[1] > 0).sum() < len(pairs) - 1:
            break
        chosen.append(best[0])
        base = best[2]
        path.append((best[0], round(float(best[1].mean()), 4), int((best[1] > 0).sum())))
    return chosen, path


def nested(fr, sc, cands, pairs, t):
    """Outer leave-one-pair-out around forward selection: the honest gain of the PROCEDURE."""
    res = []
    for out in pairs:
        inner = [p for p in pairs if p != out]
        chosen, _ = forward(fr, sc[sc.pair.isin(inner)], cands, inner, t)
        te = sc[sc.pair == out]
        tr = fr[(fr.tw > 0) & fr.pair.isin(inner)]
        base = RB.predict(tr, te, SHIP, t)
        sel = RB.predict(tr.dropna(subset=chosen), te, SHIP + chosen, t) if chosen else base
        rb = RB.wr(base, te['T_' + t], te.tw, te.role)
        rs = RB.wr(sel, te['T_' + t], te.tw, te.role)
        res.append({'outer': int(out), 'chosen': chosen, 'r_ship': round(float(rb), 4), 'r_sel': round(float(rs), 4)})
        print(f'   outer {out}: chose {chosen} -> r {rs:.3f} vs shipped {rb:.3f}', flush=True)
    return res


def bias_check(fr, sc, pairs, t):
    """Held-out SHIPPED miss by MLB exposure: weighted mean of (actual - projected), Y+1 RA9
    translated to AAA with the sign flipped, so a POSITIVE miss = the group beat its projection
    (undervalued). Paired-bootstrap SE over players within pair."""
    pred = heldout(fr, sc, SHIP, pairs, t)
    res = sc['T_' + t] - pred
    grp = pd.cut(sc.careerMLB, [-1, 0, 99, 1e9], labels=['career MLB 0', 'career MLB 1-99 BF', 'career MLB 100+ BF'])
    rng = np.random.default_rng(1)
    out = {}
    for g in grp.cat.categories:
        m = (grp == g) & res.notna()
        r, w = res[m].values, sc.tw[m].values
        mu = np.average(r, weights=w)
        bs = [np.average(r[i], weights=w[i]) for i in (rng.integers(0, len(r), len(r)) for _ in range(500))]
        per = [round(float(np.average(res[m & (sc.pair == p)], weights=sc.tw[m & (sc.pair == p)])), 3)
               if (m & (sc.pair == p)).sum() else None for p in pairs]
        out[g] = {'n': int(m.sum()), 'miss': round(float(mu), 3), 'se': round(float(np.std(bs)), 3), 'by_pair': per}
        print(f'   {g:20s} n {m.sum():5d}  mean miss {mu:+.3f} runs/9 (SE {np.std(bs):.3f})  by pair {per}', flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    fr = frame()
    pool = fr[(fr.lvl == 'AAA') & (fr.age >= 25)]
    box = ['xall_' + s for s in BOX] + ['xall_nRA9', 'age2', 'logBF', 'G_all', 'IPperG',
                                       'prev_xall_K-BB%', 'prev_xall_nRA9', 'height',
                                       'mlbShare', 'anyMLB', 'careerAnyMLB']
    track = [c for c in fr if c.startswith('t_') and c != 't_n']
    res = {}
    for t in ('nRA9', 'K-BB%'):
        sc = pool[(pool.tw > 0) & pool['T_' + t].notna()].dropna(subset=SHIP).copy()
        p5 = sorted(sc.pair.unique())
        base = per_pair_r(sc, heldout(fr, sc, SHIP, p5, t), t, p5)
        print(f'\n=== target {t}: n {len(sc)}, SHIPPED within-role r by pair {np.round(base, 3)} mean {base.mean():.3f}')
        if t == 'nRA9':
            print(' bias check, held-out SHIPPED miss by career MLB exposure (+ = beat the projection):')
            res.setdefault('bias', bias_check(fr, sc, p5, t))
        print(' stage 1, box-score candidates (5 pairs):')
        s1b = stage1(fr, sc, box, p5, t)
        s3 = sc[sc.pair.isin([2023, 2024, 2025]) & sc.t_n.notna()]
        p3 = [2023, 2024, 2025]
        print(f' stage 1, tracking candidates (3 pairs, n {len(s3)}):')
        s1t = stage1(fr, s3, track, p3, t)
        res[t] = {'stage1_box': s1b, 'stage1_track': s1t}
        if t == 'nRA9':
            print(' stage 2, box-score forward selection, nested over 5 pairs:')
            nb = nested(fr, sc, [r['cand'] for r in s1b], p5, t)
            fb = forward(fr, sc, [r['cand'] for r in s1b], p5, t)
            print('   chosen on all 5:', fb[1])
            print(' stage 2, box + tracking forward selection, nested over 3 pairs:')
            allc = [r['cand'] for r in s1b] + [r['cand'] for r in s1t]
            s3b = s3.dropna(subset=[])
            nt = nested(fr, s3b, allc, p3, t)
            ft = forward(fr, s3b, allc, p3, t)
            print('   chosen on all 3:', ft[1])
            res[t].update({'nested_box': nb, 'forward_box': fb[1], 'nested_all': nt, 'forward_all': ft[1]})
        json.dump(res, open(os.path.join(OUT, 'screen.json.tmp'), 'w'), indent=1)
        os.replace(os.path.join(OUT, 'screen.json.tmp'), os.path.join(OUT, 'screen.json'))


if __name__ == '__main__':
    main()

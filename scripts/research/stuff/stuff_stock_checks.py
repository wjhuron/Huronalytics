"""stuff_stock_checks.py - four face-validity checks on shipped Stuff+.

Source (2026-11-29): Robert Stock's list of things a stuff model must show.
  1  grades rise against good hitters (the results get worse)
  2  the best stuff is not at the best locations
  3  grades rise as the strikes increase
  4  the response curves of the features do not bounce

Checks 1 to 3 read the per-pitch Stuff+ atom in the sheet column (MLB rows of
the pitch cache). Every comparison is INSIDE one (pitcher, pitch type, batter
hand) group, because good hitters, counts and locations each see a different
mix of pitchers and pitch types, and batter hand is a model input
(platoon_same). Standard errors are a pitcher bootstrap.

Check 4 is partial dependence of the bundle's full model: for a sample of
pitches of one type, one feature is set to each value of a grid (2nd to 98th
percentile of that type) and the mean prediction is read, in Stuff+ points of
that type. Partial dependence moves one feature alone, so it also reads
combinations no pitcher throws; it shows what the model learned, not what a
real pitch would gain.

All four are diagnostics. Nothing here is an objective, and nothing is tuned.

Usage (repo root, alone on this machine):
  .venv/bin/python scripts/research/stuff/stuff_stock_checks.py extract
  .venv/bin/python scripts/research/stuff/stuff_stock_checks.py c123
  .venv/bin/python scripts/research/stuff/stuff_stock_checks.py pdp
Writes data/_stuff_stock_checks/.
"""
import gc
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(DATA, '_stuff_stock_checks')
FRAME = os.path.join(OUT, 'frame.pkl')

TYPES = ['FF', 'SI', 'FC', 'SL', 'ST', 'CU', 'KC', 'CH', 'FS']
MIN_GROUP = 50          # convention: pitches in a (pitcher, type, hand) group
MIN_HITTER_PA = 200     # convention: PA for a hitter's xwOBA to count
BOOT_B = 1000
SEED = 0
# check 4
PDP_TYPES = ['FF', 'SI', 'FC', 'SL', 'ST', 'CU', 'CH', 'FS']
PDP_N = 4000            # sampled pitches per type
PDP_GRID = 25
TURN_PTS = 0.5          # convention: a reversal under this many points is not a turn


def fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x


# ------------------------------------------------------------------ extract
def extract():
    os.makedirs(OUT, exist_ok=True)
    D = pickle.load(open(os.path.join(DATA, 'all_pitches_rs_cache.pkl'), 'rb'))
    ep = {(p.get('Pitcher'), p.get('PTeam')) for p in D if p.get('Pitch Type') == 'EP'}
    rows = []
    for p in D:
        if p.get('_source') != 'MLB' or (p.get('Pitcher'), p.get('PTeam')) in ep:
            continue
        if p.get('Pitch Type') not in TYPES:
            continue
        pid = p.get('PitchID') or ''
        parts = pid.split('_')
        cnt = p.get('Count') or ''
        b, s = (cnt.split('-') + [''])[:2] if '-' in cnt else ('', '')
        rows.append((p.get('Pitcher'), p.get('PTeam'), p.get('Throws'), p.get('Pitch Type'),
                     p.get('Batter'), p.get('BTeam'), p.get('Bats'),
                     fnum(p.get('Stuff+')), fnum(p.get('Loc+')),
                     fnum(p.get('Velocity')), fnum(p.get('RunExp')),
                     fnum(p.get('PlateX')), fnum(p.get('PlateZ')),
                     fnum(p.get('SzTop')), fnum(p.get('SzBot')),
                     fnum(b), fnum(s), p.get('InZone'),
                     parts[0] if parts else '', fnum(parts[1]) if len(parts) > 1 else np.nan,
                     fnum(parts[2]) if len(parts) > 2 else np.nan))
    del D
    gc.collect()
    F = pd.DataFrame(rows, columns=[
        'pitcher', 'pteam', 'throws', 'pt', 'batter', 'bteam', 'bats', 'stuff', 'loc',
        'velo', 'runexp', 'px', 'pz', 'sztop', 'szbot', 'balls', 'strikes', 'inzone',
        'game', 'ab', 'pn'])
    n0 = len(F)
    F = F[np.isfinite(F['stuff'].values)].reset_index(drop=True)
    print(f'MLB pitches of the nine types: {n0}; with a Stuff+ atom: {len(F)}')

    # hitter quality: season xwOBA from the shipped leaderboard, joined through mlbId
    H = json.load(open(os.path.join(DATA, 'hitter_leaderboard_rs.json')))
    key_id = {}
    best = {}
    for r in H:
        mid = r.get('mlbId')
        if mid is None or r.get('_isROC') or r.get('team') in ('ROC', 'AAA'):
            continue
        key_id[(r.get('hitter'), r.get('team'))] = mid
        if r.get('xwOBA') is None or r.get('pa') is None:
            continue
        if mid not in best or r['pa'] > best[mid][0]:
            best[mid] = (r['pa'], float(r['xwOBA']))       # the season row has the most PA
    mid = [key_id.get(k) for k in zip(F['batter'], F['bteam'])]
    F['bid'] = pd.array(mid, dtype='Int64')
    F['bpa'] = [best[m][0] if m in best else np.nan for m in mid]
    F['bxw'] = [best[m][1] if m in best else np.nan for m in mid]
    print(f'pitches with a hitter id: {F["bid"].notna().mean():.3%}; '
          f'with a season xwOBA: {np.isfinite(F["bxw"]).mean():.3%}')
    tmp = FRAME + '.tmp'
    F.to_pickle(tmp)
    os.replace(tmp, FRAME)
    print('wrote', FRAME)


# ------------------------------------------------------------------ helpers
def group_demean(F, cols, keys):
    g = F.groupby(keys, sort=False)
    out = {}
    for c in cols:
        out[c] = F[c].values - g[c].transform('mean').values
    return out


def fe_slopes(F, y, xs, keys, rng):
    """OLS of y on xs with fixed effects on `keys`; pitcher bootstrap SE."""
    cols = [y] + xs
    ok = np.ones(len(F), bool)
    for c in cols:
        ok &= np.isfinite(F[c].values)
    S = F.loc[ok, list(dict.fromkeys(cols + keys + ['pitcher']))]
    dm = group_demean(S, cols, keys)
    Y = dm[y]
    X = np.column_stack([dm[c] for c in xs])
    codes, _ = pd.factorize(S['pitcher'].values)
    npit = codes.max() + 1
    k = len(xs)
    xtx = np.zeros((npit, k, k))
    xty = np.zeros((npit, k))
    for i in range(k):
        xty[:, i] = np.bincount(codes, X[:, i] * Y, npit)
        for j in range(k):
            xtx[:, i, j] = np.bincount(codes, X[:, i] * X[:, j], npit)
    beta = np.linalg.solve(xtx.sum(0), xty.sum(0))
    boots = np.empty((BOOT_B, k))
    for b in range(BOOT_B):
        w = np.bincount(rng.integers(0, npit, npit), minlength=npit).astype(float)
        boots[b] = np.linalg.solve(np.tensordot(w, xtx, 1), w @ xty)
    return beta, boots.std(0), int(ok.sum())


def cell_means(F, val, cell, keys, rng):
    """Mean of the group-demeaned `val` per level of `cell`; pitcher bootstrap SE."""
    ok = np.isfinite(F[val].values) & F[cell].notna().values
    S = F.loc[ok, list(dict.fromkeys([val, cell, 'pitcher'] + keys))]
    r = group_demean(S, [val], keys)[val]
    lv, levels = pd.factorize(S[cell].values, sort=True)
    pc, _ = pd.factorize(S['pitcher'].values)
    npit, nl = pc.max() + 1, len(levels)
    sm = np.zeros((npit, nl))
    nn = np.zeros((npit, nl))
    np.add.at(sm, (pc, lv), r)
    np.add.at(nn, (pc, lv), 1.0)
    mean = sm.sum(0) / nn.sum(0)
    boots = np.empty((BOOT_B, nl))
    for b in range(BOOT_B):
        w = np.bincount(rng.integers(0, npit, npit), minlength=npit).astype(float)
        boots[b] = (w @ sm) / np.maximum(w @ nn, 1.0)
    return levels, mean, boots.std(0), nn.sum(0).astype(int)


def show(title, levels, mean, se, n, fmt='{:6.2f}'):
    print(title)
    for l, m, s, k in zip(levels, mean, se, n):
        print(f'   {str(l):>10}  ' + fmt.format(m) + f'  (SE {s:.2f})  n {k}')


# ------------------------------------------------------------------ checks 1-3
def c123():
    rng = np.random.default_rng(SEED)
    F = pd.read_pickle(FRAME)
    G3 = ['pitcher', 'pt', 'bats']
    F = F[F['bats'].isin(['L', 'R'])]
    sz = F.groupby(G3)['stuff'].transform('size')
    F = F[sz >= MIN_GROUP].reset_index(drop=True)
    print(f'pitches in groups of {MIN_GROUP}+: {len(F)}; groups {F.groupby(G3).ngroups}; '
          f'pitchers {F["pitcher"].nunique()}')
    res = {'n': int(len(F))}

    # ---------------- check 1: hitter quality
    print('\n=== CHECK 1: grades against good and bad hitters ===')
    H = F[(F['bpa'] >= MIN_HITTER_PA) & np.isfinite(F['bxw'])].copy()
    hit = H.drop_duplicates('bid')
    mu, sd = hit['bxw'].mean(), hit['bxw'].std()
    H['qz'] = (H['bxw'] - mu) / sd
    print(f'hitters with {MIN_HITTER_PA}+ PA: {len(hit)}; xwOBA mean {mu:.3f}, SD {sd:.3f}; '
          f'pitches {len(H)}')
    H['strikes_c'] = H['strikes']
    H['balls_c'] = H['balls']
    c1 = {}
    for name, y in (('Stuff+ points', 'stuff'), ('velocity mph', 'velo'),
                    ('RunExp per 100, pitcher side', 'runexp')):
        if y == 'runexp':
            H['_y'] = H['runexp'] * 100
        else:
            H['_y'] = H[y]
        b1, s1, n1 = fe_slopes(H, '_y', ['qz'], G3, rng)
        b2, s2, _ = fe_slopes(H, '_y', ['qz', 'strikes_c', 'balls_c'], G3, rng)
        b3, s3, _ = fe_slopes(H, '_y', ['qz', 'strikes_c', 'balls_c', 'ab'], G3 + ['game'], rng)
        print(f'  {name:<28} per 1 SD of hitter xwOBA: {b1[0]:7.3f} (SE {s1[0]:.3f})'
              f' | + count {b2[0]:7.3f} (SE {s2[0]:.3f})'
              f' | + same game, at-bat number {b3[0]:7.3f} (SE {s3[0]:.3f})   n {n1}')
        c1[y] = {'plain': [b1[0], s1[0]], 'count': [b2[0], s2[0]], 'game': [b3[0], s3[0]]}
    q = H['qz'].values
    lo, hi = np.quantile(hit['bxw'], [1 / 3, 2 / 3])
    H['tier'] = np.where(H['bxw'] <= lo, '1 bottom third',
                         np.where(H['bxw'] >= hi, '3 top third', '2 middle'))
    lv, m, s, n = cell_means(H, 'stuff', 'tier', G3, rng)
    show('  Stuff+ against the group mean, by hitter third (points):', lv, m, s, n)
    c1['tiers'] = {str(a): [float(b), float(c)] for a, b, c in zip(lv, m, s)}
    print('  by pitch type, Stuff+ points per 1 SD of hitter xwOBA (count controlled):')
    c1['by_type'] = {}
    for pt in TYPES:
        S = H[H['pt'] == pt]
        if S['pitcher'].nunique() < 30:
            continue
        b, s_, n_ = fe_slopes(S, 'stuff', ['qz', 'strikes_c', 'balls_c'], G3, rng)
        print(f'     {pt}: {b[0]:7.3f} (SE {s_[0]:.3f})  n {n_}')
        c1['by_type'][pt] = [float(b[0]), float(s_[0])]
    res['check1'] = c1
    del H, q
    gc.collect()

    # ---------------- check 3: count
    print('\n=== CHECK 3: grades by count ===')
    C = F[np.isfinite(F['strikes']) & np.isfinite(F['balls'])].copy()
    C['cnt'] = C['balls'].astype(int).astype(str) + '-' + C['strikes'].astype(int).astype(str)
    c3 = {}
    for name, y in (('Stuff+ points', 'stuff'), ('velocity mph', 'velo')):
        b, s, n = fe_slopes(C, y, ['strikes', 'balls'], G3, rng)
        print(f'  {name:<16} per strike {b[0]:7.3f} (SE {s[0]:.3f}); per ball {b[1]:7.3f} '
              f'(SE {s[1]:.3f})   n {n}')
        c3[y] = {'strike': [b[0], s[0]], 'ball': [b[1], s[1]]}
    lv, m, s, n = cell_means(C, 'stuff', 'strikes', G3, rng)
    show('  Stuff+ against the group mean, by strikes:', lv, m, s, n)
    c3['by_strikes'] = {str(a): [float(b), float(c)] for a, b, c in zip(lv, m, s)}
    lv, m, s, n = cell_means(C, 'stuff', 'cnt', G3, rng)
    show('  Stuff+ against the group mean, by count:', lv, m, s, n)
    c3['by_count'] = {str(a): [float(b), float(c)] for a, b, c in zip(lv, m, s)}
    lv, m, s, n = cell_means(C, 'velo', 'cnt', G3, rng)
    show('  velocity against the group mean, by count (mph):', lv, m, s, n)
    print('  by pitch type, Stuff+ points per strike:')
    c3['by_type'] = {}
    for pt in TYPES:
        S = C[C['pt'] == pt]
        if S['pitcher'].nunique() < 30:
            continue
        b, s_, n_ = fe_slopes(S, 'stuff', ['strikes', 'balls'], G3, rng)
        print(f'     {pt}: {b[0]:7.3f} (SE {s_[0]:.3f})  n {n_}')
        c3['by_type'][pt] = [float(b[0]), float(s_[0])]
    res['check3'] = c3
    del C
    gc.collect()

    # ---------------- check 2: location
    print('\n=== CHECK 2: grades by location ===')
    L = F[np.isfinite(F['px']) & np.isfinite(F['pz']) & np.isfinite(F['sztop'])
          & np.isfinite(F['szbot']) & np.isfinite(F['loc'])].copy()
    L['xin'] = np.where(L['bats'] == 'L', L['px'], -L['px'])     # positive = toward the batter
    L['zn'] = (L['pz'] - L['szbot']) / (L['sztop'] - L['szbot'])
    xl = ['1 far away', '2 away', '3 middle', '4 in', '5 far in']
    zl = ['1 below', '2 low', '3 mid', '4 high', '5 above']
    L['xb'] = pd.cut(L['xin'], [-np.inf, -0.83, -0.277, 0.277, 0.83, np.inf], labels=xl).astype(str)
    L['zb'] = pd.cut(L['zn'], [-np.inf, 0, 1 / 3, 2 / 3, 1, np.inf], labels=zl).astype(str)
    L['cell'] = L['zb'] + ' | ' + L['xb']
    dm = group_demean(L, ['stuff', 'loc', 'velo'], G3)
    L['rs'], L['rl'] = dm['stuff'], dm['loc']
    c2 = {}
    r_pitch = np.corrcoef(L['rs'], L['rl'])[0, 1]
    print(f'  pitch-level r (Stuff+ against Loc+, both inside the group): {r_pitch:.4f}   n {len(L)}')
    c2['r_pitch'] = float(r_pitch)
    lv, m, s, n = cell_means(L, 'stuff', 'inzone', G3, rng)
    show('  Stuff+ against the group mean, in the zone or not:', lv, m, s, n)
    print('  by pitch type: SD across the 25 cells of mean Stuff+ and of mean Loc+ (points),')
    print('  the largest and smallest Stuff+ cell, and the cell-level r (pitch-weighted):')
    c2['by_type'] = {}
    for pt in ['ALL'] + TYPES:
        S = L if pt == 'ALL' else L[L['pt'] == pt]
        if S['pitcher'].nunique() < 30:
            continue
        a = S.groupby('cell').agg(n=('rs', 'size'), s=('rs', 'mean'), l=('rl', 'mean'))
        a = a[a['n'] >= 500]
        w = a['n'].values / a['n'].sum()
        ms, ml = (w * a['s']).sum(), (w * a['l']).sum()
        sds = np.sqrt((w * (a['s'] - ms) ** 2).sum())
        sdl = np.sqrt((w * (a['l'] - ml) ** 2).sum())
        r = (w * (a['s'] - ms) * (a['l'] - ml)).sum() / (sds * sdl)
        print(f'     {pt:>3}: Stuff+ cell SD {sds:5.2f}, Loc+ cell SD {sdl:6.2f}, r {r:6.3f}; '
              f'max {a["s"].max():5.2f} at [{a["s"].idxmax()}], '
              f'min {a["s"].min():5.2f} at [{a["s"].idxmin()}]')
        c2['by_type'][pt] = {'stuff_sd': float(sds), 'loc_sd': float(sdl), 'r': float(r),
                             'cells': {k: [int(v.n), float(v.s), float(v.l)]
                                       for k, v in a.iterrows()}}
    for pt in ('FF', 'ST'):
        S = L[L['pt'] == pt]
        tb = S.pivot_table(index='zb', columns='xb', values='rs', aggfunc='mean').round(2)
        tl = S.pivot_table(index='zb', columns='xb', values='rl', aggfunc='mean').round(1)
        print(f'  {pt} Stuff+ against the group mean, by cell (rows top to bottom = above to below):')
        print(tb.iloc[::-1].to_string())
        print(f'  {pt} Loc+ against the group mean, same cells:')
        print(tl.iloc[::-1].to_string())
    res['check2'] = c2
    with open(os.path.join(OUT, 'c123.json.tmp'), 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(os.path.join(OUT, 'c123.json.tmp'), os.path.join(OUT, 'c123.json'))


def count_turns(pts, thr):
    """Direction reversals of at least `thr` points along the curve."""
    turns, direction, ext = 0, 0, pts[0]
    for v in pts[1:]:
        if direction == 0:
            if abs(v - ext) >= thr:
                direction, ext = (1 if v > ext else -1), v
        elif direction == 1:
            if v > ext:
                ext = v
            elif ext - v >= thr:
                turns, direction, ext = turns + 1, -1, v
        else:
            if v < ext:
                ext = v
            elif v - ext >= thr:
                turns, direction, ext = turns + 1, 1, v
    return turns


# ------------------------------------------------------------------ check 4
def pdp():
    import stuff_plus.train_stuff as T
    rng = np.random.default_rng(SEED)
    B = pickle.load(open(os.path.join(ROOT, 'stuff_plus', 'stuff_models.pkl'), 'rb'))
    T.check_bundle_fresh(B)
    print('bundle', B.get('version'), 'trained through', B.get('trained_through'))
    D = pickle.load(open(os.path.join(DATA, 'all_pitches_rs_cache.pkl'), 'rb'))
    ep = {(p.get('Pitcher'), p.get('PTeam')) for p in D if p.get('Pitch Type') == 'EP'}
    pitches = [p for p in D if p.get('_source') == 'MLB'
               and (p.get('Pitcher'), p.get('PTeam')) not in ep]
    del D
    gc.collect()
    sheet = pd.DataFrame({'pitcher': [p.get('Pitcher') for p in pitches],
                          'pitch_type': [p.get('Pitch Type') for p in pitches],
                          'sheet': [fnum(p.get('Stuff+')) for p in pitches]})
    df = T.build_df(pitches)
    del pitches
    gc.collect()
    df = T.fill_arm_prior(df, B['arm_prior'])
    df = df[df['arm_angle'].notna()].reset_index(drop=True)
    X = T.design(df).reindex(columns=B['features'], fill_value=0)
    league = B['league']

    # guard: the frame must reproduce the shipped grades before a curve is read
    fold_of = {p: k for k, ps in enumerate(B['fold_pitchers']) for p in ps}
    pf = np.array([fold_of.get(p, 0) for p in df['pitcher']])
    raw = np.full(len(X), np.nan)
    for k, mm in enumerate(B['fold_models']):
        m = pf == k
        if m.any():
            raw[m] = -mm.predict(X[m])
    mu = df['pitch_type'].map(lambda t: league.get(t, {}).get('mu', np.nan)).values
    sd = df['pitch_type'].map(lambda t: league.get(t, {}).get('sd', np.nan)).values
    df['atom'] = 100 + 10 * (raw - mu) / sd
    mine = df.groupby(['pitcher', 'pitch_type'])['atom'].agg(['mean', 'size']).reset_index()
    theirs = sheet.dropna().groupby(['pitcher', 'pitch_type'])['sheet'].mean().reset_index()
    cmp_ = mine.merge(theirs, on=['pitcher', 'pitch_type'])
    cmp_ = cmp_[cmp_['size'] >= 100]
    gap = (cmp_['mean'] - cmp_['sheet']).abs()
    print(f'guard: {len(cmp_)} pitcher-type units of 100+; mean |this frame - sheet column| '
          f'{gap.mean():.3f} points, p99 {gap.quantile(.99):.3f}, max {gap.max():.3f}')
    if gap.mean() > 0.5:
        sys.exit('ABORT: the frame does not reproduce the shipped grades; do not read the curves')

    model = B['model']
    feats = [f for f in B['features']]
    cont = [f for f in feats if f not in ('platoon_same', 'is_lhp')]
    out = {}
    for pt in PDP_TYPES:
        idx = np.flatnonzero(df['pitch_type'].values == pt)
        if len(idx) < PDP_N:
            continue
        pick = rng.choice(idx, PDP_N, replace=False)
        Xs = X.iloc[pick].reset_index(drop=True)
        sdt = league[pt]['sd']
        out[pt] = {}
        for f in cont:
            col = X[f].values[idx]
            col = col[np.isfinite(col)]
            if len(col) < 500:        # masked for this type (a fastball has no gap to itself)
                continue
            grid = np.unique(np.quantile(col, np.linspace(0.02, 0.98, PDP_GRID)))
            if len(grid) < 5:
                continue
            big = pd.concat([Xs] * len(grid), ignore_index=True)
            big[f] = np.repeat(grid, len(Xs))
            pred = -model.predict(big).reshape(len(grid), len(Xs)).mean(1)
            pts = 10 * (pred - pred.mean()) / sdt
            d = np.diff(pts)
            rng_ = pts.max() - pts.min()
            tv = np.abs(d).sum()
            turns = count_turns(pts, TURN_PTS)
            out[pt][f] = {'grid': grid.tolist(), 'pts': pts.tolist(), 'range': float(rng_),
                          'tv': float(tv), 'turns': int(turns)}
        print(f'\n{pt}: sd of the type {sdt:.5f}; curves in Stuff+ points')
        print(f'   {"feature":<11} {"range":>6} {"path":>6} {"path/range":>10} {"turns":>5}')
        for f, r in sorted(out[pt].items(), key=lambda kv: -kv[1]['range']):
            ratio = r['tv'] / r['range'] if r['range'] > 0 else float('nan')
            print(f'   {f:<11} {r["range"]:6.2f} {r["tv"]:6.2f} {ratio:10.2f} {r["turns"]:5d}')
    with open(os.path.join(OUT, 'pdp.json.tmp'), 'w') as fh:
        json.dump(out, fh)
    os.replace(os.path.join(OUT, 'pdp.json.tmp'), os.path.join(OUT, 'pdp.json'))
    plot()


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = json.load(open(os.path.join(OUT, 'pdp.json')))
    types = [t for t in PDP_TYPES if t in out]
    feats = list(out[types[0]].keys())
    fig, axes = plt.subplots(len(types), len(feats), figsize=(2.3 * len(feats), 1.7 * len(types)),
                             squeeze=False)
    for i, pt in enumerate(types):
        for j, f in enumerate(feats):
            ax = axes[i][j]
            r = out[pt].get(f)
            if r:
                ax.plot(r['grid'], r['pts'], color='#0072B2', lw=1.3)
                ax.axhline(0, color='#999999', lw=0.5)
            ax.tick_params(labelsize=5)
            if i == 0:
                ax.set_title(f, fontsize=8)
            if j == 0:
                ax.set_ylabel(pt, fontsize=9)
    fig.suptitle('Stuff+ v20 full model: partial dependence, Stuff+ points of the type '
                 '(2nd to 98th percentile of each feature)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path = os.path.join(OUT, 'pdp_curves.png')
    fig.savefig(path, dpi=110)
    print('wrote', path)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'extract': extract, 'c123': c123, 'pdp': pdp, 'plot': plot}.get(
        cmd, lambda: sys.exit(__doc__))()

"""stuff_location_pattern.py - why does Stuff+ change with pitch location on some types?

Found 2026-11-29 (stuff_stock_checks.py, check 2): inside one pitcher, a
sweeper high in the zone reads about 2 points above a low one, and the
curveball and cutter show the same kind of pattern. Stuff+ has no location
input, so the pattern must enter through a feature that moves with location.

Three reads, all inside (pitcher, pitch type, batter hand), 2026 MLB pitches,
shipped fold models (the frame must reproduce the sheet column first):

  1  ATTRIBUTION. Score each pitch again with only ONE feature family left at
     its own value and every other feature at the group mean. The location
     pattern that stays is the part that family carries.
       VAA   vaa, vaa_diff        MOVE  ivb, hb, ivb_diff, hb_diff
       VELO  velocity, velo_diff  SPIN  spin_rate
       REL   extension, arm_angle, rel_x, cross, cross_abs
  2  MECHANICS. Slope of each feature on plate height inside the group.
     The nVAA feature has the league slope of VAA on height removed, so its
     slope must be about 0 if that slope is right inside a pitcher.
  3  OUTCOMES. Is the high-minus-low grade gap matched by a high-minus-low
     gap in the model's own target at a FIXED location? Slope of the
     pitcher-positive target on the raw stuff value, inside the group, then
     inside the group and the zone cell. About 1 means the grade is
     calibrated; the second read removes the value of the location itself.

Zone bands use a nominal zone (1.5 to 3.5 ft): the frame holds no per-batter
zone. That is a convention and the vertical thirds are coarse.

Usage (repo root, alone on this machine):
  PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/stuff_location_pattern.py
Writes data/_stuff_stock_checks/location_pattern.json.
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
import stuff_plus.train_stuff as T                       # noqa: E402

DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(DATA, '_stuff_stock_checks')
TYPES = ['ST', 'CU', 'FC', 'SL', 'FF', 'SI', 'CH']
MIN_GROUP = 50
BOOT_B = 1000
SEED = 0
ZLO, ZHI = 1.5, 3.5
FAMILIES = {
    'VAA': ['vaa', 'vaa_diff'],
    'MOVE': ['ivb', 'hb', 'ivb_diff', 'hb_diff'],
    'IVB only': ['ivb', 'ivb_diff'],
    'HB only': ['hb', 'hb_diff'],
    'VELO': ['velocity', 'velo_diff'],
    'SPIN': ['spin_rate'],
    'REL': ['extension', 'arm_angle', 'rel_x', 'cross', 'cross_abs'],
}
G3 = ['pitcher', 'pitch_type', 'bats']


def fold_raw(X, pitchers, B):
    fold_of = {p: k for k, ps in enumerate(B['fold_pitchers']) for p in ps}
    pf = np.array([fold_of.get(p, 0) for p in pitchers])
    raw = np.full(len(X), np.nan)
    for k, mm in enumerate(B['fold_models']):
        m = pf == k
        if m.any():
            raw[m] = -mm.predict(X[m])
    return raw


def boot_ratio(num, den, codes, npit, rng):
    """SE of sum(num) / sum(den) over a pitcher bootstrap."""
    a = np.bincount(codes, num, npit)
    b = np.bincount(codes, den, npit)
    out = np.empty(BOOT_B)
    for i in range(BOOT_B):
        w = np.bincount(rng.integers(0, npit, npit), minlength=npit)
        out[i] = (w @ a) / (w @ b)
    return out.std()


def hilo(r, hi, lo, codes, npit, rng):
    """Mean of r on high pitches minus mean on low pitches, pitcher bootstrap SE."""
    sh, nh = np.bincount(codes, r * hi, npit), np.bincount(codes, hi.astype(float), npit)
    sl, nl = np.bincount(codes, r * lo, npit), np.bincount(codes, lo.astype(float), npit)
    est = sh.sum() / nh.sum() - sl.sum() / nl.sum()
    out = np.empty(BOOT_B)
    for i in range(BOOT_B):
        w = np.bincount(rng.integers(0, npit, npit), minlength=npit)
        out[i] = (w @ sh) / (w @ nh) - (w @ sl) / (w @ nl)
    return est, out.std()


def main():
    rng = np.random.default_rng(SEED)
    B = pickle.load(open(os.path.join(ROOT, 'stuff_plus', 'stuff_models.pkl'), 'rb'))
    T.check_bundle_fresh(B)
    D = pickle.load(open(os.path.join(DATA, 'all_pitches_rs_cache.pkl'), 'rb'))
    ep = {(p.get('Pitcher'), p.get('PTeam')) for p in D if p.get('Pitch Type') == 'EP'}
    pitches = [p for p in D if p.get('_source') == 'MLB'
               and (p.get('Pitcher'), p.get('PTeam')) not in ep]
    del D
    gc.collect()
    sheet = {p.get('PitchID'): p.get('Stuff+') for p in pitches}
    df = T.build_df(pitches)
    del pitches
    gc.collect()
    df = T.fill_arm_prior(df, B['arm_prior'])
    df = df[df['arm_angle'].notna()].reset_index(drop=True)
    feats = B['features']
    X = T.design(df).reindex(columns=feats, fill_value=0)
    league = B['league']
    df['raw'] = fold_raw(X, df['pitcher'].values, B)
    df['sd_t'] = df['pitch_type'].map(lambda t: league.get(t, {}).get('sd', np.nan))
    df['mu_t'] = df['pitch_type'].map(lambda t: league.get(t, {}).get('mu', np.nan))
    df['atom'] = 100 + 10 * (df['raw'] - df['mu_t']) / df['sd_t']
    sh = pd.to_numeric(df['pid'].map(sheet), errors='coerce')
    ok = sh.notna() & df['atom'].notna()
    gap = (np.floor(df.loc[ok, 'atom'] + 0.5) - sh[ok]).abs()
    print(f'guard: {int(ok.sum())} pitches; this frame equals the sheet atom on '
          f'{(gap == 0).mean():.2%}, within 1 point on {(gap <= 1).mean():.2%}')
    if (gap <= 1).mean() < 0.98:
        sys.exit('ABORT: the frame does not reproduce the shipped atoms')

    df['bats'] = np.where(df['platoon_same'] == 1, df['throws'],
                          np.where(df['throws'] == 'R', 'L', 'R'))
    keep = (df['pitch_type'].isin(TYPES) & np.isfinite(df['plate_z'].astype(float))
            & np.isfinite(df['plate_x'].astype(float)) & df['atom'].notna())
    df, X = df[keep].reset_index(drop=True), X[keep.values].reset_index(drop=True)
    sz = df.groupby(G3)['atom'].transform('size')
    keep = (sz >= MIN_GROUP).values
    df, X = df[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    gid = df.groupby(G3, sort=False).ngroup().values
    print(f'pitches {len(df)}; groups {gid.max() + 1}; pitchers {df["pitcher"].nunique()}')

    def dm(v):
        v = np.asarray(v, float)
        s = pd.Series(v).groupby(gid).transform('mean').values
        return v - s

    # group-mean design (NaN stays NaN: a masked feature has no value to restore)
    Xm = X.copy()
    cont = [f for f in feats if f not in ('platoon_same', 'is_lhp')]
    for f in cont:
        Xm[f] = X[f].groupby(gid).transform('mean').values
    pts = {'ALL': dm(df['atom'].values)}
    base = fold_raw(Xm, df['pitcher'].values, B)
    pts['NONE'] = dm(10 * base / df['sd_t'].values)
    for fam, cols in FAMILIES.items():
        Xf = Xm.copy()
        for c in cols:
            Xf[c] = X[c].values
        pts[fam] = dm(10 * fold_raw(Xf, df['pitcher'].values, B) / df['sd_t'].values)
        del Xf
        gc.collect()

    pz = df['plate_z'].values.astype(float)
    zn = (pz - ZLO) / (ZHI - ZLO)
    hi, lo = zn > 2 / 3, zn < 1 / 3
    xin = np.where(df['bats'] == 'L', df['plate_x'].astype(float), -df['plate_x'].astype(float))
    arm = np.where(df['throws'] == 'R', -df['plate_x'].astype(float), df['plate_x'].astype(float))
    res = {}
    for pt in TYPES:
        m = (df['pitch_type'] == pt).values
        codes, _ = pd.factorize(df.loc[m, 'pitcher'].values)
        npit = codes.max() + 1
        print(f'\n===== {pt}: {int(m.sum())} pitches, {npit} pitchers =====')
        r = {'n': int(m.sum())}
        print('  1 ATTRIBUTION: high third minus low third of the nominal zone, Stuff+ points')
        r['hilo'] = {}
        for k in ['ALL'] + list(FAMILIES) + ['NONE']:
            e, s = hilo(pts[k][m], hi[m], lo[m], codes, npit, rng)
            print(f'     {k:<9} {e:6.2f}  (SE {s:.2f})')
            r['hilo'][k] = [float(e), float(s)]
        # horizontal: glove side minus arm side
        gs, as_ = arm[m] < -0.28, arm[m] > 0.28
        print('    glove side minus arm side (0.28 ft from the centre), Stuff+ points')
        r['side'] = {}
        for k in ['ALL'] + list(FAMILIES):
            e, s = hilo(pts[k][m], gs, as_, codes, npit, rng)
            print(f'     {k:<9} {e:6.2f}  (SE {s:.2f})')
            r['side'][k] = [float(e), float(s)]
        dxa = dm(arm)[m]
        print('    change of the feature for 1 ft more toward the arm side, inside the group')
        r['side_slopes'] = {}
        for f in ['hb', 'ivb', 'velocity', 'rel_x', 'arm_angle', 'extension']:
            v = df[f].values.astype(float)
            fin = np.isfinite(v)
            g = pd.Series(np.where(fin, v, np.nan)).groupby(gid).transform('mean').values
            d = np.where(fin, v - g, 0.0)[m]
            w = fin[m].astype(float)
            num, den = d * dxa * w, dxa * dxa * w
            print(f'     {f:<10} {num.sum() / den.sum():8.3f}  (SE {boot_ratio(num, den, codes, npit, rng):.3f})')
            r['side_slopes'][f] = float(num.sum() / den.sum())

        print('  2 MECHANICS: change of the feature for 1 ft more plate height, inside the group')
        dz = dm(pz)[m]
        r['slopes'] = {}
        for f in ['vaa', 'vaa_raw', 'ivb', 'hb', 'velocity', 'spin_rate', 'extension', 'rel_z']:
            v = df[f].values.astype(float)
            fin = np.isfinite(v)
            if fin[m].sum() < 500:
                continue
            vv = np.where(fin, v, 0.0)
            # demean on finite rows only
            g = pd.Series(np.where(fin, v, np.nan)).groupby(gid).transform('mean').values
            d = np.where(fin, v - g, 0.0)[m]
            w = fin[m].astype(float)
            num, den = d * dz * w, dz * dz * w
            b = num.sum() / den.sum()
            se = boot_ratio(num, den, codes, npit, rng)
            print(f'     {f:<10} {b:8.3f}  (SE {se:.3f})')
            r['slopes'][f] = [float(b), float(se)]

        print('  3 OUTCOMES: slope of the target (pitcher side) on the raw stuff value')
        y = -df['target_xrv'].values.astype(float)
        fin = np.isfinite(y) & m
        sub = df.loc[fin, G3].copy()
        sub['y'], sub['s'] = y[fin], df.loc[fin, 'raw'].values
        sub['cell'] = (np.clip(np.floor(zn[fin] * 3), -1, 3).astype(int).astype(str) + '|'
                       + np.clip(np.floor((xin[fin] + 0.83) / 0.553), -1, 3).astype(int).astype(str))
        c2, _ = pd.factorize(sub['pitcher'].values)
        n2 = c2.max() + 1
        r['calib'] = {}
        for name, keys in (('inside the group', G3), ('inside the group and zone cell', G3 + ['cell'])):
            g = sub.groupby(keys, sort=False)
            dy = (sub['y'] - g['y'].transform('mean')).values
            ds = (sub['s'] - g['s'].transform('mean')).values
            b = (dy * ds).sum() / (ds * ds).sum()
            se = boot_ratio(dy * ds, ds * ds, c2, n2, rng)
            print(f'     {name:<32} {b:6.2f}  (SE {se:.2f})   n {len(sub)}')
            r['calib'][name] = [float(b), float(se)]
        # the direct read: does the target, at a fixed horizontal band, follow the grade gap?
        res[pt] = r
    tmp = os.path.join(OUT, 'location_pattern.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, os.path.join(OUT, 'location_pattern.json'))


if __name__ == '__main__':
    main()

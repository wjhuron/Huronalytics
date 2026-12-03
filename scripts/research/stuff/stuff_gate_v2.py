#!/usr/bin/env python3
"""stuff_gate_v2.py — Stuff+ replicate gate, version 2 (2026-08-23,
repaired 2026-09-02).

Why a v2. The v1 gate (stuff_pertype_loso_gate.py) had three problems:
  1. It applied the nVAA transform on the pitch dicts and then build_df
     applied the frozen NVAA_SLOPES again, so every variant (SHIPPED
     included) was scored on a DOUBLE-adjusted VAA once v12 shipped.
  2. Its adoption objective (fut_r) is a first-half -> second-half split
     within the held-out season. Non-stationary traits inflate it for every
     config, and it never asks the question Stuff+ exists for: does the
     grade carry to NEXT season?
  3. It had no standard error. v13 shipped on a +0.004 mean delta with a
     placebo spread of the same size.

Protocol. Seasons 2021-2026. A replicate is a PAIR (Y, Y+1), Y in
2021..2025. The model is fit on every season EXCEPT Y and Y+1 (so the
next-season target is never a training label), predicts Y, and is scored:

  pitch_r   r(pred, -target) over Y pitches
  fut_r     pitcher mean pred, first half of Y -> mean -target, second half
  unit_r    same at (pitcher, pitch_type)
  rel       split-half reliability of the pitcher-unit score within Y
  nxt_r     pitcher mean pred over Y (>=MIN_NXT pitches) -> mean -target
            over Y+1 (>=MIN_NXT pitches)            <- THE adoption objective
  nxt_unit_r  same at (pitcher, pitch_type) (>=MIN_NXT_U each season)
  nxt_rv_r  pitcher mean pred over Y -> mean actual RV (rv_raw, luck
            included) over Y+1. Secondary: the outcome the public models
            validate on.
  nxt_wh_r  nxt_r WITHIN pitcher hand (2026-09-17): grade and target are
            demeaned within hand before the correlation. nxt_r pools the
            hands, so a feature that only moves one hand's LEVEL wins it
            without ranking anyone better (THROWS: pooled +0.040 z 4.9,
            within-hand -0.001). A ranking gain shows on both; a level
            shift shows on nxt_r alone. Computed in the summary from the
            cached aggregates, so it needs no refit and covers old runs.
  nxt_wr_r  nxt_r WITHIN pitcher ROLE (2026-09-23), the same construction
            with role in place of hand. Role is the Y+1 (target-season)
            starter share: share of appearances (pitcher, date) with >=
            ROLE_SP_PITCHES pitches; >= ROLE_SP_SHARE starter, <=
            ROLE_RP_SHARE reliever, else swingman. Relievers grade higher
            AND post better next-season targets, so the pooled nxt_r credits
            the SP/RP level gap: SHIPPED s0 pooled .406 vs within role .339
            (5/5 pairs, stuff_sweeper_role.py). A feature that only moves the
            reliever LEVEL wins nxt_r and not nxt_wr_r.

2026-09-02 repairs (see the audit in memory/project_stuff_gate_v2_2026_08):
  * TWO grades are scored for every metric. "raw" = the pitcher's mean of
    the pooled xRV prediction (what the gate scored on 08-23). "rend" = the
    RENDERED unit: per-pitch atom int(round(100 + 10*(raw - mu_t)/sd_t))
    with (mu_t, sd_t) the mean and SD of (pitcher, pitch_type) unit means
    with >= ANCHOR_MIN pitches within season Y (train_stuff._standardize;
    ANCHOR_BORROW KN->CH/FS, SV->SL), pitcher grade = pitch-weighted mean of
    atoms. Metric keys carry a _rend suffix. Deviation from production: the
    unit is (pitcher, pitch_type), not (pitcher, team, pitch_type).
  * height is CLIPPED to T.HEIGHT_CLIP by default (v14.1); 'height_raw' is
    the unclipped candidate. Missing heights impute to T.HEIGHT_LEAGUE_MEAN
    as production does (the 08-23 gate left them NaN).
  * Seed variance: the summary estimates the per-pair seed SD of d_nxt
    from every reference config with >= 2 seeds paired with SHIPPED, and
    adds seed_sd^2 / m_seeds in quadrature to the bootstrap SE.
  * The 2025->2026 pair scores a PARTIAL 2026 target, and 2026 is a
    TRAINING season for the other four pairs. Every summary line flags it
    and the pooled result is reported with and without it.
  * Frames are float32 (8 GB machine); the design matrix is built without
    copying the season frame.
  * Spec keys 'frames' (season override, e.g. {"2025": "2025H"} for the
    harmonized 2025 frame built by `build-harm`), 'identity' (K pitcher-
    grouped folds: each fold's Y pitchers are removed from every training
    season before the fit that scores them) and 'subsample_rows' (random
    row fraction of the training pool, the sample-size control for
    identity), 'seeds' (per-variant seed list).

SHIPPED tracks T.BASE_FEATS / T.TUNED / T.HEIGHT_CLIP / T.VD_MASK_TYPES at
run time. After a config change, move data/_gate_v2/agg_SHIPPED_* aside
and delete the SHIPPED block of results.json, or the cached baseline is
the previous version.

Per-pitcher aggregates are cached per (variant, pair, seed), so the summary
computes a PAIRED pitcher-bootstrap SE on every delta vs SHIPPED without a
refit, and new variants never refit SHIPPED.

VAA is handled ONCE, post hoc from vaa_raw, with slopes fit on the training
seasons of each pair. Variant key 'vaa': 'raw' skips the adjustment; 'within' fits
the slopes inside (pitcher, pitch type), see fit_vaa_slopes.

Spec (JSON, --spec):
  {
    "DEPTH5":    {"params": {"max_depth": 5}},
    "NOCLIP":    {"replace": {"height": "height_raw"}},
    "ACCEL_ADD": {"add": ["acc_v", "acc_h", "acc_v_diff", "acc_h_diff"]},
    "VD_NOMASK": {"mask": {"velo_diff": []}},
    "NOKIN":     {"drop": ["kin_eff__ff"]},
    "HARMONIZE": {"frames": {"2025": "2025H"}},
    "IDENTITY":  {"identity": 5},
    "RAW_VAA":   {"vaa": "raw"},
    "ANCHOR_ANY": {"anchor": "any"},     # most-thrown of FF/SI/FC
    "LOCADJ":    {"label": "loc_adj"}    # train on target_xrv - l_loc (2026-09-08)
  }
  keys: add, drop, replace, mask {feat: [types]}, add_typed {feat: [types]},
        params, vaa, anchor ('true' default | 'any'), frames, identity,
        subsample_rows, seeds, label ('loc_adj')

Usage:
  python3 scripts/research/stuff/stuff_gate_v2.py build
  python3 scripts/research/stuff/stuff_gate_v2.py build-loc   # 2026-09-08: frames with the location term (moves v14 frames/aggs to pre_0908_v14/)
  python3 scripts/research/stuff/stuff_gate_v2.py build-harm
  python3 scripts/research/stuff/stuff_gate_v2.py run --spec spec.json [--pairs 2021,2024] [--seeds 0,1] [--names A,B]
  python3 scripts/research/stuff/stuff_gate_v2.py summary [--names A,B]
  python3 scripts/research/stuff/stuff_gate_v2.py needmore [--names A,B]
"""
import argparse
import gc
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import stuff_plus.train_stuff as T                      # noqa: E402
from pipeline import locplus as LOC                     # noqa: E402
from pipeline.utils import get_count                    # noqa: E402
from pipeline.neutral_move import raw_metric           # noqa: E402

SEASONS = (2021, 2022, 2023, 2024, 2025, 2026)
PAIRS = [(y, y + 1) for y in (2021, 2022, 2023, 2024, 2025)]
PARTIAL_Y = None          # 2026 complete since 2026-10-30 (was 2025: the (2025, 2026) pair targeted a partial season)
# FanGraphs Guts per season (scripts/builders/build_historical_training_set.py
# GUTS, copied because that module's imports are stale post-reorg)
GUTS = {2021: (0.314, 1.209), 2022: (0.310, 1.259),
        2023: (0.318, 1.204), 2024: (0.310, 1.242),
        2025: (T.PRIOR_LG_WOBA, T.PRIOR_WOBA_SCALE)}
CACHE = os.path.join(ROOT, 'data', '_gate_v2')
RESULTS = os.path.join(CACHE, 'results.json')
BASE = list(T.BASE_FEATS)
MIN_HALF_P, MIN_HALF_U = 200, 100
MIN_NXT, MIN_NXT_U = 300, 150
SLOPE_MIN = 2000
ANCHOR_MIN = T.QUAL_N          # 50: unit pitches to enter the (mu, sd) pool
K_SCALE = T.K_SCALE            # 10 points per anchor SD
BOOT_B = 2000
SEED_REFS = ('SHIPPED', 'DEPTH5', 'LOCADJ')   # configs whose extra seeds estimate seed SD
NEEDMORE_Z = 1.5               # |mean d| < NEEDMORE_Z * combined SE -> 2 more seeds

KEEP = ['pitcher', 'team', 'throws', 'date', 'pitch_type', 'platoon_same',
        'target_xrv', 'rv_raw', 'velocity', 'ivb', 'hb', 'spin_rate',
        'extension', 'arm_angle', 'rel_x', 'rel_z', 'cross', 'cross_abs',
        'kin_eff', 'kin_eff__ff', 'vaa_raw', 'plate_x', 'plate_z', 'ax_sin',
        'ax_cos', 'spin_eff', 'axis_dev', 'axis_dev_abs', 'haa_meas',
        'kin_dev', 'kin_cd', 'l_loc']
F64 = ('target_xrv', 'rv_raw', 'l_loc')     # kept at full precision
# grades scored on every metric: (name, grade column, Y+1 target column).
# 't' is the raw luck-neutral target (the adoption objective), 'tadj' the
# location-adjusted one (secondary, 2026-09-08).
GRADES = (('raw', 's', 't'), ('rend', 's_r', 't'),
          ('adj', 's', 'tadj'), ('adj_rend', 's_r', 'tadj'))
GRADE_KEY = {'raw': 'nxt_r', 'rend': 'nxt_r_rend',
             'adj': 'nxt_adj_r', 'adj_rend': 'nxt_adj_r_rend'}
# within-hand twins of raw / rend (grade column), target 't'
WH_GRADES = (('wh', 's'), ('wh_rend', 's_r'))
# within-role twins (2026-09-23). The cutoffs are CONVENTIONS, not measured:
# the pooled-vs-within gap read the same at 35 and 60 pitches.
WR_GRADES = (('wr', 's'), ('wr_rend', 's_r'))
ROLE_SP_PITCHES = 45
ROLE_SP_SHARE, ROLE_RP_SHARE = 0.7, 0.3


def pear(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float('nan')
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ── build: one cached frame per season, VAA raw ──────────────────────────
def season_path(y):
    return os.path.join(CACHE, f'season_{y}.pkl')


def load_2026():
    allp = pickle.load(open(os.path.join(ROOT, 'data',
                                         'all_pitches_rs_cache.pkl'), 'rb'))
    ep = {(p.get('Pitcher'), p.get('PTeam')) for p in allp
          if p.get('Pitch Type') == 'EP'}
    p26 = [p for p in allp if p.get('_source') == 'MLB'
           and (p.get('Pitcher'), p.get('PTeam')) not in ep]
    del allp
    n = T.apply_kin_sidecar(p26)
    if n < 0:
        sys.exit('kinematics sidecar missing; aborting (fail closed)')
    dates = sorted(p.get('Game Date') for p in p26 if p.get('Game Date'))
    print(f'  2026: {len(p26)} MLB pitches through {dates[-1]}, sidecar '
          f'filled {n}')
    return p26


# ── location term (2026-09-08) ───────────────────────────────────────────
# Tom Kim's Berkson claim (memory/project_stuff_location_leak_probe_2026_09):
# the label carries location value, and survival selects slow arms with good
# locations, so E[target | physics] absorbs E[location value | physics].
# l_loc = locplus.score_pitch on the season's OWN surfaces (the xRVOE
# location term, same Guts as the season's target), centred within
# (group, bats, throws, count) so the count and platoon levels stay in the
# label and only the location deviation leaves. Spec key 'label': 'loc_adj'
# trains on target_xrv - l_loc; the adoption objective (nxt_r on the RAW
# Y+1 target) is unchanged, and nxt_adj_r scores the same grade against the
# adjusted Y+1 target as a secondary.
#
# 2021-2024: the training pickle is the Statcast cache's rows in order
# (velocity re-verified, raise on mismatch). 2025: greedy per-(date,
# pitcher) fingerprint on velocity + plate coordinates, the join
# build_2025_training_set used. 2026: the cache dicts carry everything.
# Savant description -> sheet vocabulary, copied from
# scrapers/backfill_supplement.SAVANT_TO_SHEET_DESCRIPTION (that module
# has network side effects at import). An unmapped code leaves the row
# unscorable, so it can neither shape the surfaces nor take a term.
SAVANT_DESC = {
    'ball': 'Ball', 'blocked_ball': 'Ball', 'called_strike': 'Called Strike',
    'swinging_strike': 'Swinging Strike',
    'swinging_strike_blocked': 'Swinging Strike', 'foul': 'Foul',
    'foul_tip': 'Swinging Strike', 'bunt_foul_tip': 'Swinging Strike',
    'foul_bunt': 'Foul Bunt', 'missed_bunt': 'Missed Bunt',
    'hit_into_play': 'In Play', 'hit_by_pitch': 'Hit By Pitch',
    'pitchout': 'Pitchout',
}
LOC_PRE_DIR = os.path.join(CACHE, 'pre_0908_v14')


def _col(df, name):
    """Plain float64 array with NaN: the caches carry pandas nullable
    dtypes, and pd.NA in a boolean test raises."""
    return pd.to_numeric(df[name], errors='coerce').to_numpy(dtype='float64', na_value=np.nan)


def _str(v):
    return v if isinstance(v, str) else None


def _fl(v):
    """Guarded float for pandas NA / None / ''."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def cache_path(y):
    return os.path.join(ROOT, 'data', f'_statcast{y}_cache.pkl')


def load_cache(y):
    """The Statcast cache of season y, numbered 0..n-1. The stored frame REPEATS its row
    labels (a concat of chunks: about 5,000 distinct labels for 712,000 rows), so every join
    below, which works by label, must read it through here. Until 2026-12-03 the location
    term (l_loc) and the sidecar counts of 2021-2025 were joined on the raw labels and were
    scrambled (the 2023 frame held 4,691 distinct l_loc values for 714,004 pitches)."""
    return pickle.load(open(cache_path(y), 'rb')).reset_index(drop=True)


def _unique_labels(df, who):
    if not df.index.is_unique:
        sys.exit(f'{who}: the cache frame repeats row labels; read it with load_cache(y) '
                 '(stuff_gate_v2), which numbers the rows. Nothing joined.')


def _loc_dicts_from_cache(df, y):
    """One Loc+-shaped dict per cache row, PitchID '{y}_c{row index}'.
    The index must be unique (load_cache), or two pitches share a PitchID.
    RunExp is NEGATED: Statcast is offense-perspective, the sheets (and the
    training pickles) are pitcher-perspective."""
    cols = ['pitch_type', 'stand', 'p_throws', 'plate_x', 'plate_z', 'sz_top',
            'sz_bot', 'balls', 'strikes', 'description', 'delta_run_exp',
            'estimated_woba_using_speedangle', 'events', 'bb_type']
    _unique_labels(df, '_loc_dicts_from_cache')
    out = []
    for r in df[cols].itertuples(index=True):
        b, s = _fl(r.balls), _fl(r.strikes)
        cnt = (f'{int(b)}-{int(s)}' if b is not None and s is not None
               and 0 <= b <= 3 and 0 <= s <= 2 else None)
        re = _fl(r.delta_run_exp)
        out.append({
            'PitchID': f'{y}_c{r.Index}',
            'Pitch Type': _str(r.pitch_type),
            'Bats': _str(r.stand), 'Throws': _str(r.p_throws),
            'PlateX': _fl(r.plate_x), 'PlateZ': _fl(r.plate_z),
            'SzTop': _fl(r.sz_top), 'SzBot': _fl(r.sz_bot),
            'Count': cnt, 'Description': SAVANT_DESC.get(_str(r.description)),
            'RunExp': (None if re is None else -re),
            'xwOBA': _fl(r.estimated_woba_using_speedangle),
            'Event': ('Intent Walk' if _str(r.events) == 'intent_walk' else None),
            'BBType': _str(r.bb_type),
            '_source': 'MLB',
        })
    return out


def _loc_terms(dicts, guts):
    """PitchID -> l_loc (batter-positive, same currency as the target).
    Surfaces from the eligible baseline; every scorable pitch scored;
    centred within (group, bats, throws, count)."""
    baseline = [p for p in dicts if LOC.is_eligible_baseline(p)]
    S = LOC.build_surfaces(baseline, guts[0], guts[1])
    recs = []
    for p in dicts:
        if not LOC._is_scorable(p):
            continue
        v = LOC.score_pitch(p, S)
        if v is None:
            continue
        recs.append((p['PitchID'], v, LOC.group_of(p), p['Bats'],
                     p['Throws'], get_count(p)))
    L = pd.DataFrame(recs, columns=['pid', 'exprv', 'grp', 'bats', 'thr', 'count'])
    L['l_loc'] = L['exprv'] - L.groupby(['grp', 'bats', 'thr', 'count'])['exprv'].transform('mean')
    print(f'    Loc+ surfaces on {len(baseline)} baseline pitches; '
          f'{len(L)} scored; l_loc SD {L["l_loc"].std() * 100:.2f} runs/100',
          flush=True)
    return dict(zip(L['pid'], L['l_loc']))


def _rows_ordered(pk, df, y):
    """2021-2024: cache rows with game_pk, in order == pickle rows. Velocity
    re-verified on every row; a mismatch aborts (fail closed)."""
    _unique_labels(df, '_rows_ordered')
    sub = df[df['game_pk'].notna()]
    if len(sub) != len(pk):
        sys.exit(f'{y}: cache rows {len(sub)} != pickle rows {len(pk)}')
    vel = _col(sub, 'release_speed')
    bad = 0
    for i, p in enumerate(pk):
        # The training pickles hold the NEUTRAL velocity under the plain key since Stuff+ v20
        # (2026-11-21); the Statcast cache holds the tracked one. Compare tracked with tracked.
        v = T.sf(raw_metric(p, 'Velocity'))
        if v is not None and np.isfinite(vel[i]) and abs(v - vel[i]) > 1e-9:
            bad += 1
    if bad:
        sys.exit(f'{y}: {bad} zip-join velocity mismatches; the pickle is '
                 f'not the cache in order')
    return list(sub.index)


def _rows_fingerprint(pk, df):
    """2025: greedy per-(date, pitcher) match on velocity (<= 0.25 mph) and
    plate coordinates (weighted distance < 0.5), one cache row per pickle
    row. Returns the cache row index or None per pickle row."""
    _unique_labels(df, '_rows_fingerprint')
    dates = df['game_date'].astype(str).str.slice(0, 10).values
    names = [_str(v) for v in df['player_name'].values]
    vel = _col(df, 'release_speed')
    px = _col(df, 'plate_x')
    pz = _col(df, 'plate_z')
    idx = df.index.values
    pub = {}
    for k in range(len(df)):
        pub.setdefault((dates[k], names[k]), []).append(k)
    groups = {}
    for i, p in enumerate(pk):
        groups.setdefault((str(p.get('Game Date'))[:10], p.get('Pitcher')), []).append(i)
    rows = [None] * len(pk)
    matched = unmatched = 0
    for key, idxs in groups.items():
        cands = pub.get(key, [])
        used = set()
        for i in idxs:
            p = pk[i]
            v = T.sf(raw_metric(p, 'Velocity'))     # tracked: the Statcast cache holds no neutral value
            x, z = T.sf(p.get('PlateX')), T.sf(p.get('PlateZ'))
            if v is None:
                unmatched += 1
                continue
            best, best_d = None, 1e9
            for k in cands:
                if k in used or not np.isfinite(vel[k]) or abs(vel[k] - v) > 0.25:
                    continue
                d = abs(vel[k] - v) * 2.0
                if x is not None and np.isfinite(px[k]):
                    d += abs(px[k] - x)
                if z is not None and np.isfinite(pz[k]):
                    d += abs(pz[k] - z)
                if d < best_d:
                    best_d, best = d, k
            if best is None or best_d > 0.5:
                unmatched += 1
                continue
            used.add(best)
            rows[i] = int(idx[best])
            matched += 1
    print(f'    2025 fingerprint join: {matched} matched, {unmatched} unmatched '
          f'({matched / max(matched + unmatched, 1):.1%})', flush=True)
    return rows


def loc_map_for_season(y, pk, guts):
    """PitchID -> l_loc for the pitches about to enter build_df. 2021-2025
    pickles carry no PitchID, so each row gets '{y}_{i}' here and the term
    comes from the matched cache row."""
    t0 = time.time()
    if y == 2026:
        out = _loc_terms(pk, guts)
    else:
        df = load_cache(y)
        rows = _rows_fingerprint(pk, df) if y == 2025 else _rows_ordered(pk, df, y)
        terms = _loc_terms(_loc_dicts_from_cache(df, y), guts)
        del df
        gc.collect()
        out = {}
        for i, (p, j) in enumerate(zip(pk, rows)):
            pid = f'{y}_{i}'
            p['PitchID'] = pid
            if j is not None:
                v = terms.get(f'{y}_c{j}')
                if v is not None:
                    out[pid] = v
        del terms
    print(f'    {y}: location term for {len(out)} of {len(pk)} pitches '
          f'[{time.time() - t0:.0f}s]', flush=True)
    return out


def _frame_from_pitches(pk, guts, y, lloc=None):
    saved = T.NVAA_SLOPES
    T.NVAA_SLOPES = {}            # raw VAA in the cache; adjusted per pair
    lg, sc = T.LG_WOBA, T.WOBA_SCALE
    T.LG_WOBA, T.WOBA_SCALE = guts
    try:
        d = T.build_df(pk)
    finally:
        T.LG_WOBA, T.WOBA_SCALE = lg, sc
        T.NVAA_SLOPES = saved
    d = d[d['target_xrv'].notna()].reset_index(drop=True)
    if lloc is not None:
        d['l_loc'] = d['pid'].map(lloc).astype(float)
        print(f'  {y}: location term on {d["l_loc"].notna().mean():.1%} of '
              f'target rows', flush=True)
    else:
        d['l_loc'] = np.nan
    d = d[[c for c in KEEP if c in d.columns]].copy()
    for c in d.columns:
        if c not in ('pitcher', 'team', 'throws', 'date', 'pitch_type'):
            d[c] = pd.to_numeric(d[c], errors='coerce')
    d['season'] = y
    return d


def build(with_loc=False):
    os.makedirs(CACHE, exist_ok=True)
    for y in SEASONS:
        if os.path.exists(season_path(y)):
            print(f'  {y}: cached')
            continue
        t0 = time.time()
        if y == 2026:
            pk = load_2026()
            guts = (T.LG_WOBA, T.WOBA_SCALE)
        else:
            path = T.HIST_PKL.format(year=y) if y != 2025 else T.PRIOR_PKL
            pk = pickle.load(open(path, 'rb'))
            guts = GUTS[y]
        lloc = loc_map_for_season(y, pk, guts) if with_loc else None
        d = _frame_from_pitches(pk, guts, y, lloc)
        del pk, lloc
        gc.collect()
        d.to_pickle(season_path(y))
        print(f'  {y}: {len(d)} rows, {time.time()-t0:.0f}s', flush=True)
        del d
        gc.collect()


def build_loc():
    """Move the v14-era frames and aggregates aside (no location term, fit
    on v14 features), then rebuild every season frame with l_loc. Nothing
    is deleted; the old record lives in LOC_PRE_DIR."""
    os.makedirs(LOC_PRE_DIR, exist_ok=True)
    moved = 0
    for fn in sorted(os.listdir(CACHE)):
        if not (fn.startswith('season_') or fn.startswith('agg_')
                or fn == 'results.json'):
            continue
        src = os.path.join(CACHE, fn)
        if fn.startswith('season_'):
            try:
                if 'l_loc' in pd.read_pickle(src).columns:
                    continue          # already a location-term frame
            except (OSError, pickle.UnpicklingError, ValueError, EOFError) as e:
                print(f'  {fn}: unreadable ({e}); moving aside')
        os.replace(src, os.path.join(LOC_PRE_DIR, fn))
        moved += 1
    print(f'  moved {moved} v14-era files to {LOC_PRE_DIR}', flush=True)
    build(with_loc=True)


def build_harm():
    """season_2025H.pkl: the 2025 pickle with T._harmonize_tags applied
    against the 2026 MLB pitches, exactly as a production retrain does."""
    out = season_path('2025H')
    if os.path.exists(out):
        print('  2025H: cached')
        return
    t0 = time.time()
    p26 = load_2026()
    p25 = pickle.load(open(T.PRIOR_PKL, 'rb'))
    tags_before = pd.Series([p.get('Pitch Type') for p in p25]).value_counts()
    T._harmonize_tags(p25, p26)
    del p26
    gc.collect()
    tags_after = pd.Series([p.get('Pitch Type') for p in p25]).value_counts()
    print('  2025 tag counts before -> after:')
    for t in sorted(set(tags_before.index) | set(tags_after.index)):
        b, a = int(tags_before.get(t, 0)), int(tags_after.get(t, 0))
        if b != a:
            print(f'    {t}: {b} -> {a} ({a - b:+d})')
    d = _frame_from_pitches(p25, GUTS[2025], 2025)
    del p25
    gc.collect()
    d.to_pickle(out)
    print(f'  2025H: {len(d)} rows, {time.time()-t0:.0f}s', flush=True)


FRONT_PLANE = {str(y) for y in range(2021, 2026)}   # plate_z as stored: front of the plate (2026 is midpoint)


def load_frame(key, plane='mid'):
    """The season frame. plate_z of 2021-2025 is moved from the front of the plate to the midpoint at
    load (Stuff+ v21, train_stuff.prior_to_midpoint); the stored pickles stay as built. plane='front'
    returns them as stored, for the scripts that measured the plane itself."""
    d = pd.read_pickle(season_path(key))
    if plane == 'mid' and str(key)[:4] in FRONT_PLANE:
        d['plate_z'] = (d['plate_z'].astype('float64') + T.PLANE_DY_FT
                        * np.tan(np.radians(d['vaa_raw'].astype('float64')))).astype('float32')
    for c in d.columns:
        if d[c].dtype == np.float64 and c not in F64:
            d[c] = d[c].astype('float32')
    return d


# ── per-pair preparation: VAA, anchors, derived candidates ───────────────
def fit_vaa_slopes(dfs, within=False):
    """Slope of raw VAA on plate height per pitch type. within=True (spec 'vaa': 'within',
    2026-11-29) removes the (pitcher, pitch type) mean of both inside each season frame
    first, so the slope holds no between-pitcher part. The reference height stays the
    pooled mean in both cases."""
    cols = ['pitch_type', 'vaa_raw', 'plate_z'] + (['pitcher'] if within else [])
    parts = []
    for d in dfs:
        q = d[cols].dropna()
        q = q.assign(z0=q['plate_z'].astype(float), zd=q['plate_z'].astype(float),
                     vd=q['vaa_raw'].astype(float))
        if within:
            g = q.groupby(['pitcher', 'pitch_type'], sort=False, observed=True)
            q['zd'] = q['zd'] - g['zd'].transform('mean')
            q['vd'] = q['vd'] - g['vd'].transform('mean')
        parts.append(q[['pitch_type', 'z0', 'zd', 'vd']])
    pool = pd.concat(parts, ignore_index=True)
    out = {}
    for pt, sub in pool.groupby('pitch_type', observed=True):
        if len(sub) >= SLOPE_MIN:
            z = sub.zd.values
            v = sub.vd.values
            slope = float(np.cov(z, v)[0, 1] / np.var(z))
            out[pt] = (slope, float(sub.z0.values.mean()))
    return out


def primary_type(d, anchor='true'):
    """Per (pitcher, throws): the reference fastball type, production rule."""
    fb = d[d['pitch_type'].isin(T.FB_TYPES)]
    cnt = fb.groupby(['pitcher', 'throws', 'pitch_type']).size()
    out = {}
    for (pit, thr), g in cnt.groupby(level=[0, 1]):
        by = {pt: n for (_, _, pt), n in g.items()}
        if anchor == 'true':
            if pit in T.FC_ANCHOR_PITCHERS and 'FC' in by:
                cand = {'FC': by['FC']}
            else:
                cand = {pt: n for pt, n in by.items() if pt in ('FF', 'SI')} or by
        else:
            cand = by
        out[(pit, thr)] = max(cand, key=cand.get)
    return out


def prepare(d, slopes, anchor='true'):
    """Adds vaa, vaa_diff, velo_diff(+raw), ivb_diff, hb_diff, and the
    derived candidate features. Reference means are per season frame, as
    production builds them."""
    d = d.copy()
    # VAA: adjusted once, from raw
    adj = np.zeros(len(d))
    if slopes:
        for pt, (sl, zbar) in slopes.items():
            m = (d['pitch_type'] == pt).values
            adj[m] = sl * (d.loc[m, 'plate_z'].values - zbar)
    adj = np.where(np.isfinite(adj), adj, 0.0)
    d['vaa'] = (d['vaa_raw'] - adj).astype('float32')
    # 2026-09-05 handedness battery: pitcher hand as a feature. With
    # platoon_same already in the design, this identifies all four matchup
    # cells (bats = platoon_same XOR throws).
    d['is_lhp'] = (d['throws'] == 'L').astype('float32')
    # 2026-11-02 usage battery: this pitch type's share of the pitcher's pitches
    # in this frame's season. A choice the pitcher makes, not pitch physics.
    _n_pt = d.groupby(['pitcher', 'pitch_type'])['pitch_type'].transform('size')
    _n_p = d.groupby('pitcher')['pitch_type'].transform('size')
    d['use_share'] = (_n_pt / _n_p).astype('float32')
    # acceleration-equivalent movement (derived; priors carry no ax/az).
    # break = 0.5*a*t^2  ->  a ~ 2*break/t^2, t from release to plate at
    # release speed. Units: in/s^2 (scale irrelevant to a tree).
    dist = (60.5 - d['extension']) - 17.0 / 12.0
    tof = dist / (d['velocity'] * 1.46667)
    d['acc_v'] = 2.0 * d['ivb'] / tof ** 2
    d['acc_h'] = 2.0 * d['hb'] / tof ** 2
    # movement direction vs the arm plane (Pitch Profiler "difference from
    # arm angle"). Movement angle from horizontal in the hand-normalized
    # frame; sign of hb fixed so that arm-side run is positive (measured on
    # FF in this frame; see build log). arm_dev = mov_angle - arm_angle.
    mov = np.degrees(np.arctan2(d['ivb'], d['hb'] * ARM_SIDE_SIGN))
    d['arm_dev'] = mov - d['arm_angle']
    d['arm_dev_abs'] = d['arm_dev'].abs()
    # height (v14): stature in inches. Missing -> frozen league mean, as
    # production does (train_stuff.build_df); logged.
    d['height_raw'] = d['pitcher'].map(height_map()).astype('float32')
    miss = d['height_raw'].isna()
    if miss.any():
        print(f'    height impute: {int(miss.sum())} pitches from '
              f'{d.loc[miss, "pitcher"].nunique()} pitchers -> '
              f'{T.HEIGHT_LEAGUE_MEAN}')
        d['height_raw'] = d['height_raw'].fillna(T.HEIGHT_LEAGUE_MEAN)
    # v14.1: the shipped feature is the CLIPPED stature (the Schultz sweeper
    # lesson: above 80in the pool is ~3 pitchers). Pool percentiles
    # (pitch-weighted): p1=70, p99=80.
    d['height'] = d['height_raw'].clip(*T.HEIGHT_CLIP)
    d['height_w79'] = d['height_raw'].clip(70, 79)
    d['rel_z_rel'] = d['rel_z'] * 12.0 - d['height_raw']   # release height vs stature
    # release consistency: SD of release point within (pitcher, type) and
    # (pitcher) over the season frame
    g = d.groupby(['pitcher', 'throws', 'pitch_type'])
    d['rel_sd_x'] = g['rel_x'].transform('std')
    d['rel_sd_z'] = g['rel_z'].transform('std')
    ga = d.groupby(['pitcher', 'throws'])
    d['rel_sd_all'] = np.sqrt(ga['rel_x'].transform('var')
                              + ga['rel_z'].transform('var'))
    # fastball reference and differentials
    prim = primary_type(d, anchor)
    key = list(zip(d['pitcher'], d['throws']))
    d['_prim'] = [prim.get(k) for k in key]
    is_ref = (d['pitch_type'] == d['_prim']).values
    ref = d[is_ref].groupby(['pitcher', 'throws'])[
        ['velocity', 'ivb', 'hb', 'vaa', 'acc_v', 'acc_h']].mean()
    ref.columns = ['r_v', 'r_iv', 'r_hb', 'r_vaa', 'r_av', 'r_ah']
    d = d.join(ref, on=['pitcher', 'throws'])
    d['velo_diff_raw'] = d['velocity'] - d['r_v']
    d['velo_diff'] = d['velo_diff_raw'].where(
        ~d['pitch_type'].isin(T.VD_MASK_TYPES))
    d['ivb_diff'] = d['ivb'] - d['r_iv']
    d['hb_diff'] = d['hb'] - d['r_hb']
    # 2026-09-24: production's pre-v17 MIXED diffs (adjusted pitch minus a
    # RAW fastball reference) = the consistent diff + the per-pitcher offset
    # adj(ref) - raw(ref) from stuff_fbref_currency.py. Variant FBREF_RAW.
    off = fbref_offsets().get(str(int(d['season'].iloc[0])), {}) if len(d) else {}
    if off:
        k = d['pitcher'].astype(str) + '|' + d['throws'].astype(str)
        oi = k.map({kk: v[0] for kk, v in off.items()})
        oh = k.map({kk: v[1] for kk, v in off.items()})
        miss = oi.isna() & d['ivb_diff'].notna()
        if miss.any():
            print(f'    fbref offset missing for {int(miss.sum())} pitches '
                  f'({d.loc[miss, "pitcher"].nunique()} pitchers): rawref diff left NaN')
        d['ivb_diff_rawref'] = d['ivb_diff'] + oi
        d['hb_diff_rawref'] = d['hb_diff'] + oh
    d['vaa_diff'] = d['vaa'] - d['r_vaa']
    d['acc_v_diff'] = d['acc_v'] - d['r_av']
    d['acc_h_diff'] = d['acc_h'] - d['r_ah']
    d = d.drop(columns=['_prim', 'r_v', 'r_iv', 'r_hb', 'r_vaa',
                        'r_av', 'r_ah'])
    for c in d.columns:
        if d[c].dtype == np.float64 and c not in F64:
            d[c] = d[c].astype('float32')
    return d


ARM_SIDE_SIGN = 1.0
_HEIGHT = None
_FBREF = None


def fbref_offsets():
    """{season: {"pitcher|throws": [off_ivb, off_hb]}} from
    stuff_fbref_currency.py; empty when the file is absent."""
    global _FBREF
    if _FBREF is None:
        path = os.path.join(CACHE, 'fbref_offsets.json')
        _FBREF = json.load(open(path)) if os.path.exists(path) else {}
    return _FBREF


def height_map():
    """pitcher name -> height (inches), from data/_gate_v2/pitcher_height.json
    (rebuilt 2026-09-02 by gate_v2_height_map.py: Statcast ids 2021-25 +
    mlb_id_cache + pitcher_heights.json, heights from the shipped asset and
    the MLB Stats API). Ambiguous names (6) take the mean."""
    global _HEIGHT
    if _HEIGHT is None:
        j = json.load(open(os.path.join(CACHE, 'pitcher_height.json')))
        H = {int(k): v for k, v in j['height_in'].items()}
        _HEIGHT = {}
        for n, ids in j['name_to_ids'].items():
            hs = [H[i] for i in ids if i in H]
            if hs:
                _HEIGHT[n] = float(np.mean(hs))
    return _HEIGHT


def set_arm_side_sign(dfs):
    """hb is hand-normalized (hb_raw * s). Decide which sign is arm side
    from the FF mean, so arm_dev is defined the same on every season."""
    global ARM_SIDE_SIGN
    m = np.mean([d.loc[d['pitch_type'] == 'FF', 'hb'].mean() for d in dfs])
    ARM_SIDE_SIGN = 1.0 if m > 0 else -1.0
    print(f'  FF mean hb (hand-normalized) {m:+.2f} -> arm-side sign '
          f'{ARM_SIDE_SIGN:+.0f}')


def variant_feats(spec):
    feats = list(BASE)
    for old, new in (spec.get('replace') or {}).items():
        feats[feats.index(old)] = new
    for f in (spec.get('drop') or []):
        feats.remove(f)
    for f in (spec.get('add') or []):
        if f not in feats:
            feats.append(f)
    for f, types in (spec.get('add_typed') or {}).items():
        feats.append(f'{f}__{"".join(types)}')
    return feats


def design(d, spec, feats):
    """Design matrix for one prepared frame, without copying the frame."""
    cols = {}
    typed = {f'{f}__{"".join(types)}': (f, types)
             for f, types in (spec.get('add_typed') or {}).items()}
    mask = spec.get('mask') or {}
    for f in feats:
        if f in typed:
            src, types = typed[f]
            v = np.where(d['pitch_type'].isin(set(types)), d[src], np.nan)
        elif f == 'velo_diff' and 'velo_diff' in mask:
            v = d['velo_diff_raw'].values
        else:
            v = d[f].values
        cols[f] = np.asarray(v, dtype='float32')
    X = pd.DataFrame(cols)
    for f, types in mask.items():
        if f in X.columns:
            X.loc[d['pitch_type'].isin(set(types)).values, f] = np.nan
    X['platoon_same'] = d['platoon_same'].values
    # v18 (2026-11-18): pitcher hand is part of the SHIPPED design, appended beside
    # platoon_same exactly as train_stuff.design() does (same column order). A spec that
    # still lists is_lhp under 'add' keeps its column where 'add' put it.
    if 'is_lhp' not in X.columns:
        X['is_lhp'] = d['is_lhp'].values.astype('float32')
    return X


DESIGN_TAIL = ['platoon_same', 'is_lhp']     # what design() appends to the spec's features


def check_baseline(results):
    """Stop when the cached SHIPPED record was built on another design. The gate reuses
    any agg_SHIPPED_* that exists, so a design change (v18 added is_lhp) would pair every
    new arm against a baseline of the OLD model with nothing wrong on screen."""
    want = variant_feats({}) + DESIGN_TAIL
    for y, seeds in (results.get('SHIPPED') or {}).items():
        for s, met in seeds.items():
            have = met.get('design_cols')
            if have != want:
                sys.exit('cached SHIPPED aggregates were built on another design '
                         f'(pair {y} seed {s}: {"no design record" if have is None else have[-3:]}; '
                         f'the gate now builds {want[-3:]}). Move agg_*.pkl and results.json '
                         'aside into a dated folder under data/_gate_v2/ (build_loc() shows the '
                         'pattern), then run SHIPPED again.')


# ── rendered-unit grade ──────────────────────────────────────────────────
def anchors_for(dY):
    """(mu, sd) per pitch type from (pitcher, pitch_type) unit means with
    >= ANCHOR_MIN pitches in season Y, train_stuff._standardize rules."""
    a = dY.groupby(['pitcher', 'pitch_type'])['stuff'].agg(
        rawmean='mean', n='size').reset_index()
    out = {}
    for pt, sub in a.groupby('pitch_type'):
        q = sub[sub['n'] >= ANCHOR_MIN]
        base = q if len(q) >= 5 else sub
        if pt in T.ANCHOR_BORROW:
            donor = a[a['pitch_type'].isin(T.ANCHOR_BORROW[pt])]
            dq = donor[donor['n'] >= ANCHOR_MIN]
            base = dq if len(dq) >= 5 else donor
        out[pt] = (float(base['rawmean'].mean()), float(base['rawmean'].std()),
                   int(len(q)))
    return out


def atoms(dY, anc):
    mu = dY['pitch_type'].map({k: v[0] for k, v in anc.items()}).astype(float)
    sd = dY['pitch_type'].map({k: v[1] for k, v in anc.items()}).astype(float)
    z = (dY['stuff'].astype(float) - mu) / sd
    at = np.rint(100.0 + K_SCALE * z)
    return np.where(np.isfinite(at) & (sd > 0), at, np.nan)


# ── metrics ──────────────────────────────────────────────────────────────
def half_index(d):
    order = {x: i for i, x in enumerate(sorted(d['date'].dropna().unique()))}
    return (d['date'].map(order).fillna(0).astype(int) % 2).values


def aggregates(dY, dY1):
    """Per-pitcher and per-unit aggregates for Y and Y+1 (cached). 's' is
    the raw pooled-prediction mean, 's_r' the rendered-atom mean."""
    half = half_index(dY)
    anc = anchors_for(dY)
    dY = dY.assign(_h=half, _neg=-dY['target_xrv'], atom=atoms(dY, anc))
    dY1 = dY1.assign(_neg=-dY1['target_xrv'], _rv=-dY1['rv_raw'],  # pitcher-positive
                     _negadj=-(dY1['target_xrv'] - dY1['l_loc']))
    # within-Y halves
    gp = dY.groupby(['pitcher', '_h']).agg(s=('stuff', 'mean'),
                                            s_r=('atom', 'mean'),
                                            t=('_neg', 'mean'),
                                            n=('stuff', 'size')).unstack('_h')
    gu = dY.groupby(['pitcher', 'pitch_type', '_h']).agg(
        s=('stuff', 'mean'), s_r=('atom', 'mean'), t=('_neg', 'mean'),
        n=('stuff', 'size')).unstack('_h')
    # season Y -> Y+1
    py = dY.groupby('pitcher').agg(s=('stuff', 'mean'), s_r=('atom', 'mean'),
                                   n=('stuff', 'size'))
    py1 = dY1.groupby('pitcher').agg(t=('_neg', 'mean'), rv=('_rv', 'mean'),
                                     tadj=('_negadj', 'mean'),
                                     n=('_neg', 'size'))
    uy = dY.groupby(['pitcher', 'pitch_type']).agg(s=('stuff', 'mean'),
                                                   s_r=('atom', 'mean'),
                                                   n=('stuff', 'size'))
    uy1 = dY1.groupby(['pitcher', 'pitch_type']).agg(t=('_neg', 'mean'),
                                                     n=('_neg', 'size'))
    return dict(pitch=(dY['stuff'].values.astype('float32'),
                       dY['_neg'].values.astype('float32')),
                gp=gp, gu=gu, py=py, py1=py1, uy=uy, uy1=uy1, anchors=anc)


def metrics_from(agg):
    s, t = agg['pitch']
    out = dict(pitch_r=pear(s, t))
    gp, gu = agg['gp'], agg['gu']
    m = (gp[('n', 0)] >= MIN_HALF_P) & (gp[('n', 1)] >= MIN_HALF_P)
    out['fut_r'] = pear(gp.loc[m, ('s', 0)], gp.loc[m, ('t', 1)])
    out['fut_r_rend'] = pear(gp.loc[m, ('s_r', 0)], gp.loc[m, ('t', 1)])
    out['n_fut'] = int(m.sum())
    m = (gu[('n', 0)] >= MIN_HALF_U) & (gu[('n', 1)] >= MIN_HALF_U)
    out['unit_r'] = pear(gu.loc[m, ('s', 0)], gu.loc[m, ('t', 1)])
    out['rel'] = pear(gu.loc[m, ('s', 0)], gu.loc[m, ('s', 1)])
    j = nxt_table(agg)
    out['nxt_r'] = pear(j['s'], j['t'])
    out['nxt_r_rend'] = pear(j['s_r'], j['t'])
    out['nxt_rv_r'] = pear(j['s'], j['rv'])
    out['nxt_rv_r_rend'] = pear(j['s_r'], j['rv'])
    out['nxt_adj_r'] = pear(j['s'], j['tadj'])
    out['nxt_adj_r_rend'] = pear(j['s_r'], j['tadj'])
    out['n_nxt'] = int(len(j))
    ju = agg['uy'].join(agg['uy1'], lsuffix='_y', rsuffix='_y1', how='inner')
    ju = ju[(ju['n_y'] >= MIN_NXT_U) & (ju['n_y1'] >= MIN_NXT_U)]
    out['nxt_unit_r'] = pear(ju['s'], ju['t'])
    out['nxt_unit_r_rend'] = pear(ju['s_r'], ju['t'])
    out['n_nxt_unit'] = int(len(ju))
    out['anchors'] = {k: {'mu': v[0], 'sd': v[1], 'nqual': v[2]}
                      for k, v in agg['anchors'].items()}
    return out


def nxt_table(agg):
    j = agg['py'].join(agg['py1'], lsuffix='_y', rsuffix='_y1', how='inner')
    j = j[(j['n_y'] >= MIN_NXT) & (j['n_y1'] >= MIN_NXT)]
    return j[['s', 's_r', 't', 'rv', 'tadj']]


# ── run ──────────────────────────────────────────────────────────────────
def agg_path(name, Y, seed):
    return os.path.join(CACHE, f'agg_{name}_{Y}_s{seed}.pkl')


def fit_predict(Xtr, ytr, XY, spec, seed):
    params = T._params_for(Xtr)
    params.update(spec.get('params') or {})
    params['monotone_constraints'] = tuple(
        -1 if c == T.MONO_FEAT else 0 for c in Xtr.columns)
    params['random_state'] = seed
    m = xgb.XGBRegressor(**params)
    m.fit(Xtr, ytr)
    out = m.predict(XY)
    del m
    return out


def run(spec_path, pairs, seeds, names_only=None):
    with open(spec_path) as f:
        variants = json.load(f)
    if names_only:
        variants = {k: v for k, v in variants.items() if k in names_only}
    results = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    check_baseline(results)
    frames = {y: load_frame(y) for y in SEASONS}
    set_arm_side_sign(list(frames.values()))
    names = (['SHIPPED'] if 'SHIPPED' not in variants else []) + list(variants)
    for Y, Y1 in pairs:
        train_years = [y for y in SEASONS if y not in (Y, Y1)]
        todo = [(n, s) for n in names
                for s in (variants.get(n, {}).get('seeds') or seeds)
                if not os.path.exists(agg_path(n, Y, s))]
        if not todo:
            print(f'=== pair {Y}->{Y1}: all cached')
            continue
        print(f'\n=== pair {Y}->{Y1} (train {train_years})'
              + ('  [PARTIAL Y+1]' if Y == PARTIAL_Y else '') + ' ===',
              flush=True)
        # group by preparation key so one prepared set lives at a time
        def vkey(spec):
            return (spec.get('vaa', 'nvaa'), spec.get('anchor', 'true'),
                    tuple(sorted((spec.get('frames') or {}).items())))
        groups = {}
        for name, seed in todo:
            groups.setdefault(vkey(variants.get(name, {})), []).append((name, seed))
        for vk, items in groups.items():
            over = dict(vk[2])
            fr = {y: (load_frame(over[str(y)]) if str(y) in over else frames[y])
                  for y in train_years + [Y, Y1]}
            if vk[0] not in ('nvaa', 'within', 'raw'):
                sys.exit(f'unknown vaa variant {vk[0]!r}')
            slopes = (fit_vaa_slopes([fr[y] for y in train_years], within=(vk[0] == 'within'))
                      if vk[0] in ('nvaa', 'within') else {})
            if vk[0] == 'within':
                print('    within-pitcher VAA slopes: '
                      + ' '.join(f'{k} {v[0]:.3f}' for k, v in sorted(slopes.items())), flush=True)
            P = {y: prepare(fr[y], slopes, vk[1]) for y in train_years + [Y, Y1]}
            del fr
            gc.collect()
            for name, seed in items:
                spec = variants.get(name, {})
                t0 = time.time()
                feats = variant_feats(spec)
                Xtr = pd.concat([design(P[y], spec, feats) for y in train_years],
                                ignore_index=True)
                label = spec.get('label')
                if label == 'loc_adj':
                    ys, n_unadj = [], 0
                    for y in train_years:
                        ll = P[y]['l_loc'].values.astype(float)
                        miss = ~np.isfinite(ll)
                        n_unadj += int(miss.sum())
                        ys.append(P[y]['target_xrv'].values - np.where(miss, 0.0, ll))
                    ytr = np.concatenate(ys)
                    print(f'    label loc_adj: {n_unadj} of {len(ytr)} training '
                          f'rows carry no location term (left unadjusted)',
                          flush=True)
                elif label:
                    sys.exit(f'unknown label variant {label!r}')
                else:
                    ytr = np.concatenate([P[y]['target_xrv'].values for y in train_years])
                ptr = np.concatenate([P[y]['pitcher'].values for y in train_years])
                dY = P[Y]
                XY = design(dY, spec, feats)
                rng = np.random.default_rng(1000 + seed)
                if spec.get('identity'):
                    # pitcher-grouped folds: a fold's Y pitchers leave every
                    # training season before the fit that scores them
                    K = int(spec['identity'])
                    pits = np.array(sorted(dY['pitcher'].unique()))
                    fold_of = dict(zip(pits, rng.permutation(len(pits)) % K))
                    fy = dY['pitcher'].map(fold_of).values
                    ftr = np.array([fold_of.get(p, -1) for p in ptr])
                    pred = np.full(len(dY), np.nan, dtype='float32')
                    for k in range(K):
                        keep = ftr != k
                        pred[fy == k] = fit_predict(Xtr[keep], ytr[keep],
                                                    XY[fy == k], spec, seed)
                        print(f'    fold {k}: train {int(keep.sum())} rows, '
                              f'{int((fy == k).sum())} scored '
                              f'[{time.time()-t0:.0f}s]', flush=True)
                    n_train = int(len(Xtr))
                elif spec.get('subsample_rows'):
                    keep = rng.random(len(Xtr)) < float(spec['subsample_rows'])
                    pred = fit_predict(Xtr[keep], ytr[keep], XY, spec, seed)
                    n_train = int(keep.sum())
                else:
                    pred = fit_predict(Xtr, ytr, XY, spec, seed)
                    n_train = int(len(Xtr))
                dY = dY.assign(stuff=-pred)
                agg = aggregates(dY, P[Y1])
                met = metrics_from(agg)
                met['n_train'] = n_train
                met['feats'] = feats
                met['design_cols'] = list(Xtr.columns)
                met['partial_target'] = (Y == PARTIAL_Y)
                pd.to_pickle(agg, agg_path(name, Y, seed))
                results.setdefault(name, {}).setdefault(str(Y), {})[str(seed)] = met
                tmp = RESULTS + '.tmp'
                with open(tmp, 'w') as f:
                    json.dump(results, f, indent=1)
                os.replace(tmp, RESULTS)
                print(f'  {name:<12} s{seed} pitch {met["pitch_r"]:.4f} '
                      f'fut {met["fut_r"]:.4f} rel {met["rel"]:.4f} | '
                      f'nxt raw {met["nxt_r"]:.4f} rend {met["nxt_r_rend"]:.4f} '
                      f'(n={met["n_nxt"]}) nxt_u {met["nxt_unit_r"]:.4f}/'
                      f'{met["nxt_unit_r_rend"]:.4f} nxt_rv {met["nxt_rv_r"]:.4f}/'
                      f'{met["nxt_rv_r_rend"]:.4f}'
                      + ('  [PARTIAL Y+1]' if Y == PARTIAL_Y else '')
                      + f' [{time.time()-t0:.0f}s]', flush=True)
                del Xtr, XY, dY, agg, ytr, ptr, pred
                gc.collect()
            del P
            gc.collect()


# ── within-hand decomposition (2026-09-17) ───────────────────────────────
_HAND = None


def hand_map():
    """season -> {pitcher: 'R' | 'L'}, cached in data/_gate_v2/
    pitcher_hand.json and built from the season frames on first use. A name
    with two hands inside one season takes the hand of most pitches and is
    counted out loud (none as of 2026-09-17)."""
    global _HAND
    if _HAND is None:
        fn = os.path.join(CACHE, 'pitcher_hand.json')
        if not os.path.exists(fn):
            out = {}
            for y in SEASONS:
                d = pd.read_pickle(season_path(y))[['pitcher', 'throws']]
                c = d.groupby(['pitcher', 'throws']).size().unstack(fill_value=0)
                amb = int((c.gt(0).sum(1) > 1).sum())
                if amb:
                    print(f'  hand_map {y}: {amb} names with two hands -> majority hand',
                          flush=True)
                out[str(y)] = c.idxmax(1).to_dict()
                del d
                gc.collect()
            tmp = fn + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(out, f)
            os.replace(tmp, fn)
        _HAND = {int(y): m for y, m in json.load(open(fn)).items()}
    return _HAND


def hand_codes(index, Y):
    """0 = RHP, 1 = LHP for a pitcher index of season Y. A pitcher the map
    does not know is an error, not a default hand."""
    hm = hand_map()[int(Y)]
    miss = [p for p in index if p not in hm]
    if miss:
        raise SystemExit(f'hand_map {Y}: {len(miss)} pitchers without a hand, e.g. '
                         f'{miss[:3]}; delete data/_gate_v2/pitcher_hand.json to rebuild')
    return np.array([1 if hm[p] == 'L' else 0 for p in index])


def _demean_by(x, h, groups=(0, 1)):
    """x, h: (B, m). Subtract the row-wise mean of each group."""
    out = x.copy()
    for g in groups:
        m = (h == g)
        cnt = np.maximum(m.sum(1, keepdims=True), 1)
        out -= m * ((x * m).sum(1, keepdims=True) / cnt)
    return out


def _r_rows(x, y):
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))


def _r_masked(x, y, m):
    """Row-wise r over the entries where m is True (x, y, m: (B, n))."""
    cnt = np.maximum(m.sum(1, keepdims=True), 1)
    x = (x - (x * m).sum(1, keepdims=True) / cnt) * m
    y = (y - (y * m).sum(1, keepdims=True) / cnt) * m
    return (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))


def wh_r(s, t, h):
    """Within-hand r: both series demeaned within hand, one correlation."""
    s, t, h = (np.asarray(v, float)[None, :] for v in (s, t, h))
    return float(_r_rows(_demean_by(s, h), _demean_by(t, h))[0])


def wh_delta(a, b, Y, B=BOOT_B, seed=0, boot=True):
    """a, b: nxt tables of one pair. Within-hand delta r (a minus b) for the
    raw and rendered grade, the same delta inside each hand, and (boot) the
    paired pitcher-bootstrap SE with the hand demeaning redone inside every
    resample."""
    j = a.join(b, lsuffix='_a', rsuffix='_b', how='inner')
    h = hand_codes(j.index, Y)
    t = j['t_a'].values.astype(float)
    out = {'n_R': int((h == 0).sum()), 'n_L': int((h == 1).sum())}
    if boot:
        idx = np.random.default_rng(seed).integers(0, len(j), size=(B, len(j)))
        hb, tb = h[idx], _demean_by(t[idx], h[idx])
    for g, col in WH_GRADES:
        if f'{col}_a' not in j or f'{col}_b' not in j:
            continue            # 2026-08-23 aggregates carry no rendered grade
        sa, sb = j[f'{col}_a'].values.astype(float), j[f'{col}_b'].values.astype(float)
        out[f'd_{g}'] = wh_r(sa, t, h) - wh_r(sb, t, h)
        for tag, code in (('R', 0), ('L', 1)):
            m = h == code
            out[f'd_{g}_{tag}'] = pear(sa[m], t[m]) - pear(sb[m], t[m])
        if boot:
            d = (_r_rows(_demean_by(sa[idx], hb), tb)
                 - _r_rows(_demean_by(sb[idx], hb), tb))
            out[f'se_boot_{g}'] = float(d.std())
            for tag, code in (('R', 0), ('L', 1)):
                m = hb == code
                d = _r_masked(sa[idx], t[idx], m) - _r_masked(sb[idx], t[idx], m)
                out[f'se_boot_{g}_{tag}'] = float(d.std())
    return out


# ── within-role decomposition (2026-09-23) ───────────────────────────────
_ROLE = None
ROLE_CODES = {'SP': 0, 'RP': 1, 'SW': 2}


def role_map():
    """season -> {pitcher: 'SP' | 'RP' | 'SW'}, cached in data/_gate_v2/
    pitcher_role.json and built from the season frames on first use (share
    of appearances with >= ROLE_SP_PITCHES pitches; delete the file after a
    frame rebuild or a cutoff change)."""
    global _ROLE
    if _ROLE is None:
        fn = os.path.join(CACHE, 'pitcher_role.json')
        if not os.path.exists(fn):
            out = {}
            for y in SEASONS:
                d = pd.read_pickle(season_path(y))[['pitcher', 'date']]
                app = d.groupby(['pitcher', d['date'].astype(str).str.slice(0, 10)]).size()
                sp = (app >= ROLE_SP_PITCHES).groupby(level=0).mean()
                out[str(y)] = {p: ('SP' if v >= ROLE_SP_SHARE else
                                   'RP' if v <= ROLE_RP_SHARE else 'SW')
                               for p, v in sp.items()}
                del d
                gc.collect()
            tmp = fn + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({'sp_pitches': ROLE_SP_PITCHES, 'sp_share': ROLE_SP_SHARE,
                           'rp_share': ROLE_RP_SHARE, 'roles': out}, f)
            os.replace(tmp, fn)
        j = json.load(open(fn))
        if (j.get('sp_pitches'), j.get('sp_share'), j.get('rp_share')) != (
                ROLE_SP_PITCHES, ROLE_SP_SHARE, ROLE_RP_SHARE):
            raise SystemExit('pitcher_role.json was built with other cutoffs; '
                             'delete data/_gate_v2/pitcher_role.json to rebuild')
        _ROLE = {int(y): m for y, m in j['roles'].items()}
    return _ROLE


def role_codes(index, Y1):
    """0 = SP, 1 = RP, 2 = swingman for a pitcher index, by the role in the
    TARGET season Y1. A pitcher the map does not know is an error."""
    rm = role_map()[int(Y1)]
    miss = [p for p in index if p not in rm]
    if miss:
        raise SystemExit(f'role_map {Y1}: {len(miss)} pitchers without a role, e.g. '
                         f'{miss[:3]}; delete data/_gate_v2/pitcher_role.json to rebuild')
    return np.array([ROLE_CODES[rm[p]] for p in index])


def wr_delta(a, b, Y, B=BOOT_B, seed=0, boot=True):
    """Within-role twin of wh_delta: delta r (a minus b) with grade and
    target demeaned within the Y+1 role, per-role deltas for SP and RP, and
    (boot) the paired pitcher-bootstrap SE with the demeaning redone inside
    every resample."""
    j = a.join(b, lsuffix='_a', rsuffix='_b', how='inner')
    h = role_codes(j.index, int(Y) + 1)
    groups = tuple(ROLE_CODES.values())
    t = j['t_a'].values.astype(float)
    out = {'n_SP': int((h == 0).sum()), 'n_RP': int((h == 1).sum()),
           'n_SW': int((h == 2).sum())}
    if boot:
        idx = np.random.default_rng(seed).integers(0, len(j), size=(B, len(j)))
        hb, tb = h[idx], _demean_by(t[idx], h[idx], groups)
    for g, col in WR_GRADES:
        if f'{col}_a' not in j or f'{col}_b' not in j:
            continue
        sa, sb = j[f'{col}_a'].values.astype(float), j[f'{col}_b'].values.astype(float)
        dm = [_r_rows(_demean_by(v[None, :], h[None, :], groups),
                      _demean_by(t[None, :], h[None, :], groups))[0] for v in (sa, sb)]
        out[f'd_{g}'] = float(dm[0] - dm[1])
        for tag, code in (('SP', 0), ('RP', 1)):
            m = h == code
            out[f'd_{g}_{tag}'] = pear(sa[m], t[m]) - pear(sb[m], t[m])
        if boot:
            d = (_r_rows(_demean_by(sa[idx], hb, groups), tb)
                 - _r_rows(_demean_by(sb[idx], hb, groups), tb))
            out[f'se_boot_{g}'] = float(d.std())
            for tag, code in (('SP', 0), ('RP', 1)):
                m = hb == code
                d = _r_masked(sa[idx], t[idx], m) - _r_masked(sb[idx], t[idx], m)
                out[f'se_boot_{g}_{tag}'] = float(d.std())
    return out


# ── summary with paired pitcher bootstrap + seed variance ────────────────
def boot_delta(a, b, B=BOOT_B, seed=0):
    """a, b: nxt tables (index pitcher, cols s, s_r, t). Paired bootstrap
    over the common pitchers of r(a.s, t) - r(b.s, t), both grades on the
    same resamples."""
    j = a.join(b, lsuffix='_a', rsuffix='_b', how='inner')
    n = len(j)
    rng = np.random.default_rng(seed)

    def r(x, y):
        x = x - x.mean(1, keepdims=True)
        y = y - y.mean(1, keepdims=True)
        return (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
    out = {}
    for g, col, tcol in GRADES:
        jj = j if tcol == 't' else j[np.isfinite(j[f'{tcol}_a'].values.astype(float))]
        m = len(jj)
        t = jj[f'{tcol}_a'].values.astype(float)
        idx = rng.integers(0, m, size=(B, m))
        sa, sb = jj[f'{col}_a'].values.astype(float), jj[f'{col}_b'].values.astype(float)
        d = r(sa[idx], t[idx]) - r(sb[idx], t[idx])
        out[g] = (float(pear(sa, t) - pear(sb, t)), float(d.std()))
    return out, n


def seed_sd(results):
    """Per-pair SD (ddof=1) of the seed-paired delta vs SHIPPED, from every
    SEED_REFS config with >= 2 common seeds. Pooled as the RMS across pairs
    and configs. Returns (pooled {grade: sd}, per-pair detail)."""
    var = {g: [] for g in GRADE_KEY}
    detail = {}
    for name in SEED_REFS:
        if name not in results or name == 'SHIPPED':
            continue
        for Y in results[name]:
            if Y not in results.get('SHIPPED', {}):
                continue
            seeds = sorted(set(results[name][Y]) & set(results['SHIPPED'][Y]))
            if len(seeds) < 2:
                continue
            for g, k in GRADE_KEY.items():
                if any(k not in results[name][Y][s] or k not in results['SHIPPED'][Y][s]
                       for s in seeds):
                    continue
                ds = [results[name][Y][s][k] - results['SHIPPED'][Y][s][k]
                      for s in seeds]
                v = float(np.var(ds, ddof=1))
                var[g].append(v)
                detail.setdefault(name, {}).setdefault(Y, {})[g] = {
                    'sd': float(np.sqrt(v)), 'seeds': seeds, 'd': ds}
    pooled = {g: (float(np.sqrt(np.mean(v))) if v else float('nan'))
              for g, v in var.items()}
    return pooled, detail


def pool(rows, sd_seed, key):
    """rows: per-pair dicts. Pooled mean, bootstrap-only SE, combined SE
    (bootstrap + seed_sd^2/m in quadrature), z, wins."""
    k = len(rows)
    if not k:
        return None
    d = np.array([r[f'd_{key}'] for r in rows])
    se_b = np.array([r[f'se_boot_{key}'] for r in rows])
    m = np.array([r['m_seeds'] for r in rows])
    se_c = np.sqrt(se_b ** 2 + (sd_seed ** 2 if np.isfinite(sd_seed) else 0.0) / m)
    mean = float(d.mean())
    sb = float(np.sqrt((se_b ** 2).sum()) / k)
    sc = float(np.sqrt((se_c ** 2).sum()) / k)
    return {'mean_d': mean, 'se_boot': sb, 'se_comb': sc,
            'z_boot': mean / sb if sb else float('nan'),
            'z_comb': mean / sc if sc else float('nan'),
            'wins': int((d > 0).sum()), 'k': k}


def summarize(names=None, quiet=False):
    results = json.load(open(RESULTS))
    check_baseline(results)
    results = {k: v for k, v in results.items() if not k.startswith('_')}
    variants = [n for n in results if n != 'SHIPPED']
    if names:
        variants = [n for n in variants if n in names]
    sd_pool, sd_detail = seed_sd(results)
    out = {'_seed_sd': {'pooled': sd_pool, 'detail': sd_detail,
                        'refs': list(SEED_REFS)}, 'variants': {}}
    P = print if not quiet else (lambda *a, **k: None)
    P('\nSHIPPED per pair (seed-mean):')
    for Y in sorted(results['SHIPPED']):
        ms = list(results['SHIPPED'][Y].values())
        P(f'  {Y}->{int(Y)+1}: ' + '  '.join(
            f'{k} {np.mean([m[k] for m in ms]):.4f}'
            for k in ('nxt_r', 'nxt_r_rend', 'nxt_adj_r', 'nxt_unit_r', 'nxt_rv_r',
                      'nxt_rv_r_rend', 'fut_r', 'rel'))
          + f'  n_nxt {ms[0]["n_nxt"]}  seeds {len(ms)}'
          + ('  [PARTIAL 2026 target]' if int(Y) == PARTIAL_Y else ''))
    P(f'\nseed SD of d_nxt (per pair, pooled RMS over {list(SEED_REFS)}): '
      + '  '.join(f'{g} {sd_pool[g]:.4f}' for g in GRADE_KEY))
    for name, byY in sd_detail.items():
        for Y, g in byY.items():
            P(f'    {name} {Y}: raw sd {g["raw"]["sd"]:.4f} d={["%+.4f" % x for x in g["raw"]["d"]]}'
              f'  rend sd {g["rend"]["sd"]:.4f} d={["%+.4f" % x for x in g["rend"]["d"]]}')
    all_rows = []
    for name in variants:
        P(f'\n{name}:')
        rows = []
        for Y in sorted(results[name]):
            if Y not in results['SHIPPED']:
                continue
            seeds = sorted(set(results[name][Y]) & set(results['SHIPPED'][Y]))
            if not seeds:
                continue
            dm = {k: float(np.mean([results[name][Y][s][k] - results['SHIPPED'][Y][s][k]
                                    for s in seeds]))
                  for k in ('nxt_r', 'nxt_r_rend', 'nxt_unit_r', 'nxt_unit_r_rend',
                            'nxt_rv_r', 'nxt_rv_r_rend', 'nxt_adj_r', 'nxt_adj_r_rend',
                            'fut_r', 'unit_r', 'pitch_r', 'rel')}
            s0 = seeds[0]
            a = nxt_table(pd.read_pickle(agg_path(name, int(Y), int(s0))))
            b = nxt_table(pd.read_pickle(agg_path('SHIPPED', int(Y), int(s0))))
            bd, n = boot_delta(a, b)
            m = len(seeds)
            row = {'Y': int(Y), 'partial': int(Y) == PARTIAL_Y, 'n': n,
                   'm_seeds': m, 'seeds': seeds,
                   'd_raw': dm['nxt_r'], 'd_rend': dm['nxt_r_rend'],
                   'd_raw_s0': bd['raw'][0], 'd_rend_s0': bd['rend'][0],
                   'se_boot_raw': bd['raw'][1], 'se_boot_rend': bd['rend'][1],
                   'd_adj': dm['nxt_adj_r'], 'd_adj_rend': dm['nxt_adj_r_rend'],
                   'd_adj_s0': bd['adj'][0], 'd_adj_rend_s0': bd['adj_rend'][0],
                   'se_boot_adj': bd['adj'][1], 'se_boot_adj_rend': bd['adj_rend'][1],
                   'd_unit_raw': dm['nxt_unit_r'], 'd_unit_rend': dm['nxt_unit_r_rend'],
                   'd_rv_raw': dm['nxt_rv_r'], 'd_rv_rend': dm['nxt_rv_r_rend'],
                   'd_fut': dm['fut_r'], 'd_rel': dm['rel'], 'd_pitch': dm['pitch_r']}
            for g in GRADE_KEY:
                ssd = sd_pool[g] if np.isfinite(sd_pool[g]) else 0.0
                row[f'se_comb_{g}'] = float(np.sqrt(row[f'se_boot_{g}'] ** 2 + ssd ** 2 / m))
            # within-hand twins, from the cached aggregates of every seed
            wh = wh_delta(a, b, Y)
            per = [wh if s == s0 else
                   wh_delta(nxt_table(pd.read_pickle(agg_path(name, int(Y), int(s)))),
                            nxt_table(pd.read_pickle(agg_path('SHIPPED', int(Y), int(s)))),
                            Y, boot=False) for s in seeds]
            row.update(n_R=wh['n_R'], n_L=wh['n_L'])
            wr = wr_delta(a, b, Y)
            per_r = [wr if s == s0 else
                     wr_delta(nxt_table(pd.read_pickle(agg_path(name, int(Y), int(s)))),
                              nxt_table(pd.read_pickle(agg_path('SHIPPED', int(Y), int(s)))),
                              Y, boot=False) for s in seeds]
            row.update(n_SP=wr['n_SP'], n_RP=wr['n_RP'], n_SW=wr['n_SW'])
            for g, _ in WR_GRADES:
                row[f'd_{g}'] = float(np.mean([w[f'd_{g}'] for w in per_r]))
                row[f'd_{g}_seeds'] = [w[f'd_{g}'] for w in per_r]
                row[f'd_{g}_SP'] = float(np.mean([w[f'd_{g}_SP'] for w in per_r]))
                row[f'd_{g}_RP'] = float(np.mean([w[f'd_{g}_RP'] for w in per_r]))
                row[f'se_boot_{g}'] = wr[f'se_boot_{g}']
                row[f'se_boot_{g}_SP'] = wr[f'se_boot_{g}_SP']
                row[f'se_boot_{g}_RP'] = wr[f'se_boot_{g}_RP']
            for g, _ in WH_GRADES:
                row[f'd_{g}'] = float(np.mean([w[f'd_{g}'] for w in per]))
                row[f'd_{g}_seeds'] = [w[f'd_{g}'] for w in per]
                row[f'd_{g}_R'] = float(np.mean([w[f'd_{g}_R'] for w in per]))
                row[f'd_{g}_L'] = float(np.mean([w[f'd_{g}_L'] for w in per]))
                row[f'se_boot_{g}'] = wh[f'se_boot_{g}']
                row[f'se_boot_{g}_R'] = wh[f'se_boot_{g}_R']
                row[f'se_boot_{g}_L'] = wh[f'se_boot_{g}_L']
            rows.append(row)
            P(f'  {Y}->{int(Y)+1} d_nxt raw {row["d_raw"]:+.4f} (boot {row["se_boot_raw"]:.4f}, '
              f'comb {row["se_comb_raw"]:.4f})  rend {row["d_rend"]:+.4f} '
              f'(boot {row["se_boot_rend"]:.4f}, comb {row["se_comb_rend"]:.4f})  '
              f'n {n} seeds {m} | d_unit {row["d_unit_raw"]:+.4f}/{row["d_unit_rend"]:+.4f}  '
              f'd_rv {row["d_rv_raw"]:+.4f}/{row["d_rv_rend"]:+.4f}  d_fut {row["d_fut"]:+.4f}  '
              f'd_rel {row["d_rel"]:+.4f} | d_adj {row["d_adj"]:+.4f} (boot {row["se_boot_adj"]:.4f})'
              f'/{row["d_adj_rend"]:+.4f}'
              + ('  [PARTIAL 2026 target; 2026 trains the other pairs]'
                 if row['partial'] else ''))
            P(f'           within hand: d_wh raw {row["d_wh"]:+.4f} (boot {row["se_boot_wh"]:.4f}) '
              f'rend {row["d_wh_rend"]:+.4f} (boot {row["se_boot_wh_rend"]:.4f}) | '
              f'RHP {row["d_wh_R"]:+.4f} (boot {row["se_boot_wh_R"]:.4f}, n {row["n_R"]})  '
              f'LHP {row["d_wh_L"]:+.4f} (boot {row["se_boot_wh_L"]:.4f}, n {row["n_L"]})')
            P(f'           within role: d_wr raw {row["d_wr"]:+.4f} (boot {row["se_boot_wr"]:.4f}) '
              f'rend {row["d_wr_rend"]:+.4f} (boot {row["se_boot_wr_rend"]:.4f}) | '
              f'SP {row["d_wr_SP"]:+.4f} (boot {row["se_boot_wr_SP"]:.4f}, n {row["n_SP"]})  '
              f'RP {row["d_wr_RP"]:+.4f} (boot {row["se_boot_wr_RP"]:.4f}, n {row["n_RP"]})  '
              f'SW n {row["n_SW"]}')
        if not rows:
            continue
        rows4 = [r for r in rows if not r['partial']]
        block = {'pairs': rows}
        all_rows.append((name, rows))
        for tag, rs in (('all', rows), ('excl_2025_26', rows4)):
            block[tag] = {g: pool(rs, sd_pool[g], g) for g in GRADE_KEY}
        out['variants'][name] = block
    # seed SD of the within-hand delta, same rule as seed_sd(): RMS over the
    # pairs of every reference config that has >= 2 seeds
    TWINS = WH_GRADES + WR_GRADES
    wh_var = {g: [] for g, _ in TWINS}
    for name, rows in all_rows:
        if name in SEED_REFS:
            for r in rows:
                if r['m_seeds'] >= 2:
                    for g, _ in TWINS:
                        wh_var[g].append(float(np.var(r[f'd_{g}_seeds'], ddof=1)))
    sd_wh = {g: (float(np.sqrt(np.mean(v))) if v else float('nan')) for g, v in wh_var.items()}
    out['_seed_sd']['pooled'].update(sd_wh)
    P('\nseed SD of the within-hand / within-role delta: '
      + '  '.join(f'{g} {sd_wh[g]:.4f}' for g, _ in TWINS)
      + ('' if all(np.isfinite(v) for v in sd_wh.values())
         else '  [no multi-seed reference in this summary: bootstrap SE only]'))
    for name, rows in all_rows:
        block = out['variants'][name]
        rows4 = [r for r in rows if not r['partial']]
        for r in rows:
            for g, _ in TWINS:
                ssd = sd_wh[g] if np.isfinite(sd_wh[g]) else 0.0
                r[f'se_comb_{g}'] = float(np.sqrt(r[f'se_boot_{g}'] ** 2 + ssd ** 2 / r['m_seeds']))
        for tag, rs in (('all', rows), ('excl_2025_26', rows4)):
            for g, _ in TWINS:
                block[tag][g] = pool(rs, sd_wh[g], g)
        P(f'\n{name} pooled:')
        for tag, key in (('ALL 5', 'all'), ('EXCL 2025-26', 'excl_2025_26')):
            first = True
            for g in list(GRADE_KEY) + [w for w, _ in TWINS]:
                pg = block[key][g]
                if not pg:
                    continue
                P(f'  {(tag if first else ""):<12} {g:<8} mean {pg["mean_d"]:+.4f}  '
                  f'se_boot {pg["se_boot"]:.4f} se_comb {pg["se_comb"]:.4f}  '
                  f'z_boot {pg["z_boot"]:+.2f}  z_comb {pg["z_comb"]:+.2f}  '
                  f'wins {pg["wins"]}/{pg["k"]}')
                first = False
    full = json.load(open(RESULTS))
    full['_summary'] = out
    tmp = RESULTS + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(full, f, indent=1)
    os.replace(tmp, RESULTS)
    return out


def needmore(names=None):
    """Variants whose |mean d| < NEEDMORE_Z x combined SE on EITHER grade
    with fewer than 3 seeds (rule 4: they get two more seeds)."""
    out = summarize(names, quiet=True)
    need = []
    for name, b in out['variants'].items():
        m = min(r['m_seeds'] for r in b['pairs'])
        if m >= 3:
            continue
        flag = any(abs(b['all'][g]['mean_d']) < NEEDMORE_Z * b['all'][g]['se_comb']
                   for g in ('raw', 'rend'))
        if flag:
            need.append(name)
    print(','.join(need))
    return need


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'build-loc', 'build-harm', 'run',
                                    'summary', 'needmore'])
    ap.add_argument('--spec')
    ap.add_argument('--pairs', default=None, help='comma list of Y')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--names', default=None)
    a = ap.parse_args()
    names = a.names.split(',') if a.names else None
    if a.cmd == 'build':
        build()
    elif a.cmd == 'build-loc':
        build_loc()
    elif a.cmd == 'build-harm':
        build_harm()
    elif a.cmd == 'run':
        pairs = PAIRS
        if a.pairs:
            ys = {int(x) for x in a.pairs.split(',')}
            pairs = [p for p in PAIRS if p[0] in ys]
        seeds = [int(s) for s in a.seeds.split(',')]
        run(a.spec, pairs, seeds, names)
    elif a.cmd == 'summary':
        summarize(names)
    else:
        needmore(names)


if __name__ == '__main__':
    main()

"""AAA Stuff+ with the TARGET season out of the fit, for the FA-ranking backtest (2026-11-09).

For each target season T in 2024-2026 (and 2027, the live 2026 grade, fit on every season), the gate's Stuff+ model (stuff_gate_v2, SHIPPED
features, seed 0) is fit on every MLB season 2021-2026 EXCEPT T, then scores the Triple-A
pitches of the base season Y = T - 1. So the grade a backtest reads for Y never saw T's
pitches or outcomes, as the 2027 grade never sees 2027. AAA pitches never enter a fit.

AAA frames come from data/_aaa_statcast{Y}_cache.pkl through aaa_stuff_pass.adapt_stuff
(raw movement, no density adjustment: its approximation 1 applies). The pitcher key is the
numeric MLB id, so heights are looked up by id (pitcher_height.json, then the MLB Stats API
for ids it lacks); a pitcher with no height anywhere imputes to the league mean, as
production does, and the count is printed.

Writes raw 's' (mean pooled prediction, pitcher-positive) and 's_r' (mean per-pitch atom,
anchored within the AAA season) plus fastball velocity, by pitcher id, for >= MIN_N pitches.
    PYTHONHASHSEED=0 .venv/bin/python scripts/research/milb_fa/rank_stuff_clean.py
Output: data/_milb_fa/_rank_stuff_clean.json {Y: {pid: {s, s_r, n, fb}}}
"""
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'research', 'stuff'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'research', 'era'))
import stuff_gate_v2 as G
import aaa_stuff_pass as A

OUT = os.path.join(ROOT, 'data', '_milb_fa', '_rank_stuff_clean.json')
HT_CACHE = os.path.join(ROOT, 'data', '_milb_fa', '_aaa_heights.json')
ALL = (2021, 2022, 2023, 2024, 2025, 2026)
MIN_N = 50
FB = ('FF', 'SI')


def heights_by_id(ids):
    j = json.load(open(os.path.join(G.CACHE, 'pitcher_height.json')))
    H = {int(k): float(v) for k, v in j['height_in'].items()}
    cache = json.load(open(HT_CACHE)) if os.path.exists(HT_CACHE) else {}
    H.update({int(k): v for k, v in cache.items() if v is not None})
    miss = [i for i in ids if i not in H and str(i) not in cache]
    for k in range(0, len(miss), 150):
        chunk = miss[k:k + 150]
        r = requests.get('https://statsapi.mlb.com/api/v1/people',
                         params={'personIds': ','.join(map(str, chunk))}, timeout=60)
        r.raise_for_status()
        got = {}
        for p in r.json().get('people', []):
            h = p.get('height')
            try:
                ft, inch = h.replace('"', '').split("' ")
                got[p['id']] = int(ft) * 12 + int(inch)
            except (AttributeError, ValueError):
                got[p['id']] = None
        for i in chunk:
            cache[str(i)] = got.get(i)
        time.sleep(0.5)
    tmp = HT_CACHE + '.tmp'
    json.dump(cache, open(tmp, 'w'))
    os.replace(tmp, HT_CACHE)
    H.update({int(k): v for k, v in cache.items() if v is not None})
    return H


def aaa_frame(y):
    pk = A.adapt_stuff(os.path.join(ROOT, f'data/_aaa_statcast{y}_cache.pkl'))
    d = G._frame_from_pitches(pk, G.GUTS.get(y, (G.T.LG_WOBA, G.T.WOBA_SCALE)), y, None)
    del pk
    gc.collect()
    d['pitcher'] = d['pitcher'].astype(int)
    return d


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    frames = {y: G.load_frame(y) for y in ALL}
    G.set_arm_side_sign(list(frames.values()))
    feats = G.variant_feats({})
    G.height_map()                         # load the name table, then add ids
    # T = 2027 scores the 2026 AAA season for the live ranking: no target exists, so the
    # fit uses every season, as the production model would
    for T in (2024, 2025, 2026, 2027):
        Y = T - 1
        if str(Y) in res:
            print(f'Y {Y}: cached', flush=True)
            continue
        t0 = time.time()
        dA = aaa_frame(Y)
        ids = sorted(set(dA['pitcher']))
        H = heights_by_id(ids)
        G._HEIGHT.update({i: H[i] for i in ids if i in H})
        print(f'Y {Y}: AAA frame {len(dA)} rows, {len(ids)} pitchers, '
              f'{sum(i in H for i in ids)} with a height', flush=True)
        train = [y for y in ALL if y != T]
        slopes = G.fit_vaa_slopes([frames[y] for y in train])
        P = {y: G.prepare(frames[y], slopes, 'true') for y in train}
        Xtr = pd.concat([G.design(P[y], {}, feats) for y in train], ignore_index=True)
        ytr = np.concatenate([P[y]['target_xrv'].values for y in train])
        keep = np.isfinite(ytr)
        del P
        gc.collect()
        pA = G.prepare(dA, slopes, 'true')
        pred = G.fit_predict(Xtr[keep], ytr[keep], G.design(pA, {}, feats), {}, 0)
        pA = pA.assign(stuff=-pred.astype('float32'))
        pA = pA.assign(atom=G.atoms(pA, G.anchors_for(pA)))
        fbv = (pA[pA['pitch_type'].isin(FB)].groupby(['pitcher', 'pitch_type'])['velocity']
               .agg(['mean', 'size']).reset_index().sort_values('size')
               .drop_duplicates('pitcher', keep='last').set_index('pitcher')['mean'])
        rec = {}
        for pid, g in pA.groupby('pitcher'):
            if len(g) >= MIN_N:
                rec[str(int(pid))] = dict(s=float(g['stuff'].mean()), s_r=float(np.nanmean(g['atom'])),
                                          n=int(len(g)), fb=(float(fbv[pid]) if pid in fbv.index else None))
        if len(rec) < 300:
            sys.exit(f'Y {Y}: only {len(rec)} pitchers scored; the AAA frame is broken. Nothing written.')
        res[str(Y)] = rec
        tmp = OUT + '.tmp'
        json.dump(res, open(tmp, 'w'))
        os.replace(tmp, OUT)
        print(f'Y {Y} (fit without {T}, train {train}): {len(rec)} pitchers, '
              f'{time.time() - t0:.0f}s', flush=True)
        del Xtr, ytr, pA, dA, pred
        gc.collect()
    print('done', flush=True)


if __name__ == '__main__':
    main()

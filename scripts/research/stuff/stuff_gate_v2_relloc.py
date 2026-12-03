"""Replace the location term (l_loc) of the stored 2021-2025 gate frames with a correctly
joined one, and change nothing else in the frames.

Why (2026-12-03): loc_map_for_season joined the Statcast cache on its row labels, and the
cache repeats them (about 5,000 distinct labels for 712,000 rows). Each pitch therefore took
the term of some other pitch with the same label: the 2023 frame held 4,691 distinct l_loc
values for 714,004 pitches. stuff_gate_v2.load_cache now numbers the rows first.

A full build_loc() would rebuild every frame from the pickles, and the cached SHIPPED
aggregates were made on the stored frames. This script rebuilds each season in memory only
to get the term, checks that the rebuilt rows are the stored rows (pitcher on every row,
velocity within 0.05 mph, as stuff_gate_v2_sidecar.py checks), and then writes the stored
frame back with the new l_loc column alone. The old frame is moved to
data/_gate_v2/pre_relloc_1203/ first. 2026 is left alone: its frame has no l_loc, and the
pitch cache no longer gives its rows one for one.

The main objective (nxt_r) does not read l_loc, so the cached SHIPPED aggregates stay valid
for it. Their 'tadj' (nxt_adj_r) and every LOCADJ record were made on the scrambled term:
re-aggregate before reading either.

Run one season per process on this machine (8 GB):
    PYTHONHASHSEED=0 .venv/bin/python scripts/research/stuff/stuff_gate_v2_relloc.py 2023
"""
import gc
import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stuff_gate_v2 as G  # noqa: E402

T = G.T
PRE = os.path.join(G.CACHE, 'pre_relloc_1203')


def main(y):
    if y not in (2021, 2022, 2023, 2024, 2025):
        sys.exit(f'{y}: only 2021-2025 are relinked (see the docstring).')
    path = T.HIST_PKL.format(year=y) if y != 2025 else T.PRIOR_PKL
    pk = pickle.load(open(path, 'rb'))
    guts = G.GUTS[y]
    lloc = G.loc_map_for_season(y, pk, guts)
    d = G._frame_from_pitches(pk, guts, y, lloc)
    del pk, lloc
    gc.collect()
    fr = pd.read_pickle(G.season_path(y))
    if len(fr) != len(d):
        sys.exit(f'{y}: rebuilt {len(d)} rows, stored frame has {len(fr)}. Nothing written.')
    same_p = bool((d['pitcher'].values == fr['pitcher'].values).all())
    dv = np.abs(d['velocity'].values.astype('float64') - fr['velocity'].values.astype('float64'))
    mx = float(np.nanmax(dv))
    if not same_p or mx >= 0.05:
        sys.exit(f'{y}: rebuilt rows do not match the stored frame (pitcher on every row '
                 f'{same_p}, largest velocity gap {mx:.3f} mph). Nothing written.')
    new = d['l_loc'].astype('float64').values
    old = fr['l_loc'].astype('float64').values if 'l_loc' in fr else np.full(len(fr), np.nan)
    both = np.isfinite(new) & np.isfinite(old)
    r = np.corrcoef(new[both], old[both])[0, 1] if both.sum() > 2 else float('nan')
    print(f'{y}: l_loc on {np.isfinite(new).mean():.1%} of rows; distinct values '
          f'{pd.Series(new).nunique()} (stored {pd.Series(old).nunique()}); SD '
          f'{np.nanstd(new) * 100:.2f} runs/100 (stored {np.nanstd(old) * 100:.2f}); '
          f'r with the stored term {r:.3f}', flush=True)
    os.makedirs(PRE, exist_ok=True)
    keep = os.path.join(PRE, os.path.basename(G.season_path(y)))
    if not os.path.exists(keep):
        shutil.copy2(G.season_path(y), keep)
    fr['l_loc'] = new
    tmp = G.season_path(y) + '.tmp'
    fr.to_pickle(tmp)
    os.replace(tmp, G.season_path(y))
    print(f'{y}: written; the old frame is {keep}', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))

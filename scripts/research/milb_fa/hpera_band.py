"""How sure is a AAA card's hpERA? A measured error band by sample size (2026-11-17, per Wally:
"is there a way to showcase that hpERA is not confident sometimes?" -> "Yes, measure the band").

The card scores a AAA arm's hpERA on the MLB scale (eraplus.score_scratch_row): channels shrunk to
MLB league rates, z-scored with the MLB pool's means and SDs, MLB anchor, no level correction. This
script rebuilds that number for every AAA pitcher-season 2023-2025 (battery inputs as in
hpera_aaa_build.py, target-clean Stuff+, MLB constants from the 2026 leaderboard, the only season
stored locally: an approximation for 2023-2025) and compares it with the pitcher's NEXT season ERA
at every level, each level translated to the MLB scale (FanGraphs lines, additive level offsets
with player fixed effects, bt_run.offsets), weighted by next-season innings.

The miss (actual - hpERA) has two parts: how wrong hpERA was about the pitcher, and the luck of a
short next season. Model, weighted by next-season IP:
    miss^2 = s0 + s1 / n + c / IP
n = base AAA batters faced (the card's sample), IP = next-season innings. The talent band at n is
+-1.2816 * sqrt(s0 + s1 / n) (80%); the band for a 50-IP season adds c / 50. Paired bootstrap over
pitchers for the SEs. Base gate = the card's own (100+ BF); every next-season outcome counts.
    python3 -W ignore scripts/research/milb_fa/hpera_band.py
Writes data/_milb_fa/_hpera/hpera_band.json.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bt_run as BT  # noqa: E402
import hpera_aaa_build as H  # noqa: E402
from pipeline import eraplus as E  # noqa: E402
from pipeline.utils import AAA_TEAMS, is_combined_team  # noqa: E402

D = os.path.join(BT.ROOT, 'data', '_milb_fa')
OUT = os.path.join(D, '_hpera', 'hpera_band.json')


def mlb_consts():
    lb = pd.DataFrame(json.load(open(os.path.join(BT.ROOT, 'data', 'pitcher_leaderboard_rs.json'))))
    lb = lb[~lb.team.isin(AAA_TEAMS) & ~lb.team.map(is_combined_team)]
    pool = lb[(lb.ip.map(E._ip_outs) >= E.POOL_MIN_OUTS) & lb.era.notna()]
    fm = pd.DataFrame({'stuff': pool.stuffScore, 'loc_': pool.locPlusRaw, 'k': pool.kPct, 'pa': pool.pa,
                       'izwh': pool.izWhiffPct, 'n': pool['count'], 'gb': pool.gbPct, 'bip': pool.nBip,
                       'xrv': -pool.xRv100, 'xn': pool['count']})
    lg = H.league(fm)
    ch = H.channels(fm, lg)
    ms = {c: (ch[c].mean(), ch[c].std(ddof=0)) for c in H.CH}
    gs = (pool.gs / pool.g)
    ms['gs'] = (gs.mean(), gs.std(ddof=0))
    return {'lg': lg, 'ms': ms, 'anchor': pool.era.mean(), 'lhp': (pool.throws == 'L').mean()}


def card_hpera(f, C):
    """f: hpera_aaa_build-shaped frame plus gsShare. MLB constants throughout, as the card."""
    ch = H.channels(f, C['lg'])
    tot = sum(E.W_PH[c] * (ch[c] - C['ms'][c][0]) / C['ms'][c][1] for c in H.CH)
    tot = tot + E.W_PH['gs'] * (f.gsShare - C['ms']['gs'][0]) / C['ms']['gs'][1]
    return C['anchor'] + tot + E.W_LHP * (f.lhp - C['lhp'])


def frames(C):
    bat = json.load(open(os.path.join(BT.ROOT, 'data', '_aaa_battery.json')))
    clean = json.load(open(os.path.join(D, '_rank_stuff_clean.json')))
    rows = []
    for y in (2023, 2024, 2025):
        cur, nxt = BT.load(y, 'pit'), BT.load(y + 1, 'pit')
        aaa = cur[cur.lvl == 'AAA'].groupby('mlbId')[['G', 'GS']].sum()
        hand = pd.read_pickle(os.path.join(BT.ROOT, 'data', f'_aaa_statcast{y}_cache.pkl'))[['pitcher', 'p_throws']].dropna()
        hand = dict(zip(pd.to_numeric(hand.pitcher).astype(int), hand.p_throws))
        off = BT.offsets(nxt, 'ERA')[0]
        n2 = nxt[nxt.ERA.notna() & nxt.IP.notna()].copy()
        n2['ipf'] = np.floor(n2.IP) + (n2.IP - np.floor(n2.IP)) * 10 / 3
        n2 = n2[n2.ipf > 0]
        n2['eraM'] = n2.ERA - n2.lvl.map(off) + off['MLB']        # every level onto the MLB scale
        tgt = n2.assign(x=n2.eraM * n2.ipf).groupby('mlbId')[['x', 'ipf']].sum()
        for pid, e in bat[str(y)].items():
            b = e['battery']
            mid = int(pid)
            zc = b.get('zcon_pct')
            g = aaa.loc[mid] if mid in aaa.index else None
            rows.append({'pair': y, 'mlbId': mid, 'stuff': clean.get(str(y), {}).get(pid, {}).get('s_r'),
                         'loc_': e.get('loc', {}).get('v'), 'k': b.get('k_pct'), 'pa': b.get('pa') or 0,
                         'izwh': None if zc is None else 1 - zc, 'n': b.get('pitches') or 0, 'gb': b.get('gb_pct'),
                         'bip': b.get('bip') or 0, 'xrv': e.get('xrv', {}).get('v'), 'xn': e.get('xrv', {}).get('n') or 0,
                         'lhp': {'L': 1.0, 'R': 0.0}.get(hand.get(mid)),
                         'gsShare': (g.GS / g.G) if g is not None and g.G else np.nan,
                         'T': tgt.x.get(mid, np.nan) / tgt.ipf.get(mid, np.nan) if mid in tgt.index else np.nan,
                         'IP1': tgt.ipf.get(mid, 0.0)})
    f = pd.DataFrame(rows).astype({c: float for c in ('stuff', 'loc_', 'k', 'izwh', 'gb', 'xrv', 'lhp', 'gsShare')})
    f['hp'] = card_hpera(f, C)
    return f


def fit(d):
    X = np.column_stack([np.ones(len(d)), 1 / d.pa, 1 / d.IP1])
    w = d.IP1.values
    y = (d['T'] - d.hp).values ** 2
    beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    return beta


def main():
    C = mlb_consts()
    print(f"MLB anchor {C['anchor']:.3f}, LHP share {C['lhp']:.3f}")
    f = frames(C)
    d = f[(f.pa >= 100) & f.hp.notna() & f['T'].notna() & (f.IP1 > 0)].copy()
    print(f'{len(f)} AAA pitcher-seasons, {f.hp.notna().sum()} scored, {len(d)} with 100+ BF and a next season')
    miss = d['T'] - d.hp
    w = d.IP1
    print(f'mean miss (IP-weighted) {np.average(miss, weights=w):+.3f} ERA; '
          f'slope of actual on hpERA {np.polyfit(d.hp, d["T"], 1, w=np.sqrt(w))[0]:.2f}')
    for y in (2023, 2024, 2025):
        m = d.pair == y
        print(f'  base {y}: n {m.sum()}, mean miss {np.average(miss[m], weights=w[m]):+.3f}')
    beta = fit(d)
    rng = np.random.default_rng(0)
    ids = d.mlbId.unique()
    bs = []
    for _ in range(500):
        pick = rng.choice(ids, len(ids))
        dd = pd.concat([d[d.mlbId == i] for i in pick[:0]]) if False else d.set_index('mlbId').loc[pick].reset_index()
        bs.append(fit(dd))
    bs = np.array(bs)
    se = bs.std(axis=0)
    print(f's0 {beta[0]:.3f} (SE {se[0]:.3f})  s1 {beta[1]:.1f} (SE {se[1]:.1f})  c {beta[2]:.2f} (SE {se[2]:.2f})')
    # binned view: talent variance per base-BF bin after removing c / IP
    bins = [100, 150, 250, 400, 10000]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d.pa >= lo) & (d.pa < hi)
        dd = d[m]
        v = np.average((dd['T'] - dd.hp) ** 2 - beta[2] / dd.IP1, weights=dd.IP1)
        model = beta[0] + beta[1] / np.average(dd.pa, weights=dd.IP1)
        rows.append({'bin': f'{lo}-{hi - 1}', 'n': int(m.sum()), 'talent_sd_binned': float(np.sqrt(max(v, 0))),
                     'talent_sd_model': float(np.sqrt(model)),
                     'mean_miss': float(np.average(dd['T'] - dd.hp, weights=dd.IP1))})
        print(f"  BF {lo}-{hi - 1}: n {m.sum():4d}  talent SD binned {rows[-1]['talent_sd_binned']:.2f}, "
              f"model {rows[-1]['talent_sd_model']:.2f}, mean miss {rows[-1]['mean_miss']:+.2f}")
    band = {n: {'talent80': float(1.2816 * np.sqrt(beta[0] + beta[1] / n)),
                'season50_80': float(1.2816 * np.sqrt(beta[0] + beta[1] / n + beta[2] / 50))}
            for n in (100, 150, 200, 300, 400, 600)}
    for n, v in band.items():
        print(f'  n {n}: 80% talent band +-{v["talent80"]:.2f}, 80% band for a 50-IP season +-{v["season50_80"]:.2f}')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({'beta': beta.tolist(), 'se': se.tolist(), 'bins': rows, 'band': band,
               'mean_miss': float(np.average(miss, weights=w)), 'n': int(len(d))}, open(OUT + '.tmp', 'w'), indent=1)
    os.replace(OUT + '.tmp', OUT)
    return C


if __name__ == '__main__':
    main()

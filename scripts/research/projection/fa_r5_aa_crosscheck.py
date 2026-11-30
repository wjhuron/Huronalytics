#!/usr/bin/env python3
"""fa_r5_aa_crosscheck.py: players of the AAA Free Agents pool and of the Rule 5 list with a SMALL 2026 Triple-A
sample who were good in Double-A in 2026 (per Wally 2026-11-30). Reads only; writes one CSV.

Who is checked
  free agents  every unsigned departure of the offseason sheet with an MLB id (build_aaa_free_agents: the same rows the
               AAA Free Agents tabs start from, before the Triple-A data filter), less the players held out by hand.
  Rule 5       every player of the Rule 5 list (data/_milb2026/rule5_list.csv) plus RULE5_ADD. The list has no ids, so
               a player is matched to a Double-A line by name AND birth date (MLB people feed), the builder's rule.
Double-A numbers are FanGraphs' 2026 Double-A lines (level 2; there is no Statcast in Double-A). Triple-A amounts are
the official Triple-A lines the tabs read (data/_proj/aaa_lines_*_2026.json).

The lines below are CONVENTIONS, not measured optima. No exchange rate exists between "small" and "large", or between
"good" and "really good", so the CSV carries every player with a Double-A sample and the flags only sort it.
  small Triple-A sample   under AAA_SMALL_IP innings / AAA_SMALL_PA plate appearances (zero included)
  Double-A sample         at least AA_MIN_IP innings / AA_MIN_PA plate appearances
  good in Double-A        pitcher: K-BB% at or above the 75th percentile of Double-A pitchers with the minimum
                          hitter:  wRC+ at or above 120 (FanGraphs: 100 is the Double-A average)

    .venv/bin/python scripts/research/projection/fa_r5_aa_crosscheck.py
"""
import csv
import json
import os
import sys
import urllib.request
from datetime import date

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from scripts.builders import build_aaa_free_agents as A  # noqa: E402
from scripts.builders import build_free_agents as B  # noqa: E402

M = os.path.join(ROOT, 'data', '_milb2026')
OUT = os.path.expanduser('~/Downloads/aa_crosscheck_2026.csv')
PEOPLE = os.path.join(M, 'aa_people_2026.json')
AAA_SMALL_IP, AAA_SMALL_PA = 20.0, 100
AA_MIN_IP, AA_MIN_PA = 20.0, 100
GOOD_KBB_PCTL, GOOD_WRC = 75, 120


def ip_float(ip):
    ip = float(ip or 0)
    whole = int(ip)
    return whole + round((ip - whole) * 10) / 3.0


def people(ids):
    """{id: {'name', 'birth'}} from the MLB people feed, cached."""
    have = json.load(open(PEOPLE)) if os.path.exists(PEOPLE) else {}
    need = [i for i in ids if str(i) not in have]
    for k in range(0, len(need), 150):
        url = 'https://statsapi.mlb.com/api/v1/people?personIds=' + ','.join(str(i) for i in need[k:k + 150])
        with urllib.request.urlopen(url, timeout=60) as r:
            for p in json.load(r)['people']:
                have[str(p['id'])] = {'name': p['fullName'], 'birth': p.get('birthDate')}
    if need:
        with open(PEOPLE + '.tmp', 'w') as f:
            json.dump(have, f)
        os.replace(PEOPLE + '.tmp', PEOPLE)
    return have


def main():
    aa_h = json.load(open(os.path.join(M, 'fg_hitters_level2.json')))
    aa_p = {str(int(r['xMLBAMID'])): r for r in json.load(open(os.path.join(M, 'fg_pitchers_level2.json')))}
    aaa = {}
    for kind in ('pitching', 'hitting'):
        aaa[kind] = {r['id']: r for r in json.load(open(os.path.join(ROOT, 'data', '_proj', f'aaa_lines_{kind}_{A.SEASON}.json')))}
    ppl = people(sorted({int(k) for k in aa_h} | {int(k) for k in aa_p}))

    # ---- who: free agents (ids from the sheet) and Rule 5 (name + birth date)
    who = {}                                    # id -> {'group', 'org', 'pos', 'isP'}
    deps, _bad = A.unsigned_departures(json.load(open(A.SHEET_COPY)))
    tx = B.transaction_ids(sorted({d['date'] for d in deps}))
    blocked = set(B.SIGNED) | set(B.RETIRED) | set(B.REMOVED)
    for d in deps:
        if d['kind'] == 'elected MLB FA' and d['date'] < A.MLB_FA_KEEP_FROM:
            continue
        ids = tx.get((d['date'], B.norm_name(d['name'])))
        mid = A.SHEET_IDS.get((d['tab'], d['raw'])) or (next(iter(ids)) if ids and len(ids) == 1 else None)
        if mid is None or mid in blocked:
            continue
        who.setdefault(mid, {'group': 'AAA free agent', 'org': d['tab'], 'pos': d['pos'], 'isP': bool(A.PITCHER_LABEL.match(d['pos'])),
                             'fv': None})
    n_fa = len(who)
    ref = date.fromtimestamp(os.path.getmtime(A.R5_COPY))

    def age_on_ref(b):
        y, m, dd = (int(x) for x in b.split('-'))
        return (ref - date(y, m, dd)).days / 365.25
    cand = {}
    for i, p in ppl.items():
        if p.get('birth'):
            cand.setdefault(B.norm_name(p['name']), []).append(int(i))
    with open(A.R5_COPY, encoding='utf-8-sig') as f:
        r5 = list(csv.DictReader(f))
    r5 += [dict(x, Age=None, FV='') for x in A.RULE5_ADD.values()]
    hand = {**A.RULE5_IDS, **{(x['Player'], x['Team']): mid for mid, x in A.RULE5_ADD.items()}}
    n_r5, n_both = 0, 0
    for x in r5:
        mid = hand.get((x['Player'], x['Team']))
        if mid is None:
            ok = [m for m in cand.get(B.norm_name(x['Player']), [])
                  if abs(age_on_ref(ppl[str(m)]['birth']) - float(x['Age'])) < A.R5_AGE_TOL]
            if len(ok) != 1:
                continue                         # no Double-A line under that name and birth date
            mid = ok[0]
        n_r5 += 1
        if mid in who:
            n_both += 1                          # on the sheet as unsigned: the tabs show him as a free agent
            continue
        who[mid] = {'group': 'Rule 5', 'org': A.R5_TEAM.get(x['Team'], x['Team']), 'pos': x['Pos'],
                    'isP': x['Pos'] in A.R5_PITCHER_POS, 'fv': x.get('FV') or None}
    print(f'checked: {n_fa} free agents with an id; {n_r5} Rule 5 players matched to a person with a Double-A or hand id '
          f'({n_both} of them are free agents on the sheet and stay in that group)')

    # ---- the Double-A rulers
    pool_p = [r for r in aa_p.values() if ip_float(r.get('IP')) >= AA_MIN_IP and r.get('K-BB%') is not None]
    kbb_q = np.percentile([r['K-BB%'] for r in pool_p], np.arange(101))
    xfip_q = np.percentile([r['xFIP'] for r in pool_p if r.get('xFIP') is not None], np.arange(101))
    sw_q = np.percentile([r['SwStr%'] for r in pool_p if r.get('SwStr%') is not None], np.arange(101))
    pool_h = [v['line'] for v in aa_h.values() if v['pa'] >= AA_MIN_PA]
    wrc_q = np.percentile([l['wRC+'] for l in pool_h], np.arange(101))
    pct = lambda q, v: None if v is None else int(round(float(np.interp(v, q, np.arange(101)))))
    print(f'Double-A rulers: {len(pool_p)} pitchers at {AA_MIN_IP:.0f}+ IP (K-BB% 75th percentile {kbb_q[GOOD_KBB_PCTL]:.3f}), '
          f'{len(pool_h)} hitters at {AA_MIN_PA}+ PA (wRC+ {GOOD_WRC} is percentile {pct(wrc_q, GOOD_WRC)})')

    rows = []
    for mid, w in who.items():
        nm = (ppl.get(str(mid)) or {}).get('name')
        birth = (ppl.get(str(mid)) or {}).get('birth')
        base = {'group': w['group'], 'player': nm, 'mlbId': mid, 'org': w['org'], 'pos': w['pos'], 'fv': w['fv'],
                'age_2027': B.baseball_age(birth, A.SEASON + 1) if birth else None}
        if w['isP'] and str(mid) in aa_p:
            r = aa_p[str(mid)]
            ip = ip_float(r.get('IP'))
            a_ip = ip_float((aaa['pitching'].get(mid) or {}).get('inningsPitched'))
            if ip < AA_MIN_IP:
                continue
            k = pct(kbb_q, r.get('K-BB%'))
            rows.append(dict(base, side='pitcher', aaa_amount=round(a_ip, 1), small_aaa=a_ip < AAA_SMALL_IP, aa_amount=round(ip, 1),
                             aa_g=r.get('G'), aa_gs=r.get('GS'), aa_era=r.get('ERA'), aa_fip=r.get('FIP'), aa_xfip=r.get('xFIP'),
                             aa_k_pct=r.get('K%'), aa_bb_pct=r.get('BB%'), aa_kbb_pct=r.get('K-BB%'), aa_swstr_pct=r.get('SwStr%'),
                             aa_kbb_pctl=k, aa_xfip_pctl=None if r.get('xFIP') is None else 100 - pct(xfip_q, r['xFIP']),
                             aa_swstr_pctl=pct(sw_q, r.get('SwStr%')), good_aa=k is not None and k >= GOOD_KBB_PCTL))
        elif not w['isP'] and str(mid) in aa_h:
            l = aa_h[str(mid)]['line']
            pa = int(l.get('PA') or 0)
            a_pa = int((aaa['hitting'].get(mid) or {}).get('plateAppearances') or 0)
            if pa < AA_MIN_PA:
                continue
            rows.append(dict(base, side='hitter', aaa_amount=a_pa, small_aaa=a_pa < AAA_SMALL_PA, aa_amount=pa, aa_g=l.get('G'),
                             aa_wrc_plus=l.get('wRC+'), aa_avg=l.get('AVG'), aa_obp=l.get('OBP'), aa_slg=l.get('SLG'), aa_iso=l.get('ISO'),
                             aa_hr=l.get('HR'), aa_sb=l.get('SB'), aa_k_pct=l.get('K%'), aa_bb_pct=l.get('BB%'), aa_swstr_pct=l.get('SwStr%'),
                             aa_wrc_pctl=pct(wrc_q, l.get('wRC+')), good_aa=(l.get('wRC+') or 0) >= GOOD_WRC))
    cols = ['group', 'side', 'player', 'mlbId', 'org', 'pos', 'age_2027', 'fv', 'aaa_amount', 'small_aaa', 'aa_amount', 'good_aa', 'aa_g', 'aa_gs',
            'aa_era', 'aa_fip', 'aa_xfip', 'aa_k_pct', 'aa_bb_pct', 'aa_kbb_pct', 'aa_swstr_pct', 'aa_kbb_pctl', 'aa_xfip_pctl',
            'aa_swstr_pctl', 'aa_wrc_plus', 'aa_wrc_pctl', 'aa_avg', 'aa_obp', 'aa_slg', 'aa_iso', 'aa_hr', 'aa_sb']
    rows.sort(key=lambda r: (r['side'], not (r['small_aaa'] and r['good_aa']), -(r.get('aa_kbb_pct') or 0) if r['side'] == 'pitcher' else -(r.get('aa_wrc_plus') or 0)))
    with open(OUT + '.tmp', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(OUT + '.tmp', OUT)
    for side in ('pitcher', 'hitter'):
        s = [r for r in rows if r['side'] == side]
        hit = [r for r in s if r['small_aaa'] and r['good_aa']]
        print(f'\n{side}s with a Double-A sample: {len(s)}; small Triple-A sample {sum(r["small_aaa"] for r in s)}; of those good in Double-A {len(hit)}')
        for r in hit:
            if side == 'pitcher':
                print(f"  {r['group']:15s} {r['player']:24s} {r['org']:4s} {r['pos']:6s} age {r['age_2027']} fv {r['fv'] or '-':4s} AAA {r['aaa_amount']:5.1f} IP | "
                      f"AA {r['aa_amount']:5.1f} IP G {r['aa_g']:.0f} GS {r['aa_gs']:.0f} ERA {r['aa_era']:.2f} xFIP {r['aa_xfip']:.2f} K% {r['aa_k_pct']:.3f} "
                      f"BB% {r['aa_bb_pct']:.3f} K-BB% {r['aa_kbb_pct']:.3f} (pctl {r['aa_kbb_pctl']}) SwStr% {r['aa_swstr_pct']:.3f} (pctl {r['aa_swstr_pctl']})")
            else:
                print(f"  {r['group']:15s} {r['player']:24s} {r['org']:4s} {r['pos']:9s} age {r['age_2027']} fv {r['fv'] or '-':4s} AAA {r['aaa_amount']:3d} PA | "
                      f"AA {r['aa_amount']:3d} PA wRC+ {r['aa_wrc_plus']:.0f} (pctl {r['aa_wrc_pctl']}) {r['aa_avg']:.3f}/{r['aa_obp']:.3f}/{r['aa_slg']:.3f} "
                      f"HR {r['aa_hr']:.0f} SB {r['aa_sb']:.0f} K% {r['aa_k_pct']:.3f} BB% {r['aa_bb_pct']:.3f} SwStr% {r['aa_swstr_pct']:.3f}")
    print(f'\nwrote {OUT}: {len(rows)} rows')


if __name__ == '__main__':
    main()

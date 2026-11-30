"""Card targets for the MiLB FA card run (per Wally 2026-11-09).

Pool: every elected MiLB free agent (Numbers list or the sheet's 'Elected MiLB FA'
column), minus the sheet's 'Elected MLB FA/Non-tendered' column and minus anyone
not_free.csv says signed or retired. Cards: one per level (AAA, MLB) where the 2026
sample clears the minimum. AAA sample = FanGraphs AAA regular season; MLB sample =
the leaderboard's season row (the combined 2TM row for a traded player).

Minimums (conventions, measured by card_min_reliability.py, 2026 MLB split-half):
  hitters 100 PA  (K% .66, K-BB% .54, xwOBA .35 reliability)
  pitchers 20 IP  (Stuff+ .98+, K% .52, K-BB% .40); 10 IP gave K-BB% .24.
Pitchers under 20 IP at a level (1 IP / 3 outs minimum) get a STUFF-ONLY card
(tier 'stuff', per Wally 2026-11-09): card_min_breakeven.py found no result stat
beats league average below the K% break-even, while Stuff+ is reliable from ~20 BF.
Writes data/_milb_fa/card_targets.csv.
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', '_milb_fa')
MIN_PA, MIN_OUTS, STUFF_OUTS = 100, 60, 3


def outs(ip):
    ip = float(ip)
    return int(ip) * 3 + round((ip - int(ip)) * 10)


r = pd.read_csv(os.path.join(D, 'resolved.csv'))
s = pd.read_csv(os.path.join(D, 'sheet_positions.csv'))
nf = pd.read_csv(os.path.join(D, 'not_free.csv'))
elected = set(r[r.source.isin(['elected FA', 'sheet elected FA'])].mlbId) | set(s[s.SheetCol == 'Elected MiLB FA'].mlbId)
pool = elected - set(s[s.SheetCol == 'Elected MLB FA/Non-tendered'].mlbId) - set(nf[nf.notFree].mlbId)


def lb(side):
    out, names = {}, {}
    for x in json.load(open(os.path.join(ROOT, 'data', f'{side}_leaderboard_rs.json'))):
        if x['team'] in ('ROC', 'AAA'):
            continue
        i = x['mlbId']
        names.setdefault(x[side], set()).add(i)
        if i not in out or str(x['team']).endswith('TM'):
            out[i] = x
    return out, names


corp = pd.read_csv(os.path.join(ROOT, 'data', '_milb2026', 'players.csv.gz'))
corp_name = corp.groupby('mlbId').name.agg(lambda t: t.mode().iloc[0])
corp_dupe = corp.groupby('name').mlbId.nunique()
rows = []
for side, fg, lbside in (('hitter', '_fg_bat_1.json', 'hitter'), ('pitcher', '_fg_pit_1.json', 'pitcher')):
    f = pd.DataFrame(json.load(open(os.path.join(D, fg))))
    f['mlbId'] = pd.to_numeric(f.xMLBAMID, errors='coerce')
    if side == 'hitter':
        aaa = f.groupby('mlbId').PA.sum()
    else:
        f['o'] = f.IP.apply(outs)
        aaa = f.groupby('mlbId').o.sum()
    L, lnames = lb(lbside)
    for i in sorted(pool):
        lo = MIN_PA if side == 'hitter' else STUFF_OUTS
        if aaa.get(i, 0) >= lo:
            nm = corp_name.get(i)
            rows.append(dict(side=side, level='AAA', mlbId=i, name=nm, sample=aaa[i],
                             tier='main' if aaa[i] >= (MIN_PA if side == 'hitter' else MIN_OUTS) else 'stuff',
                             note='' if nm is not None else 'no corpus rows',
                             dupe_name=bool(nm is not None and corp_dupe.get(nm, 1) > 1)))
        if i in L:
            x = L[i]
            n = x['pa'] if side == 'hitter' else outs(x['ip'])
            if n >= lo:
                rows.append(dict(side=side, level='MLB', mlbId=i, name=x[lbside], sample=n,
                                 tier='main' if n >= (MIN_PA if side == 'hitter' else MIN_OUTS) else 'stuff',
                                 note='', dupe_name=len(lnames[x[lbside]]) > 1))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(D, 'card_targets.csv'), index=False)
print(len(pool), 'pool;', t.groupby(['side', 'tier', 'level']).size().to_dict())
print('players with two cards in a tier:', t.groupby(['side', 'tier', 'mlbId']).size().gt(1).sum())
print(t[(t.note != '') | t.dupe_name].to_string())

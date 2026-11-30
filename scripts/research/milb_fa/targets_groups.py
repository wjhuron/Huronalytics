"""Trait groups for the PitcherTargets pitchers (per Wally 2026-11-17: specific, descriptive
groups such as low-slot lefties and veterans; broad is fine; a pitcher may sit in several).
Reads data/_milb_fa/_targets_table.csv (targets_table.py) and _targets_sorted.csv (profile).

Pitch mix: AAA from the AAA pool's pitchTypes, MLB from data/pitch_leaderboard_rs.json single-
club stints (combined rows left out, so nothing counts twice). GB% weights MLB and AAA by balls
in play. Every cut line is a CONVENTION: where a line is an MLB quartile, it is the quartile of
2026 MLB pitchers with 500+ pitches, computed here and printed.

Gates (a pitcher under a gate stays out of that group and is listed under "Too small to judge"):
  rate groups (K%, uBB%)          100 BF at AA+ (K-BB% break-even)
  grade and mix groups            200 tracked pitches (Command+ split-half r .5)
  GB% group                       60 balls in play
    python3 scripts/research/milb_fa/targets_groups.py
Writes data/_milb_fa/_targets_groups.csv and _targets_groups_doc.html.
"""
import html, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline.utils import AAA_TEAMS, is_combined_team  # noqa: E402

D = os.path.join(ROOT, 'data', '_milb_fa')
FB = {'FF', 'SI'}
BRK = {'SL', 'ST', 'CU', 'KC', 'SV', 'CS'}
OFF = {'CH', 'FS', 'FO', 'SC'}


def pct(x, d=1):
    return '' if pd.isna(x) else f'{100 * x:.{d}f}%'


def main():
    t = pd.read_csv(os.path.join(D, '_targets_table.csv'))
    prof = pd.read_csv(os.path.join(D, '_targets_sorted.csv'))[['mlbId', 'Profile']]
    t = t.merge(prof, on='mlbId')
    pool = json.load(open(os.path.join(ROOT, 'data', '_milb2026', 'pitcher_pool_AAA.json')))
    lb = pd.DataFrame(json.load(open(os.path.join(ROOT, 'data', 'pitcher_leaderboard_rs.json'))))
    pt = pd.DataFrame(json.load(open(os.path.join(ROOT, 'data', 'pitch_leaderboard_rs.json'))))
    single = lambda df: df[~df.team.isin(AAA_TEAMS) & ~df.team.map(is_combined_team)]
    lbs, pts = single(lb), single(pt)

    # MLB reference quartiles
    q = lbs[lbs['count'] >= 500]
    ref = {'velo75': q.fbVelo.quantile(.75), 'k75': q.kPct.quantile(.75), 'bb25': q.bbPct.quantile(.25),
           'bb75': q.bbPct.quantile(.75), 'gb75': q.gbPct.quantile(.75), 'ext75': q.extension.quantile(.75),
           'stuff75': q.stuffScore.quantile(.75), 'whiff75': q.swStrPct.quantile(.75), 'n': len(q)}
    print({k: round(v, 3) for k, v in ref.items()})

    mix, gb = {}, {}
    for mid in t.mlbId:
        c, bip, gbn = {}, 0, 0.0
        a = pool['pitchTypes'].get(str(mid), {})
        for ty, v in a.items():
            c[ty] = c.get(ty, 0) + v['count']
        ap = pool['pitchers'].get(str(mid))
        if ap and ap.get('nBip'):
            bip += ap['nBip']; gbn += ap['gbPct'] * ap['nBip']
        for _, r in pts[pts.mlbId == mid].iterrows():
            c[r.pitchType] = c.get(r.pitchType, 0) + r['count']
        for _, r in lbs[lbs.mlbId == mid].iterrows():
            if r.get('nBip') and pd.notna(r.gbPct):
                bip += r.nBip; gbn += r.gbPct * r.nBip
        mix[mid] = c
        gb[mid] = (gbn / bip if bip else np.nan, bip)
    n = t.mlbId.map(lambda m: sum(mix[m].values()))
    share = lambda m, s: sum(v for k, v in mix[m].items() if k in s) / max(1, sum(mix[m].values()))
    t['mixN'] = n
    t['fbShare'] = t.mlbId.map(lambda m: share(m, FB))
    t['siShare'] = t.mlbId.map(lambda m: share(m, {'SI'}))
    t['ffShare'] = t.mlbId.map(lambda m: share(m, {'FF'}))
    t['brkShare'] = t.mlbId.map(lambda m: share(m, BRK))
    t['offShare'] = t.mlbId.map(lambda m: share(m, OFF))
    t['fcShare'] = t.mlbId.map(lambda m: share(m, {'FC'}))
    t['GB%'] = t.mlbId.map(lambda m: gb[m][0])
    t['BIP'] = t.mlbId.map(lambda m: gb[m][1])
    t['mixStr'] = t.mlbId.map(lambda m: ', '.join(f'{k} {v / max(1, sum(mix[m].values())):.0%}'
                                                  for k, v in sorted(mix[m].items(), key=lambda x: -x[1])
                                                  if v / max(1, sum(mix[m].values())) >= .03))
    t['zS'] = (t.Stuff - 100) / 8.2
    t['zC'] = pd.concat([(t.Loc - 100) / 6.2, (t.Cmd - 100) / 6.0], axis=1).mean(axis=1)
    t['age'] = np.floor(t.age2027).astype(int)
    t['IPperG'] = sum(t[f'{l}_outs'].fillna(0) for l in ('MLB', 'AAA', 'AA')) / 3 / t.G
    rate_ok, track_ok = t.BF >= 100, t.pitches >= 200

    def samp(r):
        return f"{int(r.BF)} BF, {int(r.pitches)} tracked pitches"
    G = []  # (section, name, rule, mask, why)
    G += [('Arm slot and hand', 'Lefties', 'Throws left',
           t.hand == 'L', lambda r: f"arm angle {r.armAngle:.0f}°, FB {r.fbVelo:.1f} mph")]
    G += [('Arm slot and hand', 'Low-slot lefties', 'Left-handed, arm angle under 30°',
           (t.hand == 'L') & (t.armAngle < 30), lambda r: f"arm angle {r.armAngle:.0f}°, FB {r.fbVelo:.1f} mph")]
    G += [('Arm slot and hand', 'Low slot / sidearm', 'Arm angle under 25°, either hand',
           t.armAngle < 25, lambda r: f"{r.hand}HP, arm angle {r.armAngle:.0f}°, mix {r.mixStr}")]
    G += [('Arm slot and hand', 'High slot / over the top', 'Arm angle over 50°',
           t.armAngle > 50, lambda r: f"{r.hand}HP, arm angle {r.armAngle:.0f}°, mix {r.mixStr}")]
    G += [('Arm slot and hand', 'Long extension', f"Extension {ref['ext75']:.1f} ft or more (MLB upper quartile)",
           t.extension >= ref['ext75'], lambda r: f"extension {r.extension:.1f} ft, FB {r.fbVelo:.1f} mph")]
    G += [('Age and experience', 'Veterans', '32 or older in 2027',
           t.age >= 32, lambda r: f"MLB 2026 BF {int(r.MLB_BF)}, K-BB% {pct(r['K-BB%'])}")]
    G += [('Age and experience', 'Young arms', '26 or younger in 2027',
           t.age <= 26, lambda r: f"Stuff+ {r.Stuff:.0f}, K-BB% {pct(r['K-BB%'])}")]
    G += [('Age and experience', 'Recent MLB time', '100+ MLB batters faced in 2026',
           t.MLB_BF >= 100, lambda r: f"MLB {int(r.MLB_BF)} BF, MLB K-BB% {pct(r['MLB_K%'] - r['MLB_BB%'])}")]
    G += [('Role', 'Starter depth', '5+ starts in 2026, or 2.5+ innings per game',
           (t.GS >= 5) | (t.IPperG >= 2.5), lambda r: f"{int(r.GS)} GS in {int(r.G)} G, {r.IPperG:.1f} IP per game")]
    G += [('Arsenal', 'Plus fastball velo', f"Primary FB {ref['velo75']:.1f} mph or more (MLB upper quartile)",
           track_ok & (t.fbVelo >= ref['velo75']), lambda r: f"FB {r.fbVelo:.1f} mph, Stuff+ {r.Stuff:.0f}")]
    G += [('Arsenal', 'Sinker-ballers', 'Sinker 30%+ of pitches',
           track_ok & (t.siShare >= .30), lambda r: f"SI {r.siShare:.0%}, GB% {pct(r['GB%'])} on {int(r.BIP)} BIP")]
    G += [('Arsenal', 'Ground-ball arms', f"GB% {100 * ref['gb75']:.1f}% or more (MLB upper quartile), 60+ BIP",
           (t.BIP >= 60) & (t['GB%'] >= ref['gb75']), lambda r: f"GB% {pct(r['GB%'])} on {int(r.BIP)} BIP, SI {r.siShare:.0%}")]
    G += [('Arsenal', 'Four-seam-first', 'Four-seam 40%+ of pitches',
           track_ok & (t.ffShare >= .40), lambda r: f"FF {r.ffShare:.0%}, FB {r.fbVelo:.1f} mph")]
    G += [('Arsenal', 'Breaking-ball-first', 'Breaking balls (SL, ST, CU, KC, SV) thrown more than fastballs',
           track_ok & (t.brkShare > t.fbShare), lambda r: f"breaking {r.brkShare:.0%} vs fastballs {r.fbShare:.0%}; mix {r.mixStr}")]
    G += [('Arsenal', 'Changeup / splitter arms', 'Changeup or splitter 20%+ of pitches',
           track_ok & (t.offShare >= .20), lambda r: f"CH/FS {r.offShare:.0%}; mix {r.mixStr}")]
    G += [('Arsenal', 'Cutter arms', 'Cutter 20%+ of pitches',
           track_ok & (t.fcShare >= .20), lambda r: f"FC {r.fcShare:.0%}; mix {r.mixStr}")]
    G += [('Results and grades', 'Swing-and-miss', f"K% {100 * ref['k75']:.1f}% or more (MLB upper quartile), 100+ BF",
           rate_ok & (t['K%'] >= ref['k75']), lambda r: f"K% {pct(r['K%'])}, whiff {pct(r.swStr)}")]
    G += [('Results and grades', 'Strike-throwers', f"uBB% {100 * ref['bb25']:.1f}% or less (MLB best quartile), 100+ BF",
           rate_ok & (t['BB%'] <= ref['bb25']), lambda r: f"uBB% {pct(r['BB%'])}, Command+ {r.Cmd:.0f}")]
    G += [('Results and grades', 'Walk risk', f"uBB% {100 * ref['bb75']:.1f}% or more (MLB worst quartile), 100+ BF",
           rate_ok & (t['BB%'] >= ref['bb75']), lambda r: f"uBB% {pct(r['BB%'])}, Loc+ {r.Loc:.0f}, Command+ {r.Cmd:.0f}")]
    G += [('Results and grades', 'Plus stuff', f"Stuff+ {ref['stuff75']:.1f} or more on the MLB ruler (MLB upper quartile)",
           track_ok & (t.Stuff >= ref['stuff75']), lambda r: f"Stuff+ {r.Stuff:.0f}, FB {r.fbVelo:.1f} mph")]
    G += [('Results and grades', 'Plus command', 'Command axis 0.5 SD or more above MLB average (Loc+ and Command+)',
           track_ok & (t.zC >= .5), lambda r: f"Loc+ {r.Loc:.0f}, Command+ {r.Cmd:.0f}, uBB% {pct(r['BB%'])}")]
    G += [('Results and grades', 'Stuff and command both above average', 'Both axes at or above MLB average',
           rate_ok & track_ok & (t.zS >= 0) & (t.zC >= 0), lambda r: f"Stuff+ {r.Stuff:.0f}, Loc+ {r.Loc:.0f}, Command+ {r.Cmd:.0f}")]
    G += [('Sample', 'Too small to judge', 'Under 100 BF at AA+ or under 200 tracked pitches: rate and grade groups skip him',
           ~(rate_ok & track_ok), lambda r: f"K-BB% {pct(r['K-BB%'])}, Stuff+ {r.Stuff:.0f} (reference only)")]

    small = (t.pitches < 400) | (t.BF < 150)
    t['Groups'] = ''
    sections, cur = [], None
    h = ['<h1>Pitcher Targets: Trait Groups (2026-11-17)</h1>', '<h2>How to read this</h2><ul>']
    for x in [
        'Every pitcher in the PitcherTargets folder (85 pitchers), placed in every trait group he fits. Groups are broad on purpose; a pitcher can sit in several. Matched by mlbId (each card name located an id; each id was checked against the MLB Stats API name and last 2026 club).',
        'Data: 2026 regular season at MLB, AAA and AA only. Rates (K%, uBB% without intentional walks) are official MLB Stats API lines. Grades (Stuff+, Loc+, Command+) read on ONE MLB ruler, pitch-weighted across MLB and AAA. AA has no pitch tracking, so AA counts in rates but not in grades or pitch mix.',
        f"Cut lines are conventions. Where a line says MLB quartile, it is the quartile of the {ref['n']} MLB pitchers with 500+ pitches in 2026.",
        'Sample gates: rate groups need 100 batters faced at AA+ (where K-BB% becomes half signal); grade and pitch-mix groups need 200 tracked pitches (where Command+ split-half reliability reaches .5). A pitcher under a gate is left out of that group and listed under Too small to judge. "small sample" marks under 400 tracked pitches or under 150 BF.',
        'Within each group, pitchers are listed by the sum of the stuff and command axes, best first. The Sheet carries one row per pitcher with a column for every group and the old stuff/command profile.',
    ]:
        h.append(f'<li>{html.escape(x)}</li>')
    h.append('</ul>')
    counts = []
    t['Overall'] = t.zS + t.zC
    for sec, name, rule, mask, why in G:
        s = t[mask.fillna(False)].sort_values('Overall', ascending=False)
        counts.append((sec, name, len(s)))
        t[name] = np.where(mask.fillna(False), 'Y', '')
        t.loc[mask.fillna(False), 'Groups'] += name + '; '
        if sec != cur:
            h.append(f'<h2>{html.escape(sec)}</h2>')
            cur = sec
        h.append(f'<h3>{html.escape(name)} ({len(s)})</h3><p><i>{html.escape(rule)}</i></p><ul>')
        for _, r in s.iterrows():
            flag = ', small sample' if small[r.name] and name != 'Too small to judge' else ''
            h.append(f"<li><b>{html.escape(r['name'])}</b> ({r.hand}HP, {r.age}, {r.org}): "
                     f"{html.escape(why(r))}. {samp(r)}{flag}.</li>")
        h.append('</ul>')
    t['Groups'] = t.Groups.str.rstrip('; ')
    h.insert(3, '<p><b>Groups and counts:</b> ' + '; '.join(f'{n} {c}' for _, n, c in counts) + '.</p>')
    with open(os.path.join(D, '_targets_groups_doc.html'), 'w') as f:
        f.write('<html><body>' + '\n'.join(h) + '</body></html>')

    cols = ['name', 'mlbId', 'org', 'age', 'hand', 'Groups', 'Profile', 'BF', 'pitches', 'K%', 'BB%', 'K-BB%',
            'Stuff', 'Loc', 'Cmd', 'fbVelo', 'armAngle', 'extension', 'mixStr', 'GB%', 'BIP', 'G', 'GS', 'MLB_BF',
            'AAA_BF', 'AA_BF'] + [n for _, n, _, _, _ in G] + ['cards']
    out = t.sort_values('Overall', ascending=False)[cols].rename(columns={
        'name': 'Pitcher', 'org': 'Org (folder)', 'age': 'Age 2027', 'hand': 'Throws',
        'Profile': 'Stuff/command profile', 'BF': 'BF (AA+)', 'pitches': 'Tracked pitches', 'BB%': 'uBB%',
        'Stuff': 'Stuff+ (MLB ruler)', 'Loc': 'Loc+ (MLB ruler)', 'Cmd': 'Command+ (MLB ruler)', 'fbVelo': 'FB velo',
        'armAngle': 'Arm angle', 'extension': 'Extension', 'mixStr': 'Pitch mix (MLB+AAA)', 'cards': 'Cards'})
    for c in ['K%', 'uBB%', 'K-BB%', 'GB%']:
        out[c] = (100 * out[c]).round(1)
    for c in ['Stuff+ (MLB ruler)', 'Loc+ (MLB ruler)', 'Command+ (MLB ruler)']:
        out[c] = (out[c] + 0.5).apply(np.floor).astype('Int64')
    for c in ['FB velo', 'Arm angle', 'Extension']:
        out[c] = out[c].round(1)
    out.to_csv(os.path.join(D, '_targets_groups.csv'), index=False)
    for sec, n, c in counts:
        print(f'{sec:20s} {n:40s} {c}')


if __name__ == '__main__':
    main()

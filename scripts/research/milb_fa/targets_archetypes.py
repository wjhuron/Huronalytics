"""Narrow grouping for the PitcherTargets pitchers (per Wally 2026-11-17: the trait groups put many
pitchers in many groups; keep them, and add a much narrower grouping). Each pitcher gets ONE
archetype: the first rule below he meets, in this order. The order is a convention (most
specific and most decision-relevant first); the cut lines are the trait groups' lines (2026 MLB
quartiles/median of pitchers with 500+ pitches, printed by targets_groups.py).

Reads data/_milb_fa/_targets_groups.csv. Writes _targets_archetypes.csv and _targets_archetypes_doc.html.
    python3 scripts/research/milb_fa/targets_archetypes.py
"""
import html, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from pipeline.utils import AAA_TEAMS, is_combined_team  # noqa: E402
D = os.path.join(ROOT, 'data', '_milb_fa')

lb = pd.DataFrame(json.load(open(os.path.join(ROOT, 'data', 'pitcher_leaderboard_rs.json'))))
q = lb[~lb.team.isin(AAA_TEAMS) & ~lb.team.map(is_combined_team) & (lb['count'] >= 500)]
VELO, STUFF = q.fbVelo.quantile(.75), q.stuffScore.quantile(.75)
K75, BB50, BB75 = 100 * q.kPct.quantile(.75), 100 * q.bbPct.median(), 100 * q.bbPct.quantile(.75)


# Provisional placements for the pitchers under the 2026 sample line (per Wally 2026-11-17: place them
# from past performance). Same rules and lines, run on the official 2024-2026 AA-and-up line
# (data/_milb_fa/_targets_small_history.json, MLB Stats API) plus 2024-2025 tracking from
# data/_statcast202{4,5}_cache.pkl and data/_aaa_statcast202{4,5}_cache.pkl, and 2024-2025 AAA
# Stuff+ from data/_milb_fa/_aaa_stuff_shipped.json (pooled build, AAA mean about 94; support only).
# No 2024-2025 Loc+/Command+ exists on the 2026 scale. 2026 lower-level innings (5 to 23 BF) moved no one.
HISTORY = {
    672578: ('Wild power arms', 'High', 'FB 97.7 to 97.9 every year; 2024-26 AA+ 565 BF, K 24.2%, uBB 10.6%; 2025 MLB 203 BF, K 19.2%, uBB 10.3%'),
    657240: ('Wild power arms', 'Medium (velo on the line)', 'FB 96.0 to 96.2, at the 96.1 line; 2025 AAA Stuff+ 115 on 420 pitches; 2024-26 AA+ 358 BF, K 25.1%, uBB 10.6%; arm angle 55 to 57 degrees, also fits Over-the-top'),
    625510: ('Wild power arms', 'Medium', '2026 Stuff+ 108 (100 pitches), 2025 AAA Stuff+ 109 on 220 pitches; 2024-26 AA+ 301 BF, K 27.2%, uBB 15.3%'),
    663804: ('Wild power arms', 'Low (still thin)', 'FB 97.3 to 97.6; 2025-26 AA+ 154 BF, K 22.7%, uBB 11.7%'),
    674944: ('Sinker-ballers', 'High', 'sinker 33 to 49% of pitches in 2024-25, GB 59 to 64% at AAA; 2024-26 AA+ 428 BF, K 21.3%, uBB 6.8%'),
    686762: ('Swing-and-miss, control problem', 'High', '2024-26 AA+ 772 BF, K 29.8%, uBB 11.4%; 2026 AA 204 BF, K 36.8%'),
    669740: ('Strike-throwing relievers', 'Low to medium', '2026 Loc+ 106, Command+ 112 on 227 pitches; 2024-26 AA+ 645 BF, uBB 9.5%, just above the 8.4% median'),
    681871: ('Strike-throwing relievers', 'Low (walk history points to Middle-relief filler)', '2026 Loc+ 102, Command+ 102 on 253 pitches; but 2024-26 AA+ 185 BF, uBB 12.4%, and 16.0% at AAA in 2024'),
}


def mixshare(s, types):
    out = 0.0
    for part in str(s).split(', '):
        if ' ' in part:
            k, v = part.rsplit(' ', 1)
            if k in types:
                out += float(v.rstrip('%')) / 100
    return out


def main():
    g = pd.read_csv(os.path.join(D, '_targets_groups.csv'))
    g['zS'] = (g['Stuff+ (MLB ruler)'] - 100) / 8.2
    g['zC'] = ((g['Loc+ (MLB ruler)'] - 100) / 6.2 + (g['Command+ (MLB ruler)'] - 100) / 6.0) / 2
    g['si'] = g['Pitch mix (MLB+AAA)'].map(lambda s: mixshare(s, {'SI'}))
    g['brk'] = g['Pitch mix (MLB+AAA)'].map(lambda s: mixshare(s, {'SL', 'ST', 'CU', 'KC', 'SV', 'CS'}))
    g['fb'] = g['Pitch mix (MLB+AAA)'].map(lambda s: mixshare(s, {'FF', 'SI'}))
    starter = g['Starter depth'] == 'Y'
    power = (g['FB velo'] >= VELO) | (g['Stuff+ (MLB ruler)'] >= STUFF)
    small = g['Too small to judge'] == 'Y'

    def base(r):
        return (f"K% {r['K%']:.1f}, uBB% {r['uBB%']:.1f}, Stuff+ {r['Stuff+ (MLB ruler)']}, "
                f"Loc+ {r['Loc+ (MLB ruler)']}, Command+ {r['Command+ (MLB ruler)']}; "
                f"{int(r['BF (AA+)'])} BF, {int(r['Tracked pitches'])} tracked pitches")
    R = [
        ('Too small to judge', 'Under 100 BF at AA+ or under 200 tracked pitches', small,
         lambda r: base(r) + ' (reference only)'),
        ('Strike-throwing starter depth', f'Starter (5+ GS or 2.5+ IP per game) with uBB% under the MLB median ({BB50:.1f}%)',
         starter & (g['uBB%'] < BB50), lambda r: f"{int(r.GS)} GS in {int(r.G)} G; " + base(r)),
        ('Starter depth, walks or thin stuff', f'Starter with uBB% at or above the MLB median ({BB50:.1f}%)',
         starter, lambda r: f"{int(r.GS)} GS in {int(r.G)} G; " + base(r)),
        ('Low-slot lefties', 'Left-handed, arm angle under 30°', (g.Throws == 'L') & (g['Arm angle'] < 30),
         lambda r: f"arm angle {r['Arm angle']:.0f}°, FB {r['FB velo']:.1f}; " + base(r)),
        ('Power arms that throw strikes', f'FB {VELO:.1f}+ mph or Stuff+ {STUFF:.1f}+, uBB% under {BB75:.1f}% (MLB worst quartile)',
         power & (g['uBB%'] < BB75), lambda r: f"FB {r['FB velo']:.1f}; " + base(r)),
        ('Wild power arms', f'FB {VELO:.1f}+ mph or Stuff+ {STUFF:.1f}+, uBB% {BB75:.1f}% or more',
         power, lambda r: f"FB {r['FB velo']:.1f}; " + base(r)),
        ('Sidearm righties', 'Right-handed, arm angle under 25°', (g.Throws == 'R') & (g['Arm angle'] < 25),
         lambda r: f"arm angle {r['Arm angle']:.0f}°, mix {r['Pitch mix (MLB+AAA)']}; " + base(r)),
        ('Sinker-ballers', 'Sinker 30%+ of pitches', g.si >= .30,
         lambda r: f"SI {r.si:.0%}, GB% {r['GB%']:.1f} on {int(r.BIP)} BIP; " + base(r)),
        ('Veteran strike-throwers', f'32+ in 2027 and uBB% under the MLB median ({BB50:.1f}%) or command axis above average',
         (g['Age 2027'] >= 32) & ((g['uBB%'] < BB50) | (g.zC >= 0)), lambda r: f"age {r['Age 2027']}; " + base(r)),
        ('Breaking-ball-first relievers', 'More breaking balls than fastballs', g.brk > g.fb,
         lambda r: f"breaking {r.brk:.0%} vs fastballs {r.fb:.0%}; " + base(r)),
        ('Over-the-top arms', 'Arm angle over 50°', g['Arm angle'] > 50,
         lambda r: f"arm angle {r['Arm angle']:.0f}°, FB {r['FB velo']:.1f}; " + base(r)),
        ('Swing-and-miss, control problem', f'K% {K75:.1f}%+ (MLB upper quartile) and uBB% {BB75:.1f}%+',
         (g['K%'] >= K75) & (g['uBB%'] >= BB75), lambda r: base(r)),
        ('Swing-and-miss relievers', f'K% {K75:.1f}%+ (MLB upper quartile)', g['K%'] >= K75, lambda r: base(r)),
        ('Young arms', '26 or younger in 2027', g['Age 2027'] <= 26, lambda r: f"age {r['Age 2027']}; " + base(r)),
        ('Strike-throwing relievers', f'uBB% under the MLB median ({BB50:.1f}%) or command axis at or above MLB average',
         (g['uBB%'] < BB50) | (g.zC >= 0), lambda r: base(r)),
        ('Middle-relief filler', 'None of the above: no standout trait', pd.Series(True, index=g.index),
         lambda r: base(r)),
    ]
    g['Archetype'] = ''
    for name, rule, mask, _ in R:
        m = mask.fillna(False) & (g.Archetype == '')
        g.loc[m, 'Archetype'] = name
    g['Placement'] = '2026 line'
    g['History note'] = ''
    for mid, (arch, conf, note) in HISTORY.items():
        m = (g.mlbId == mid) & (g.Archetype == 'Too small to judge')
        if not m.any():
            sys.exit(f'{mid} is not in Too small to judge; recheck HISTORY')
        g.loc[m, 'Archetype'] = arch
        g.loc[m, 'Placement'] = f'Provisional, 2024-26 history ({conf} confidence)'
        g.loc[m, 'History note'] = note
    g['Overall'] = g.zS + g.zC
    pj = pd.read_csv(os.path.join(D, '_targets_projection.csv'))
    g = g.merge(pj[['mlbId', 'projRA9_AAA', 'projRA9_MLBeq', 'model', 'confidence', 'hpERA_AAA2026']], on='mlbId', how='left')
    if g.projRA9_AAA.isna().any():
        sys.exit(f'no projection for {g.Pitcher[g.projRA9_AAA.isna()].tolist()}; run targets_projection.py')
    h = ['<h1>Pitcher Targets: Narrow Archetypes, sorted by 2027 projection (2026-11-17)</h1>', '<h2>How to read this</h2><ul>']
    for x in [
        'Within each archetype, pitchers are SORTED BY THE 2027 PROJECTION, best first: projected RA9 on the AAA scale, with an MLB-equivalent (AAA plus 0.89, the 2026 level offset). The model is the free-agent projection plus an MLB-time flag for everyone and AAA hpERA for relievers, the two additions that improved the held-out backtest. Its honest skill is modest (within-role r about .31 with next-season runs), so treat close values as ties. Low confidence marks MLB-primary arms (outside the fit range; earlier work found their projections about twice too spread) and samples under 100 batters faced.',
        'Each of the 85 pitchers sits in exactly ONE archetype. The broad Trait Groups doc stays as it is; this is the narrow companion.',
        'A pitcher goes to the FIRST archetype below whose rule he meets, so the order matters. A starter goes to a starter group even if he is also a sinker-baller. The order is a convention. His other traits are in the Trait Groups Sheet.',
        f'Lines come from 2026 MLB pitchers with 500+ pitches: FB velo upper quartile {VELO:.1f} mph, Stuff+ upper quartile {STUFF:.1f}, K% upper quartile {K75:.1f}%, uBB% median {BB50:.1f}% and worst quartile {BB75:.1f}%. They are conventions.',
        'The 8 pitchers under the 2026 sample line are placed PROVISIONALLY from their 2024-2026 AA-and-up history (official lines, 2024-2025 Statcast velo, slot and mix, 2024-2025 AAA Stuff+ as support). Their lines are marked "provisional" with a confidence call. No 2024-2025 Loc+ or Command+ exists on the 2026 scale.',
        'Same data rules as before: AA and up only, matched by mlbId, grades on one MLB ruler, rates from official lines, uBB% without intentional walks. Under 100 BF at AA+ or 200 tracked pitches goes to Too small to judge. "small sample" marks under 400 tracked pitches or 150 BF.',
    ]:
        h.append(f'<li>{html.escape(x)}</li>')
    h.append('</ul>')
    counts = []
    for name, rule, _, why in R:
        s = g[g.Archetype == name].sort_values('projRA9_AAA')
        counts.append((name, len(s)))
        if not len(s):
            continue
        h.append(f'<h2>{html.escape(name)} ({len(s)})</h2><p><i>{html.escape(rule)}</i></p><ul>')
        for _, r in s.iterrows():
            flag = ', small sample' if (r['Tracked pitches'] < 400 or r['BF (AA+)'] < 150) and name != 'Too small to judge' else ''
            proj = (f"Proj. 2027 RA9 {r.projRA9_AAA:.2f} AAA / {r.projRA9_MLBeq:.2f} MLB-eq."
                    + ('' if r.confidence == 'Normal' else f" ({r.confidence})") + ' ')
            if r['History note']:
                h.append(f"<li><b>{html.escape(r.Pitcher)}</b> ({r.Throws}HP, {r['Age 2027']}, {r['Org (folder)']}): "
                         f"{html.escape(proj)}<i>{html.escape(r.Placement)}</i>. {html.escape(r['History note'])}. "
                         f"2026 AA+ only: {r['BF (AA+)']} BF, {r['Tracked pitches']} tracked pitches.</li>")
            else:
                h.append(f"<li><b>{html.escape(r.Pitcher)}</b> ({r.Throws}HP, {r['Age 2027']}, {r['Org (folder)']}): "
                         f"{html.escape(proj)}{html.escape(why(r))}{flag}.</li>")
        h.append('</ul>')
    h.insert(3, '<p><b>Archetypes and counts:</b> ' + '; '.join(f'{n} {c}' for n, c in counts if c) + '.</p>')
    with open(os.path.join(D, '_targets_archetypes_doc.html'), 'w') as f:
        f.write('<html><body>' + '\n'.join(h) + '</body></html>')
    order = {n: i for i, (n, *_ ) in enumerate(R)}
    out = g.assign(_o=g.Archetype.map(order)).sort_values(['_o', 'projRA9_AAA'])
    out['Proj RA9 2027 (AAA)'] = out.projRA9_AAA.round(2)
    out['Proj RA9 2027 (MLB-eq)'] = out.projRA9_MLBeq.round(2)
    out['AAA hpERA 2026 (AAA pool)'] = out.hpERA_AAA2026.round(2)
    out['Projection model'] = out.model
    out['Projection confidence'] = out.confidence
    keep = ['Archetype', 'Proj RA9 2027 (AAA)', 'Proj RA9 2027 (MLB-eq)', 'Projection confidence', 'Placement', 'History note', 'Pitcher', 'mlbId', 'Org (folder)', 'Age 2027', 'Throws', 'K%', 'uBB%', 'K-BB%',
            'Stuff+ (MLB ruler)', 'Loc+ (MLB ruler)', 'Command+ (MLB ruler)', 'FB velo', 'Arm angle', 'GB%',
            'Pitch mix (MLB+AAA)', 'BF (AA+)', 'Tracked pitches', 'G', 'GS', 'MLB_BF', 'AAA hpERA 2026 (AAA pool)',
            'Projection model', 'Groups', 'Cards']
    out[keep].rename(columns={'Groups': 'Broad trait groups', 'MLB_BF': 'MLB BF 2026'}).to_csv(
        os.path.join(D, '_targets_archetypes.csv'), index=False)
    for n, c in counts:
        print(f'{n:36s} {c:3d}  ' + ', '.join(g[g.Archetype == n].Pitcher))


if __name__ == '__main__':
    main()

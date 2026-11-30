"""Sort the PitcherTargets pitchers into profiles (per Wally 2026-11-17: one primary profile plus
tags, every grade on the MLB ruler). Reads data/_milb_fa/_targets_table.csv.

Axes, in MLB standard deviations (SDs of 2026 MLB pitchers with 500+ pitches):
  stuff   = (Stuff+ - 100) / 8.2
  command = mean of (Loc+ - 100) / 6.2 and (Command+ - 100) / 6.0
Profiles (the cut is MLB average on each axis; a convention, no objective sets it):
  Complete              stuff >= 0 and command >= 0
  Stuff over command    stuff >= 0 > command
  Command over stuff    command >= 0 > stuff
  Results over grades   both below 0, K-BB% >= 17.7% (MLB upper quartile, 500+ pitches)
  Fringe                both below 0, K-BB% under 17.7%
  Too small to grade    under 100 BF at AA+ (K-BB% break-even, card_min_breakeven) or under 200
                        tracked pitches (Command+ split-half r crosses .5 near 200,
                        targets_grade_reliability.py)
Small-sample flag: under 400 tracked pitches (Command+ r .73) or under 150 BF. Convention.

    python3 scripts/research/milb_fa/targets_sort.py
Writes data/_milb_fa/_targets_sorted.csv and _targets_doc.html.
"""
import os, html
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', '_milb_fa')
SD_S, SD_L, SD_C = 8.2, 6.2, 6.0
KBB_HI = 0.177
ORDER = ['Complete', 'Stuff over command', 'Command over stuff', 'Results over grades', 'Fringe',
         'Too small to grade']


def pct(x, d=1):
    return '' if pd.isna(x) else f'{100 * x:.{d}f}%'


def g(x):
    return '' if pd.isna(x) else f'{x:.0f}'


def ip(outs):
    if pd.isna(outs):
        return ''
    o = int(outs)
    return f'{o // 3}.{o % 3}'


def main():
    t = pd.read_csv(os.path.join(D, '_targets_table.csv'))
    t['zS'] = (t.Stuff - 100) / SD_S
    t['zC'] = pd.concat([(t.Loc - 100) / SD_L, (t.Cmd - 100) / SD_C], axis=1).mean(axis=1)
    small_bf = t.BF < 100
    small_tr = t.pitches < 200

    def prof(r):
        if r.BF < 100 or r.pitches < 200:
            return 'Too small to grade'
        if r.zS >= 0 and r.zC >= 0:
            return 'Complete'
        if r.zS >= 0:
            return 'Stuff over command'
        if r.zC >= 0:
            return 'Command over stuff'
        return 'Results over grades' if r['K-BB%'] >= KBB_HI else 'Fringe'
    t['Profile'] = t.apply(prof, axis=1)
    t['Role'] = np.where((t.GS >= 5) & (t.GS / t.G >= 0.4), 'SP', 'RP')

    def tags(r):
        out = [r.Role]
        if r.age2027 <= 25.99:
            out.append('Young (25 or under)')
        elif r.age2027 >= 32:
            out.append('Veteran (32+)')
        if r.armAngle < 25:
            out.append(f'Low slot ({r.armAngle:.0f}°)')
        elif r.armAngle > 55:
            out.append(f'High slot ({r.armAngle:.0f}°)')
        if r.extension >= 7:
            out.append(f'Long extension ({r.extension:.1f} ft)')
        if r.MLB_BF > 0:
            out.append(f'MLB 2026 ({int(r.MLB_BF)} BF)')
        if r.Profile != 'Too small to grade' and (r.pitches < 400 or r.BF < 150):
            out.append('Small sample')
        return ', '.join(out)
    t['Tags'] = t.apply(tags, axis=1)

    def levels(r):
        p = []
        for l in ('MLB', 'AAA', 'AA'):
            if r[f'{l}_BF'] > 0:
                p.append(f"{l} {int(r[f'{l}_BF'])} BF / {ip(r[f'{l}_outs'])} IP, K-BB {pct(r[f'{l}_K%'] - r[f'{l}_BB%'])}")
        return '; '.join(p)
    t['Levels'] = t.apply(levels, axis=1)

    def reason(r):
        grades = (f"Stuff+ {g(r.Stuff)}, Loc+ {g(r.Loc)}, Command+ {g(r.Cmd)} on {int(r.pitches)} tracked pitches")
        line = f"K-BB% {pct(r['K-BB%'])} (K {pct(r['K%'])}, uBB {pct(r['BB%'])}) on {int(r.BF)} BF"
        p = r.Profile
        if p == 'Too small to grade':
            why = []
            if r.BF < 100:
                why.append(f'{int(r.BF)} BF at AA+')
            if r.pitches < 200:
                why.append(f'{int(r.pitches)} tracked pitches')
            return f"Under the line ({', '.join(why)}). For reference only: {grades}; {line}."
        if p == 'Complete':
            head = 'Both axes at or above MLB average'
        elif p == 'Stuff over command':
            head = f'Stuff {r.zS:+.1f} SD, command {r.zC:+.1f} SD'
        elif p == 'Command over stuff':
            head = f'Command {r.zC:+.1f} SD, stuff {r.zS:+.1f} SD'
        elif p == 'Results over grades':
            head = f'Grades below MLB average (stuff {r.zS:+.1f}, command {r.zC:+.1f} SD), results in the MLB top quarter'
        else:
            head = f'Stuff {r.zS:+.1f} SD, command {r.zC:+.1f} SD, K-BB% under the MLB top quarter'
        near = ' Near a cut line (within 0.2 SD).' if min(abs(r.zS), abs(r.zC)) < 0.2 else ''
        return f"{head}. {grades}; {line}. FB {r.fbVelo:.1f} mph.{near}".replace('+-', '-')
    t['Reason'] = (t.apply(reason, axis=1).str.replace(r'\+(\d)', r'\1', regex=True)
                   .str.replace('-0.0 SD', '0.0 SD').str.replace('-0.0,', '0.0,'))
    t['Overall'] = t.zS + t.zC
    t['_o'] = t.Profile.map({p: i for i, p in enumerate(ORDER)})
    t = t.sort_values(['_o', 'Overall'], ascending=[True, False])
    cols = {'Profile': 'Profile', 'name': 'Pitcher', 'mlbId': 'mlbId', 'org': 'Org (folder)',
            'age2027': 'Age 2027', 'hand': 'Throws', 'Tags': 'Tags', 'Reason': 'Reason',
            'Stuff': 'Stuff+ (MLB ruler)', 'Loc': 'Loc+ (MLB ruler)', 'Cmd': 'Command+ (MLB ruler)',
            'zS': 'Stuff axis (SD)', 'zC': 'Command axis (SD)', 'K%': 'K%', 'BB%': 'uBB%', 'K-BB%': 'K-BB%',
            'BF': 'BF (AA+)', 'pitches': 'Tracked pitches', 'Levels': 'Levels 2026',
            'fbVelo': 'FB velo', 'armAngle': 'Arm angle', 'extension': 'Extension', 'swStr': 'SwStr%',
            'AAA_StuffAAA': 'AAA Stuff+ (AAA ruler)', 'AAA_LocAAA': 'AAA Loc+ (AAA ruler)', 'cards': 'Cards'}
    out = t[list(cols)].rename(columns=cols)
    out['Age 2027'] = np.floor(out['Age 2027']).astype(int)
    for c in ['Stuff+ (MLB ruler)', 'Loc+ (MLB ruler)', 'Command+ (MLB ruler)', 'AAA Stuff+ (AAA ruler)',
              'AAA Loc+ (AAA ruler)']:
        out[c] = (out[c] + 0.5).apply(np.floor).astype('Int64')   # half up, the + display rule
    for c in ['Stuff axis (SD)', 'Command axis (SD)', 'FB velo', 'Arm angle', 'Extension']:
        out[c] = out[c].round(1)
    for c in ['K%', 'uBB%', 'K-BB%', 'SwStr%']:
        out[c] = (100 * out[c]).round(1)
    out.to_csv(os.path.join(D, '_targets_sorted.csv'), index=False)
    print(out.Profile.value_counts().reindex(ORDER).to_string())
    for p in ORDER:
        s = t[t.Profile == p]
        print(f'\n== {p} ({len(s)})')
        for _, r in s.iterrows():
            print(f'  {r["name"]} ({int(r.age2027)}, {r.Tags}) {r.Reason}')
    write_doc(t)
    return t


INTRO = [
    'Every pitcher in the PitcherTargets folder (85 pitchers, 96 cards), sorted by profile. Each pitcher was matched by mlbId; the card name only located the id, and every id was checked against the MLB Stats API name and last 2026 club.',
    'All grades read on ONE MLB ruler (100 = MLB average), pitch-weighted across his 2026 MLB and AAA pitches, so an MLB arm and an AAA arm compare directly. The AAA cards read on the AAA ruler, so their printed grades run about 3 to 7 Stuff+ points higher than the values here. The Sheet carries both.',
    'Stuff axis = Stuff+ in MLB standard deviations (SD 8.2). Command axis = the mean of Loc+ (SD 6.2) and Command+ (SD 6.0) in MLB standard deviations. SDs come from 2026 MLB pitchers with 500+ pitches. The profile cut is MLB average (0) on each axis, a convention.',
    'K%, uBB% and K-BB% are official 2026 lines at MLB, AAA and AA combined (MLB Stats API, regular season). uBB% leaves out intentional walks. Single-A and below are ignored. AA has no pitch tracking, so AA innings count in the rates but not in the grades.',
    'Results over grades = both axes below average with K-BB% of 17.7% or better (the MLB upper quartile).',
    'Sample lines. Too small to grade: under 100 batters faced at AA+ (where K-BB% becomes half signal) or under 200 tracked pitches (where Command+ split-half reliability crosses .5; Stuff+ is .97 at 100 pitches and Loc+ .59). Small sample tag: under 400 tracked pitches (Command+ reliability .73) or under 150 batters faced. These lines are conventions set on the measured curves.',
    'Tags: role (SP when 5+ starts and starts are 40%+ of games), age in 2027 (25 or under, 32 or over), arm slot (under 25 degrees low, over 55 high), extension 7.0 ft or more, 2026 MLB time.',
    'Within each profile, pitchers are listed by the sum of the two axes, best first. AAA Command+ and arm angle use corpus pitch tags, not the NEW-tab re-tags, so a per-type grade can differ a little from a card.',
]


def write_doc(t):
    h = ['<h1>Pitcher Targets: Profiles (2026-11-17)</h1>', '<h2>How to read this</h2>', '<ul>']
    h += [f'<li>{html.escape(x)}</li>' for x in INTRO] + ['</ul>']
    h.append('<p><b>Counts:</b> ' + ', '.join(f'{p} {int((t.Profile == p).sum())}' for p in ORDER) + '.</p>')
    for p in ORDER:
        s = t[t.Profile == p]
        h.append(f'<h2>{html.escape(p)} ({len(s)})</h2><ul>')
        for _, r in s.iterrows():
            h.append(f"<li><b>{html.escape(r['name'])}</b> ({r.hand}HP, {int(r.age2027)} in 2027, {html.escape(r.org)}, "
                     f"mlbId {r.mlbId}). <i>{html.escape(r.Tags)}</i>. {html.escape(r.Reason)} "
                     f"Levels: {html.escape(r.Levels)}.</li>")
        h.append('</ul>')
    with open(os.path.join(D, '_targets_doc.html'), 'w') as f:
        f.write('<html><body>' + '\n'.join(h) + '</body></html>')


if __name__ == '__main__':
    main()

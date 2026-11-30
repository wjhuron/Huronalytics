"""Render every card in data/_milb_fa/card_targets.csv and file them for Wally
(2026-11-09): ~/Downloads/MiLB FA Cards 2026/{Pitchers,Hitters}/. A player with an
AAA and an MLB card gets his own folder holding both; a player with one card gets
the file only.

  AAA card: the 2026 MiLB corpus, AAA regular season, ranked and graded against AAA
            (pitchers: --aaa-ruler; hitters: the AAA ruler applies itself on a corpus AAA card)
  MLB card: the season leaderboard path, ranked against MLB
Both are the social card (the settings-block default). Runs one chunk at a time,
never in parallel (the corpus is heavy on this machine). A name shared by two corpus
players renders alone with --milb-player-id. Each rendered AAA card's printed MLB ID
is checked against the target id; a mismatch or a missing card is reported, never filed.

    .venv/bin/python scripts/research/milb_fa/render_fa_cards.py [main] [stuff] [--file]
"""
import os
import re
import shutil
import subprocess
import sys
import unicodedata

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', '_milb_fa')
OUT = os.path.expanduser('~/Downloads/MiLB FA Cards 2026')
WORK = os.path.join(D, '_card_work')
PY = os.path.join(ROOT, '.venv', 'bin', 'python')
RUN = os.path.join(ROOT, 'scripts', 'research', 'milb_fa', 'run_card.py')
CHUNK = 20
BASE = {'social': True, 'start_date': None, 'end_date': None, 'team': ''}
CFG = {
    ('pitcher', 'AAA'): dict(BASE, milb_corpus=True, milb_scope='regular', milb_levels='AAA', aaa_ruler=True),
    ('pitcher', 'MLB'): dict(BASE, milb_corpus=False, aaa_ruler=False),
    ('hitter', 'AAA'): dict(BASE, milb_corpus=True, milb_scope='regular', milb_levels='AAA'),
    ('hitter', 'MLB'): dict(BASE, milb_corpus=False),
}


def slug(name):
    s = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    return re.sub(r'[^A-Za-z0-9]', '', s).lower()


def display(name):
    last, _, first = name.partition(', ')
    return f'{first} {last}'.strip() if first else name


def render(side, level, batch, outdir, pid=None):
    import json
    names = '; '.join(batch.name)
    cmd = [PY, RUN, side, json.dumps(CFG[(side, level)]),
           '--pitchers' if side == 'pitcher' else '--hitters', names, '--output-dir', outdir]
    if pid is not None:
        cmd += ['--milb-player-id', str(pid)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    log = p.stdout + p.stderr
    with open(os.path.join(WORK, 'render.log'), 'a') as f:
        f.write(f'\n===== {side} {level}: {names}\n{log}')
    return p.returncode, log


def render_tier(t, tier, problems):
    """Render one tier's cards into _card_work/<side>_<level>[_stuff]/. Returns made rows."""
    made = []
    for side, level in CFG:
        sub = t[(t.side == side) & (t.level == level) & (t.tier == tier)].reset_index(drop=True)
        if not len(sub):
            continue
        outdir = os.path.join(WORK, f'{side}_{level}' + ('' if tier == 'main' else '_stuff'))
        shutil.rmtree(outdir, ignore_errors=True)
        os.makedirs(outdir)
        solo, many = sub[sub.dupe_name], sub[~sub.dupe_name]
        jobs = [(many.iloc[i:i + CHUNK], None) for i in range(0, len(many), CHUNK)]
        jobs += [(solo.iloc[[i]], solo.mlbId.iloc[i]) for i in range(len(solo))]
        for k, (batch, pid) in enumerate(jobs):
            rc, log = render(side, level, batch, outdir, pid)
            print(f'{tier} {side} {level} job {k + 1}/{len(jobs)}: rc {rc}, {len(batch)} names', flush=True)
            if level == 'AAA' and side == 'pitcher':
                seen = {int(m) for m in re.findall(r'MLB ID: (\d+)', log)}
                for _, r in batch.iterrows():
                    if r.mlbId not in seen:
                        problems.append((tier, side, level, r['name'], 'printed MLB ID does not match the target id'))
    return made


def collect(t, problems):
    """Match every target to exactly one rendered file."""
    made = []
    for (side, level, tier), sub in t.groupby(['side', 'level', 'tier']):
        outdir = os.path.join(WORK, f'{side}_{level}' + ('' if tier == 'main' else '_stuff'))
        files = os.listdir(outdir) if os.path.isdir(outdir) else []
        for _, r in sub.iterrows():
            sl = slug(r['name'])
            hit = [f for f in files if sl in slug(f)]
            if len(hit) != 1:
                problems.append((tier, side, level, r['name'], f'{len(hit)} files match'))
                continue
            made.append(dict(side=side, level=level, tier=tier, mlbId=r.mlbId, name=r['name'],
                             sample=r['sample'], src=os.path.join(outdir, hit[0])))
    return pd.DataFrame(made)


def ip_text(outs):
    return f'{int(outs) // 3}.{int(outs) % 3} IP'


def file_all(m, t, wipe=True):
    """File the rendered cards. Every stuff-only card goes under 'Stuff only (under 20 IP)'
    (per Wally 2026-11-09: obvious it is a small sample), every main card under the side's
    folder. Within each of those, a player with two cards there gets his own folder.
    Layout comes from the FULL target list t, so it does not move when a card arrives later."""
    if wipe and os.path.isdir(OUT):
        shutil.rmtree(OUT)
    n_cards = t.groupby(['side', 'tier', 'mlbId']).size()
    for _, r in m.iterrows():
        top = os.path.join(OUT, 'Pitchers' if r.side == 'pitcher' else 'Hitters')
        if r.tier == 'stuff':
            top = os.path.join(top, 'Stuff only (under 20 IP)')
        dn = display(r['name'])
        dest_dir = os.path.join(top, dn) if n_cards[(r.side, r.tier, r.mlbId)] > 1 else top
        os.makedirs(dest_dir, exist_ok=True)
        tag = f' ({ip_text(r["sample"])})' if r.tier == 'stuff' else ''
        shutil.copy2(r.src, os.path.join(dest_dir, f'{dn} - {r.level}{tag}.png'))
    if wipe:
        m.to_csv(os.path.join(WORK, 'filed.csv'), index=False)


def main():
    t = pd.read_csv(os.path.join(D, 'card_targets.csv'))
    os.makedirs(WORK, exist_ok=True)
    problems = []
    tiers = [a for a in sys.argv[1:] if a in ('main', 'stuff')]
    for tier in tiers:
        render_tier(t, tier, problems)
    m = collect(t, problems)
    if '--file' in sys.argv:
        file_all(m, t)
    print(f'{len(m)} of {len(t)} cards matched; {len(problems)} problems')
    for p in problems:
        print('  PROBLEM', p)


if __name__ == '__main__':
    main()

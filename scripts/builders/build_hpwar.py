"""build_hpwar.py: write data/hpwar_projections.json, the static input behind the site's hpWAR columns.

hpWAR is the PROJECTED sibling of hdWAR (the site label of the descriptive hWAR): wins above
replacement projected 1, 3 and 5 seasons past BASE, as a RATE.
  hitters    per 600 PA, neutral park (projections_hitters.csv WAR600_*)
  pitchers   per 180 IP if his BASE start share is .5 or more (SP180), else per 60 IP (RP60)
             (projections_pitchers.csv WAR180_SP_* / WAR60_RP_*)
Rochester and other Triple-A rows get nothing (per Wally 2026-10-02): the Triple-A bridges are weak.

hpWARtot (2026-10-07) is the one-season TOTAL: hpWAR times projected playing time (hpWAR_pt, IP or PA
in 2027, from the two-part model in scripts/research/projection/pt_backtest.py; zero playing time counts, so injury and
demotion risk are inside it), over the unit's IP or PA. Next season only (per Wally).
A pitcher's total reads his BASE start share, not the unit (2026-11-05, pit_role_rep_test.py): RA9 and replacement interpolate between
the reliever and starter roles. Start-share totals beat the cut on swingmen, r +.09 (SE .03, 4/4), and halve the cut's bias, which ran
-.43 WAR at share .2-.5 and +.17 at .5-.8. The rate and the unit keep the .5 cut.

Method, backtests and limits: scripts/research/projection/project_players.py and the methods doc
(Google Doc "Huronalytics hWAR audit and projection model: methods (2026-10-02)"). In short: three
seasons of history regressed to league (four for batting), xwOBA/wOBA 75/25 for batting, Stuff+ and exit velocity allowed in the pitcher level,
measured aging, a coherent 3/5-year chain; projections of ACTUAL results, conditional on the player
still playing. Ages past the data's support (hitters 38+, pitchers 39+) are flagged per horizon.

The projection does not move during a season unless rebuilt, so the file is static and committed;
process_data merges it by mlbId every run (pipeline/process_data.py, apply_hpwar).
Rebuild once a season is complete:
    python3 scripts/research/projection/pull_season_lines.py
    python3 scripts/research/projection/pull_savant_history.py
    python3 scripts/research/projection/pull_frv_history.py
    python3 scripts/research/projection/pull_park_history.py
    python3 scripts/research/projection/stuff_2026_sidecar.py    # the base season's held-out Stuff+; project_players stops without it
After a Stuff+ design change (v18, 2026-11-18), rebuild the Stuff+ history first, all on the gate's shipped design:
    python3 scripts/research/era/era_stuff_loso_v2.py              # data/_era_internal_stuff.json, 2021-2025
    python3 scripts/research/projection/stuff_2026_sidecar.py
    python3 scripts/research/projection/pit_stuff_clean_build.py   # move data/_proj/_stuff_clean.json aside first: the build resumes from it
    python3 scripts/builders/build_hpwar.py          # runs project_players.py, then writes the JSON

Usage: python3 scripts/builders/build_hpwar.py
"""
import csv
import json
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJ = os.path.join(ROOT, 'scripts', 'research', 'projection')
sys.path.insert(0, PROJ)
import project_players  # noqa: E402
import pt_backtest  # noqa: E402

OUT = os.path.join(ROOT, 'data', 'hpwar_projections.json')
HORIZONS = {1: 'hpWAR', 3: 'hpWAR3', 5: 'hpWAR5'}
UNIT_PT = {'PA600': 600.0, 'SP180': 180.0, 'RP60': 60.0}
SP_SHARE = 0.5     # role cut for the pitcher unit; a convention (a starter is a pitcher who mostly starts)
# Below BOTH minimums the rate columns stay blank on the site and the total stays (per Wally 2026-11-03). A display convention,
# not a measured result: a full-season rate reads as a forecast for a player with almost no sample (Blake Hunt, Joey Estes). The
# second minimum keeps a hurt regular such as Corbin Burnes. The rates stay in this file, so the rundown tables can still read them.
# Free-agent hitters (2026-11-28, per Wally: whole site, one season only). A hitter who reached free agency comes in under his
# one-season projection: -.0061 wOBA with age, experience and season controls (SE .0020, 5 of 6 classes; fa_class_calibration.py,
# re-measured after the catcher term at -.0061, fa_gap_catcher_term.py). By horizon (fa_gap_horizons.py): -.0071 (SE .0018) at one
# season, -.0032 (SE .0025) at three, +.0093 (SE .0067) at five, so hpWAR and the total take it and hpWAR3 / hpWAR5 do not.
# The SITE applies it, not this file (2026-11-28, per Wally: a change to the free-agent list must not need a pipeline run). This
# file and the leaderboard rows hold the UNCORRECTED hpWAR and total; the file's top-level `faHitAdj` (WAR per 600 PA) reaches
# metadata.hpwarMeta through apply_hpwar, and js/data.js (applyFreeAgentHitterAdj) subtracts it for every hitter on
# data/free_agents.json when the hitter rows load. A reader of this file or of a leaderboard JSON sees the uncorrected value.
# The one home of the constant: fa_rundown_table.py imports it.
FA_HIT_WOBA = -0.0060
LOW_PA_BASE, LOW_PA_HIST = 100, 300      # hitters: PA in BASE, PA in the batting history (BASE-3..BASE)
LOW_IP_BASE, LOW_IP_HIST = 30, 200       # pitchers: IP in BASE, IP in BASE-2..BASE


def num(v):
    return None if v in (None, '') else float(v)


def add_total(rec, pt):
    """hpWAR_pt (projected 2027 IP or PA) and hpWARtot = hpWAR x pt / unit. A player outside the
    playing-time pool keeps the rate and gets no total, never a zero."""
    if pt is None or rec['hpWAR'] is None:
        rec['pt'] = rec['tot'] = None
        return
    rec['pt'] = round(pt, 1)
    rec['tot'] = round(rec['hpWAR'] * pt / UNIT_PT[rec['unit']], 2)


def main():
    project_players.main()
    base = project_players.BASE
    P = project_players.P
    hitters, pitchers = {}, {}
    meta = json.load(open(os.path.join(ROOT, 'data', 'metadata_rs.json')))
    war, rpw = meta['eraPlusConstants']['war'], meta['hwarConstants']['rpw']
    pt = {'hitters': pt_backtest.project('hit', base), 'pitchers': pt_backtest.project('pit', base)}
    with open(os.path.join(ROOT, 'data', 'free_agents.json')) as f:
        fa_ids = {str(e['mlbId']) for e in json.load(f)['players']}
    fa_adj = FA_HIT_WOBA / meta['hwarConstants']['wobaScale'] * 600 / rpw
    n_fa_hit = 0
    for r in csv.DictReader(open(os.path.join(P, 'projections_hitters.csv'))):
        rec = {key: num(r.get(f'WAR600_{base + h}')) for h, key in HORIZONS.items()}
        if all(v is None for v in rec.values()):
            continue
        if r['mlbId'] in fa_ids and rec['hpWAR'] is not None:
            n_fa_hit += 1            # counted only: the site applies the correction
        rec['unit'] = 'PA600'
        rec['low'] = num(r.get('pa_2026')) < LOW_PA_BASE and num(r.get('pa_2024_26')) < LOW_PA_HIST
        rec['thin'] = r.get('thin_age_support') or ''
        add_total(rec, pt['hitters'].get(int(r['mlbId'])))
        hitters[r['mlbId']] = rec
    print(f'free-agent hitter correction ({FA_HIT_WOBA} wOBA = {fa_adj:+.3f} WAR per 600 PA, one season only), applied by the site: '
          f'{n_fa_hit} hitters on the list today')
    if n_fa_hit < 50:
        raise RuntimeError(f'hpWAR build: only {n_fa_hit} free-agent hitters matched; data/free_agents.json is short. Rebuild it with scripts/builders/build_free_agents.py.')
    # A free agent with a stated SP role (ROLE_SP in build_free_agents.py, per Wally 2026-11-28) is projected as a full
    # starter: the SP180 unit and a start share of 1 in the total.
    with open(os.path.join(ROOT, 'data', 'free_agents.json')) as f:
        stated_sp = {i for i, role in json.load(f)['statedRoles'].items() if role == 'SP'}   # on the list or not
    # His innings too (2026-11-28, per Wally): the playing-time model reads a swingman's base season and does not know the stated
    # role, so it ran 32 to 40 IP low on swingmen who did start the next season (pt_stated_starter.py). The chance he pitches at
    # all stays in, so the total still carries the risk of zero innings.
    stated_ip = pt_backtest.project_stated_starters(base, {int(i) for i in stated_sp})
    n_stated = 0
    for r in csv.DictReader(open(os.path.join(P, 'projections_pitchers.csv'))):
        share = num(r.get('gs_share_2026'))
        if share is None:
            continue                     # no BASE season: no leaderboard row to carry it
        if r['mlbId'] in stated_sp:
            share = 1.0
            n_stated += 1
        sp = share >= SP_SHARE
        rec = {key: num(r.get(f'WAR180_SP_{base + h}' if sp else f'WAR60_RP_{base + h}')) for h, key in HORIZONS.items()}
        rec['unit'] = 'SP180' if sp else 'RP60'
        rec['low'] = num(r.get('ip_2026')) < LOW_IP_BASE and num(r.get('ip_2024_26')) < LOW_IP_HIST
        rec['thin'] = r.get('thin_age_support') or ''
        ip = pt['pitchers'].get(int(r['mlbId']))
        if r['mlbId'] in stated_sp:
            if int(r['mlbId']) not in stated_ip:
                raise RuntimeError(f"hpWAR build: stated starter {r['mlbId']} is not in the playing-time pool; check ROLE_SP in build_free_agents.py")
            ip = stated_ip[int(r['mlbId'])]
        add_total(rec, ip)
        if rec['pt'] is not None and rec['hpWAR'] is not None:
            ra = num(r['RA9_RP_2027']) + share * (num(r['RA9_SP_2027']) - num(r['RA9_RP_2027']))
            repl = war['replRp'] + share * (war['replSp'] - war['replRp'])
            rec['share'] = round(share, 3)
            rec['tot'] = round(((war['lgRA9'] - ra) / rpw + repl) * ip / 9, 2)
        if r['mlbId'] in stated_sp:
            rec['roleStated'] = 'SP'
        pitchers[r['mlbId']] = rec
    print(f'stated SP role (free_agents.json): {n_stated} of {len(stated_sp)} pitchers projected as starters')
    n_tot = {s: sum(v['tot'] is not None for v in d.values()) for s, d in (('hitters', hitters), ('pitchers', pitchers))}
    if n_tot['hitters'] < 0.9 * len(hitters) or n_tot['pitchers'] < 0.9 * len(pitchers):
        raise RuntimeError(f'hpWAR build: totals for only {n_tot} of {len(hitters)} hitters / {len(pitchers)} pitchers; '
                           f'the playing-time pool does not cover the projection pool. Check pt_backtest.py inputs.')
    if len(hitters) < 300 or len(pitchers) < 300:
        raise RuntimeError(f'hpWAR build: {len(hitters)} hitters / {len(pitchers)} pitchers; the projection inputs are '
                           f'incomplete. Re-run the pulls listed in this file docstring.')
    out = {'base': base, 'targets': {key: base + h for h, key in HORIZONS.items()}, 'built': date.today().isoformat(),
           'spShare': SP_SHARE, 'faHitAdj': round(fa_adj, 3), 'hitters': hitters, 'pitchers': pitchers}
    tmp = OUT + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, separators=(',', ':'), sort_keys=True)
    os.replace(tmp, OUT)
    print(f"rates hidden below the sample minimums: {sum(v['low'] for v in hitters.values())} of {len(hitters)} hitters, "
          f"{sum(v['low'] for v in pitchers.values())} of {len(pitchers)} pitchers")
    print(f'wrote {os.path.relpath(OUT, ROOT)}: {len(hitters)} hitters, {len(pitchers)} pitchers '
          f'({sum(1 for v in pitchers.values() if v["unit"] == "SP180")} SP180)')


if __name__ == '__main__':
    main()

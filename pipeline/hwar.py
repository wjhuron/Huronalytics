"""hwar.py — position-player hWAR: batting, baserunning, fielding, positional and replacement runs.

    hWAR = (hBatRuns + hBsrRuns + hFldRuns + hPosRuns + hReplRuns) / RPW
    RPW  = 4 r / (2 r)^WAR_PYTH_EXP with r = lgRA9, the season constant pitcher hWAR uses

BASERUNNING (hBsrRuns) = Savant Baserunning Run Value (extra-base advancement + steal
    attempts, tracking-based, fetch_baserunning_runs) + double-play runs: expected DP cost at the league rate over his
    opportunities minus his actual DP cost, where an opportunity is a PA with a runner on
    first and fewer than two outs and the cost of a GIDP is what the SECOND out and the
    erased runner take beyond an ordinary out in that base-out state, from the published
    24-state run-expectancy table (RE24, Tango 2010-2015; a labeled convention, the state mix
    is measured). Savant's own delta_run_exp cannot price it: on 2021-2025 it reads a GIDP at
    -.33 against -.30 for a force out, one out's worth, so it is not used here.
    A runner Savant does not list (2026-09-14: 239 listed of about 780 hitters; the listing
    minimum is on N_runner_moved, which counts ADVANCES, so slow high-OBP hitters fall under
    it and scored 0 until this date) is FILLED from his sprint speed and times on base:
        fill = k x (a + b x sprint) x TOB
    a, b: BRV per advance on sprint speed, fit each run on the listed runners (2026: -0.713 +
    0.0258 x sprint, n 255, r .66; slope of actual on predicted .93); TOB = H + BB + HBP
    (_tob, compute_hitter_stats); k: one scale solved so listed BRV + fills = 0 over the MLB
    pool, because Savant's metric is zero-sum over ALL runners (listed +98 in 2026, so the
    unlisted must carry about -98; three ways to turn a per-advance rate into a season
    total disagreed on the total, -52 to -198, and the zero-sum property is the one outside
    check). The shape is measured, the scale is a property; k = 0.298 advances per time on
    base in 2026. A prior, not a measurement: it explains 44% of the variance among listed
    runners, and the listed are faster (27.7 vs 27.1 ft/s) and play more than the unlisted.
    Guards (HWAR_BSR_FIT_*): fewer than 100 listed runners with a sprint speed, a non-positive
    slope, r under .4, or a k that is not positive freeze the last measured fit / scale and
    say so. No sprint speed: 0, counted. No shrink: a regression prediction is already the
    conditional mean.
FIELDING (hFldRuns) = Savant Fielding Run Value total (range, arm, double play, framing,
    blocking, throwing; fetch_fielding_runs with min=1, 635 fielders in 2026), 0 when unlisted.
POSITIONAL (hPosRuns) = innings by position (MLB API, fetch_fielding_innings; a DH game counts
    nine innings) x pos_adj / 1458, where pos_adj keeps fWAR's ORDER (HWAR_POS_ADJ, the values per
    162 games) with its SPREAD compressed to HWAR_POS_SPREAD around the season's innings-weighted
    center: pos_adj_X = center + HWAR_POS_SPREAD x (fWAR_X - center). The center is the mean of the
    fWAR table over the league's innings by position, so the league positional sum, and with it
    the replacement pin, does not move. Measured 2026-09-14 (hwar_positional.py, _sweep.py): fWAR's
    values are Tango's 2000s position-switcher design plus judgment; two designs on 2016-2026 data
    both read the spectrum compressed. The same-fielder design (Savant range runs at each position,
    2023-2026) reads a slope of 0.11 on fWAR, flat across its innings gate (0.07-0.13 for 50-200
    innings; 0.28 pre-ban) but a FLOOR, because players are placed where they can play; the bench-bat
    design (batting runs of the non-regulars by primary position, 2021-2026) reads 0.57 with an
    interior plateau 0.52-0.61 over its bench definition (top 15-35 per position) before the bench
    thins, and Tango's 2026 primer reads the infield-outfield gap at about half its old size. The
    per-position values of either design are not stable (SS 2.7-7.6 across the plateau), only the
    slope is, so the order stays fWAR's and one parameter moves. A labeled convention: 0.57 is the
    plateau mean, not an optimum. 2026: C 6.1, SS 3.3, 2B/3B/CF 0.5, LF/RF -5.2, 1B -8.0, DH -10.8;
    a full-time DH gains about 0.6 WAR and a full-time catcher loses about 0.4 against the fWAR table
    (framing, blocking and throwing stay in the fielding runs).
REPLACEMENT (hReplRuns) = per PA, pinned so the club-row total of hWAR is exactly
    HWAR_REPL_SHARE x WAR_POOL x (league games / WAR_POOL_GAMES): the fWAR 57/43 split, single-homed
    in eraplus.py, where the pitcher side pins its starter bar to the other 43 since 2026-09-14.
    About 19 runs per 600 PA in 2026 (fWAR: about 20).
Season-level components (fielding, baserunning, positional) are split across a traded
hitter's stint rows by PA share; his combined 2TM row carries the whole. ROC rows: None.
hWAR_se = sqrt(bat^2 + fld^2 + bsr^2) / RPW, one standard error in wins (2026-09-15; batting only
    before that date, which read 27 percent too narrow at the median).
      bat = shrink x WAR_XW_PA_SD x sqrt(PA) / wOBAscale, the per-PA xwOBA sampling noise on the
            linear-weights scale the batting runs use
      fld = HWAR_FLD_NOISE_SD x sqrt(outs / HWAR_FLD_NOISE_OUTS) x share, 0 for an unlisted fielder
      bsr = HWAR_BSR_NOISE_SD x sqrt(PA / HWAR_BSR_NOISE_PA) x share, for a listed AND a filled runner
            (the fill's model error is not separately measured; the listed-runner constant is used and
            labeled; without the PA scaling a 30-PA hitter carried a regular's baserunning noise)
    Savant publishes no error on FRV or BRV, so both constants come from year-to-year reliability,
    sd x sqrt(1 - r) over players listed in both seasons (2023-2026, three pairs): FRV total
    r .51-.62 among fielders with 1500+ outs, sd 6.5-6.7 runs, noise 4.0-4.7 at a median of about
    3000 outs; BRV total r .61-.70, sd 2.6-3.0, noise 1.6-1.8. Year-to-year r also carries true
    change, so both are CEILINGS on the noise, and the bar is an upper bound. Positional and
    double-play noise are counts and are left out.

2026-09-05: batting runs first, the rest the same day. 2026-09-14: bunts in play at
their actual outcome.

    hBatRuns = [ rate_adj x (PA - B) + W - L x PA ] / wOBAscale     deserved batting runs above average

    B, W      the hitter's bunt-in-play PAs (a bunt BBType whose Event is not a sacrifice) and
              the sum of the Guts linear weights of their actual outcomes (a bunt single .89,
              every out, force, fielder's choice, error and double play 0). The rate below
              excludes bunt at-bats (Savant's convention) while PA includes them, so without
              this term a bunt PA was priced at the hitter's own rate: Hamilton, Simpson and
              Mullins each lost about 5 runs on 2026-09-14 (MLB 2026: 884 bunt-in-play PAs,
              league wOBA .470 on them against a .314 rate). No expected model describes a
              bunt, so the actual outcome is the value; it needs no shrink (an actual
              outcome calibrates at 1 by construction). A sacrifice bunt, an IBB and a
              catcher interference stay at the hitter's own rate: the manager's call, the
              same job-versus-player line hWAR draws on leverage (and fWAR's rule).
    L         the league anchor, [sum over MLB club rows of rate_adj x (PA - B) + sum of W]
              / sum of PA, so club-row batting runs sum to zero (the shift above the raw
              league mean is reported in metadata; the bunt term adds about .0009 to it, half
              a run over 600 PA for a hitter who never bunts)

    rate      the hitter's PA-level xwOBA on the hitter basis, the same quantity the row's
              xwOBA column and xwRC+ stand on: Savant EV x LA per ball in play plus the
              pulled-air term (XWOBA_PULLAIR_C), K 0, BB and HBP at their weights; IBB, SH,
              CI and bunt ABs out (compute_expected_stats). Read at full precision from the
              private _xwOBAraw / _xwOBAn fields, never from the rounded column.
    shrink    (rate x n + HWAR_N0_BAT x mu) / (n + HWAR_N0_BAT), n = the rate's denominator, mu = a + b ln(season PA)
              fitted live on the season's MLB hitters (the league mean until 2026-11-19)
    rate_adj  shrink - HWAR_PARK_PASS_BAT x (exposure - 1) x lgRPA x wOBAscale
              exposure = (PF/100 + 1)/2 of his club on the Savant runs factor
              (data/park_factors.json, the pitcher side's file, eraplus._load_park); a
              combined 2TM.. row takes its MOST RECENT club (current_team_by_player, the
              same rule as pitcher hWAR); ROC rows get None
    PA        official plate appearances, IBB included: an intentional walk is valued at the
              hitter's own rate (the fWAR convention) while the rate itself excludes it
    lgRPA, wOBAscale: FanGraphs Guts (metadata gutsConstants)

Why this rate (scripts/research/hitter/hwar_hitter_rate_validation.py, 2021-2026): Savant
xwOBA beats actual wOBA on every objective (split-half .54 vs .29, next season at 150 PA
+.088 5/5, rest of season +.099 6/6, the 50-batter disagreement set .51 vs .39). The
pulled-air basis loses .003 r of prediction to plain xwOBA and wins .007 r of same-season
description (5/6, hwar_hitter_rate_desc.py); a value metric is descriptive, and one
deserved-hitting number on the site beats two.
HWAR_N0_BAT: the shrink where the LOSO slope of actual wOBA on the park-adjusted rate is
1.0 among hitters with 300+ PA (hwar_hitter_rate_desc.py: 77 PA, bracketed 75-100), so runs
on the linear-weights scale need no fitted slope. Since 2026-11-19 the shrink target is the
mean for the hitter's own playing-time level, not the league mean (see HWAR_N0_BAT below). Next-season prediction prefers 300-500, but that is a
forecast, not a value. The hitter selection gradient is mild (.89/.82/.82 by PA tercile),
so the same-season criterion is usable here; it is not on the pitcher side.
STATUS OF 77 (2026-11-20, scripts/research/war_era_deep_dive/wed_n0.py, six seasons, PA-level
target, no target gate): 77 is NOT a measured optimum. Its pool (300+ PA in the same season)
is gated on playing time, which follows results. The ungated criteria read lower: all-hitter
slope 13, club slope of runs scored on summed batting runs 20 (one SE 0-49), club run error
with the slope fixed at 1 an interior 40 (flat 25-50), regulars by PREVIOUS-season PA 37. The
club level cannot separate 20 from 77: slope at 77 1.094 (SE .051), run error .55% worse than
at 40, lower values win 3 of 6 held-out seasons. So 77 stays as "flat at club level", kept
because no alternative wins most replicates. If it is changed, 40 is the candidate. Re-test
after the 2027 season.
HWAR_PARK_PASS_BAT: the share of the published runs factor that reaches xwOBA, measured
WITHIN batter, home minus road (hwar_park_pass_within.py: .37 +/- .04 on 2021-2026 with the
complete 2026, LOSO .36-.41; .35 on the partial season until 2026-10-02; actual wOBA
reads .99 in the same design). The across-batter exposure design is confounded by club
quality and read -.18; do not re-measure it that way.
"""
import json
import math
import os
from pipeline.utils import current_team_by_player, player_key, is_combined_team
from pipeline.eraplus import WAR_PYTH_EXP, WAR_XW_PA_SD, WAR_POOL, WAR_POOL_GAMES, WAR_POOL_SHARE_HITTERS

HWAR_N0_BAT = 77            # PA; LOSO calibration slope of actual wOBA on the park-adjusted rate = 1.0
                            # among regulars. Re-measured 72 on the playing-time target below (2026-11-19).
                            # That pool is gated on same-season PA; ungated criteria read 13-40 and the club
                            # level cannot separate 20 from 77 (2026-11-20, see the docstring). Kept: flat, not optimal.
# The shrink TARGET (2026-11-19, scripts/research/war_era_deep_dive/wed_batslope.py, wed_batslope2.py).
# Until then every hitter was shrunk toward the LEAGUE mean. Playing time follows talent: over
# 2021-2026 hitters with 1-50 PA sit .075 of xwOBA under the league, 50-150 PA .042 under, 500+ PA
# .020 over. Shrinking a 60-PA hitter toward the league gives him credit he did not earn: the
# calibration slope of actual wOBA on the shipped rate read 2.56 under 100 PA and 1.33 at 100-300
# PA, and club runs scored on summed batting runs read 1.153 (SE .057). The target is now
#     mu(PA) = a + b x ln(season PA)
# fitted each run, PA weighted, on the MLB hitters of the season (one row per player). It uses
# this season's playing time only, so it stays descriptive. Same six seasons: under 100 PA 1.16,
# all hitters 1.084 (from 1.205), club slope 1.094 (SE .051), club rmse 36.35 (from 37.73), and
# r with actual wOBA unchanged. Forms compared: PA bands and a quadratic in ln(PA) read the same
# at club level and worse under 100 PA. N0 is NOT settled by one criterion: regulars calibrate at
# 72, the all-hitter slope crosses 1.0 near 13 and the club slope near 20. 77 keeps the shipped
# criterion (regulars); the lower values are an open choice, not an error.
HWAR_TARGET_MIN_POOL = 50   # players for the live fit; below it the target is the league mean (announced)
HWAR_FLD_NOISE_SD = 4.3     # runs; ceiling on Savant FRV noise at HWAR_FLD_NOISE_OUTS, sd x sqrt(1 - r) year to year
HWAR_FLD_NOISE_OUTS = 3000  # (2023-2026 pairs: 4.03 / 4.33 / 4.67 at medians 2944 / 2953 / 3088 outs). Scaled by sqrt(outs).
HWAR_BSR_NOISE_SD = 1.7     # runs; ceiling on Savant BRV noise, same design (1.77 / 1.59 / 1.65), measured on listed runners
HWAR_BSR_NOISE_PA = 450     # at their mean exposure (2026 listed runners: mean 449 PA, median 467). Scaled by sqrt(PA).
HWAR_PARK_PASS_BAT = 0.37   # share of the published runs factor that reaches xwOBA, within batter


def hitter_park_map(rows, park, aaa_teams):
    """{id(row) -> runs park factor (100 = neutral)}: a club row takes its club, a combined
    row its most recent MLB club, a ROC row nothing. A club that fails to resolve is
    announced, because neutral is a real park factor and a silent one would look measured."""
    cur = current_team_by_player(rows, 'hitter', set(aaa_teams))
    out, unresolved = {}, []
    for r in rows:
        team = r.get('team')
        if team in aaa_teams:
            continue
        if is_combined_team(team):
            team = cur.get(player_key(r, 'hitter'))
        pf = park.get(team) if team is not None else None
        if pf is None:
            unresolved.append(f"{r.get('hitter')} ({r.get('team')})")
            continue
        out[id(r)] = pf
    if unresolved:
        print(f'  hwar WARNING: {len(unresolved)} hitter rows have no park factor and score '
              f'a NEUTRAL park: {", ".join(sorted(unresolved)[:6])}' + (' ...' if len(unresolved) > 6 else ''))
    return out


def apply_batting_runs(rows, park, lg_rpa, woba_scale, woba_weights=None, aaa_teams=('ROC', 'AAA')):
    """Writes hBatRuns on every row (None for ROC/AAA or no rate). Returns the constants
    bundle for metadata, or None when the inputs are missing (announced).
    woba_weights: the Guts linear weights ({'1B', '2B', '3B', 'HR', ...}) that price a bunt
    in play; without them every bunt PA falls back to the hitter's own rate (announced)."""
    aaa = set(aaa_teams)
    bunt_w = None
    if woba_weights and all(k in woba_weights for k in ('1B', '2B', '3B', 'HR')):
        bunt_w = {k: float(woba_weights[k]) for k in ('1B', '2B', '3B', 'HR')}
    else:
        print('  hwar WARNING: no Guts linear weights; bunt-in-play PAs priced at the hitter\'s '
              'own rate this run (the pre-2026-09-14 behaviour)')
    mlb = [r for r in rows if r.get('team') not in aaa and r.get('_xwOBAraw') is not None and (r.get('_xwOBAn') or 0) > 0]
    if not mlb or not lg_rpa or not woba_scale:
        print(f'  hwar WARNING: batting runs skipped (MLB rows with a rate {len(mlb)}, lgRPA {lg_rpa}, '
              f'wOBA scale {woba_scale}); hBatRuns left None')
        for r in rows:
            r['hBatRuns'] = None
        return None
    den = sum(r['_xwOBAn'] for r in mlb)
    lg_xw = sum(r['_xwOBAraw'] * r['_xwOBAn'] for r in mlb) / den
    # Playing-time target: one row per player, his largest MLB row (the combined 2TM.. row holds
    # the season for a traded hitter), so a stint is judged at the player's season playing time.
    season_row = {}
    for r in mlb:
        k = player_key(r, 'hitter')
        if k not in season_row or r['_xwOBAn'] > season_row[k]['_xwOBAn']:
            season_row[k] = r
    t_a, t_b, t_form = lg_xw, 0.0, 'league'
    if len(season_row) >= HWAR_TARGET_MIN_POOL:
        _w = [float(r['_xwOBAn']) for r in season_row.values()]
        _x = [math.log(max(float(r['_xwOBAn']), 1.0)) for r in season_row.values()]
        _y = [float(r['_xwOBAraw']) for r in season_row.values()]
        _sw = sum(_w); _mx = sum(w * x for w, x in zip(_w, _x)) / _sw; _my = sum(w * y for w, y in zip(_w, _y)) / _sw
        _sxx = sum(w * (x - _mx) ** 2 for w, x in zip(_w, _x))
        _sxy = sum(w * (x - _mx) * (y - _my) for w, x, y in zip(_w, _x, _y))
        if _sxx > 1e-9 and _sxy / _sxx > 0:
            t_b = _sxy / _sxx; t_a = _my - t_b * _mx; t_form = 'logPA'
        else:
            print(f'  hwar WARNING: the playing-time target did not fit (slope {(_sxy / _sxx) if _sxx > 1e-9 else None}); '
                  f'shrink target is the LEAGUE mean this run')
    else:
        print(f'  hwar WARNING: {len(season_row)} MLB hitters (< {HWAR_TARGET_MIN_POOL}); '
              f'shrink target is the LEAGUE mean this run')
    season_n = {k: float(r['_xwOBAn']) for k, r in season_row.items()}
    pmap = hitter_park_map(rows, park, aaa)
    adj = {}     # id(row) -> shrunk, park-adjusted rate
    bunt = {}    # id(row) -> (B, W): bunt-in-play PAs and the weight sum of their outcomes
    for r in rows:
        n = r.get('_xwOBAn') or 0
        if r.get('team') in aaa or r.get('_xwOBAraw') is None or n <= 0 or not r.get('pa'):
            continue
        mu = t_a + t_b * math.log(max(season_n.get(player_key(r, 'hitter'), float(n)), 1.0))
        sh = (r['_xwOBAraw'] * n + HWAR_N0_BAT * mu) / (n + HWAR_N0_BAT)
        exposure = (pmap.get(id(r), 100.0) / 100.0 + 1.0) / 2.0
        adj[id(r)] = sh - HWAR_PARK_PASS_BAT * (exposure - 1.0) * lg_rpa * woba_scale
        if bunt_w is None:
            bunt[id(r)] = (0, 0.0)
        else:
            b = min(int(r.get('_buntPa') or 0), int(r['pa']))
            w = sum(bunt_w[k] * (r.get(f'_bunt{k}') or 0) for k in bunt_w)
            bunt[id(r)] = (b, w)
    # Recenter on the league anchor L over MLB CLUB rows (a combined 2TM.. row repeats its
    # stints): the PA-weighted mean of the adjusted rate on the non-bunt PAs plus the actual
    # bunt outcomes, so batting runs above average sum to zero, as pitcher hWAR's shift
    # does. Without it the league summed to +377 runs (2026-09-05): the shrink pulls a
    # low-PA hitter toward the mean hardest, and low-PA hitters are below average.
    _num = _den = 0.0
    for r in rows:
        if id(r) in adj and not is_combined_team(r.get('team')):
            b, w = bunt[id(r)]
            _num += adj[id(r)] * (r['pa'] - b) + w; _den += r['pa']
    lg_adj = _num / _den if _den > 0 else lg_xw
    n_set = 0; bunt_pa = 0; bunt_wsum = 0.0; bunt_runs = 0.0
    for r in rows:
        if id(r) not in adj:
            r['hBatRuns'] = None
            continue
        b, w = bunt[id(r)]
        r['hBatRuns'] = round((adj[id(r)] * (r['pa'] - b) + w - lg_adj * r['pa']) / woba_scale, 2)
        n_set += 1
        if not is_combined_team(r.get('team')):
            bunt_pa += b; bunt_wsum += w
            bunt_runs += (w - adj[id(r)] * b) / woba_scale   # runs the actual outcome moves against the own-rate pricing
    club_sum = sum(r['hBatRuns'] for r in rows
                   if r.get('hBatRuns') is not None and not is_combined_team(r.get('team')))
    const = {'lgXW': round(lg_xw, 4), 'shift': round(lg_adj - lg_xw, 4), 'n0': HWAR_N0_BAT,
             'target': t_form, 'targetA': round(t_a, 5), 'targetB': round(t_b, 5), 'targetPlayers': len(season_row),
             'parkPass': HWAR_PARK_PASS_BAT, 'lgRPA': lg_rpa, 'wobaScale': woba_scale,
             'nRows': n_set, 'clubSum': round(club_sum, 1),
             'buntPa': bunt_pa, 'buntWoba': round(bunt_wsum / bunt_pa, 4) if bunt_pa else None,
             'buntRuns': round(bunt_runs, 1), 'buntPriced': bunt_w is not None}
    print(f'  hWAR batting runs: {n_set} rows, league xwOBA {lg_xw:.4f}, shift {lg_adj - lg_xw:+.4f}, '
          f'N0 {HWAR_N0_BAT} PA toward {t_form} ({t_a:.4f} + {t_b:.4f} ln PA, {len(season_row)} players), '
          f'park pass {HWAR_PARK_PASS_BAT}, club-row sum {club_sum:+.1f}; '
          f'bunts in play {bunt_pa} PA at wOBA {const["buntWoba"]} = {bunt_runs:+.1f} runs over own-rate pricing'
          + ('' if bunt_w is not None else ' (NOT priced: no weights)'))
    return const


# ── double plays: the cost of the second out, by base-out state ──
# RE24, runs expected from the state to the end of the inning (Tango, 2010-2015 published
# table; the 2026 run environment, 4.55 RA9, sits inside that era's range). A convention:
# the sheets carry no inning runs, so the table cannot be rebuilt in house yet.
RE24 = {'---': (0.481, 0.254, 0.098), '1--': (0.859, 0.509, 0.224), '-2-': (1.100, 0.664, 0.319),
        '--3': (1.352, 0.950, 0.353), '12-': (1.437, 0.884, 0.429), '1-3': (1.784, 1.130, 0.478),
        '-23': (1.964, 1.376, 0.580), '123': (2.292, 1.541, 0.752)}
# typical double-play result with a runner on first and no outs: who is left, runs scored
_DP_AFTER = {'1--': ('---', 0), '12-': ('--3', 0), '1-3': ('---', 1), '123': ('--3', 1)}


def runners_state(runners):
    """sheet Runners token ('0', '1', '1+2', '1+2+3' ...) -> RE24 key, or None."""
    if runners is None:
        return None
    t = set(str(runners).split('+')) - {'0', ''}
    return ('1' if '1' in t else '-') + ('2' if '2' in t else '-') + ('3' if '3' in t else '-')


def gdp_extra_cost(runners, outs):
    """Runs a GIDP costs the batting team beyond an ordinary out (runners hold) in this state;
    None when the state is not a double-play situation (no runner on first, or two outs)."""
    st = runners_state(runners)
    try:
        o = int(outs)
    except (TypeError, ValueError):
        return None
    if st is None or st[0] != '1' or o > 1:
        return None
    re_out = RE24[st][o + 1] if o + 1 <= 2 else 0.0
    if o == 0:
        after, runs = _DP_AFTER[st]; re_dp = RE24[after][2] + runs
    else:
        re_dp = 0.0
    return re_out - re_dp


# ── baserunning fill for runners Savant does not list (module docstring) ──
HWAR_BSR_FILL_FIT = (-0.7131, 0.0258)   # frozen fallback: BRV per advance = a + b x sprint, 2026-09-14 fit, n 255, r .66
HWAR_BSR_FILL_K = 0.298                 # frozen fallback scale (advances per time on base), 2026-09-14
HWAR_BSR_FIT_MIN_N = 100                # listed runners with a sprint speed the live fit needs
HWAR_BSR_FIT_MIN_R = 0.4                # and the correlation it needs (2026: .66)


def _ols(xs, ys):
    """(intercept, slope, r) of ys on xs; None when degenerate."""
    n = len(xs)
    if n < 2:
        return None
    sx = sum(xs); sy = sum(ys); sxx = sum(x * x for x in xs); syy = sum(y * y for y in ys); sxy = sum(x * y for x, y in zip(xs, ys))
    dx = n * sxx - sx * sx; dy = n * syy - sy * sy
    if dx <= 0 or dy <= 0:
        return None
    b = (n * sxy - sx * sy) / dx
    return (sy - b * sx) / n, b, (n * sxy - sx * sy) / math.sqrt(dx * dy)


def baserunning_fill(baserunning, club, combined):
    """{mlbId(str) -> filled Savant-scale baserunning runs} for MLB players Savant does not
    list, plus the constants bundle. `club` = MLB club rows with batting runs, `combined` =
    their 2TM.. rows (a sprint speed source when the club rows have none)."""
    sprint, tob = {}, {}
    for r in club:
        mid = str(r.get('mlbId') or '')
        if not mid:
            continue
        tob[mid] = tob.get(mid, 0) + int(r.get('_tob') or 0)
        if r.get('sprintSpeed') is not None and mid not in sprint:
            sprint[mid] = float(r['sprintSpeed'])
    for r in combined:
        mid = str(r.get('mlbId') or '')
        if mid in tob and mid not in sprint and r.get('sprintSpeed') is not None:
            sprint[mid] = float(r['sprintSpeed'])
    xs, ys = [], []
    listed_sum = 0.0
    for mid in tob:
        br = baserunning.get(mid)
        if not br:
            continue
        listed_sum += br['tot']
        if mid in sprint and (br.get('moved') or 0) > 0:
            xs.append(sprint[mid]); ys.append(br['tot'] / br['moved'])
    fit = _ols(xs, ys)
    live_fit = fit is not None and len(xs) >= HWAR_BSR_FIT_MIN_N and fit[1] > 0 and fit[2] >= HWAR_BSR_FIT_MIN_R
    if live_fit:
        a, b, r_fit = fit
    else:
        a, b = HWAR_BSR_FILL_FIT; r_fit = None
        print(f'  hwar WARNING: baserunning fill fit not usable (n {len(xs)}, fit {fit}); '
              f'FROZEN fit {HWAR_BSR_FILL_FIT} used')
    raw = {mid: (a + b * sprint[mid]) * tob[mid] for mid in tob
           if mid not in baserunning and mid in sprint and tob[mid] > 0}
    raw_sum = sum(raw.values())
    k = -listed_sum / raw_sum if raw_sum and listed_sum and (-listed_sum / raw_sum) > 0 else None
    if k is None:
        k = HWAR_BSR_FILL_K
        print(f'  hwar WARNING: baserunning fill scale cannot be pinned (listed sum {listed_sum:+.1f}, '
              f'raw fill sum {raw_sum:+.1f}); FROZEN k {HWAR_BSR_FILL_K} used')
    fills = {mid: k * v for mid, v in raw.items()}
    n_zero = sum(1 for mid in tob if mid not in baserunning and mid not in fills)
    const = {'liveFit': live_fit, 'a': round(a, 4), 'b': round(b, 4), 'r': round(r_fit, 3) if r_fit is not None else None,
             'nFit': len(xs), 'k': round(k, 4), 'nFilled': len(fills), 'nZero': n_zero,
             'listedSum': round(listed_sum, 1), 'fillSum': round(sum(fills.values()), 1)}
    print(f'  hWAR baserunning fill: {len(fills)} unlisted runners filled from sprint speed '
          f'(fit a {a:+.4f} b {b:.4f} on {len(xs)} listed, r {r_fit if r_fit is None else round(r_fit, 3)}, '
          f'k {k:.3f}), {n_zero} with no sprint speed score 0; listed sum {listed_sum:+.1f}, fill sum {const["fillSum"]:+.1f}')
    return fills, const


# ── positional and replacement conventions (fWAR) ──
HWAR_POS_ADJ = {'C': 12.5, 'SS': 7.5, '2B': 2.5, '3B': 2.5, 'CF': 2.5, 'LF': -7.5, 'RF': -7.5, '1B': -12.5, 'DH': -17.5}
                              # fWAR's table: the ORDER and the base of the spectrum (module docstring)
HWAR_POS_SPREAD = 0.57        # share of fWAR's spread that ships: the bench-bat design's plateau mean
                              # (0.52-0.61 over top 15-35 per position, 2021-2026), same side as the
                              # same-fielder floor (0.11). Flat across the plateau, so a convention
                              # inside a measured band, not an optimum. 1.0 = fWAR's full spread.
HWAR_POS_INNINGS = 1458.0     # a full season of innings at a position (162 x 9)


def positional_table(innings):
    """{pos -> runs per 1458 innings}: fWAR's order with the spread compressed to HWAR_POS_SPREAD
    around the innings-weighted center of the fWAR table over the season's innings by position
    (every player in the feed; DH games x 9). With no innings the center is the unweighted mean."""
    tot = {p: 0.0 for p in HWAR_POS_ADJ}
    for rec in (innings or {}).values():
        for p in tot:
            tot[p] += (rec.get(p, 0.0) if p != 'DH' else 9.0 * rec.get('DH_games', 0))
    den = sum(tot.values())
    center = (sum(HWAR_POS_ADJ[p] * tot[p] for p in tot) / den) if den > 0 else (sum(HWAR_POS_ADJ.values()) / len(HWAR_POS_ADJ))
    return {p: center + HWAR_POS_SPREAD * (v - center) for p, v in HWAR_POS_ADJ.items()}, center
HWAR_REPL_SHARE = WAR_POOL_SHARE_HITTERS   # share of the WAR_POOL that is position players (fWAR: 570); single home in eraplus.py


def apply_hitter_war(rows, fielding, innings, baserunning, lg_ra9, woba_scale, team_games, aaa_teams=('ROC', 'AAA')):
    """Writes hBsrRuns, hFldRuns, hPosRuns, hReplRuns, hWAR, hWAR_se on every row that has
    hBatRuns (None elsewhere). Returns the constants bundle, or None (announced)."""
    aaa = set(aaa_teams)
    live = [r for r in rows if r.get('hBatRuns') is not None]
    if not live or not lg_ra9 or not woba_scale or not team_games:
        print(f'  hwar WARNING: WAR assembly skipped (rows with batting runs {len(live)}, lgRA9 {lg_ra9}, '
              f'scale {woba_scale}, team games {bool(team_games)}); hWAR left None')
        for r in rows:
            for k in ('hBsrRuns', 'hFldRuns', 'hPosRuns', 'hReplRuns', 'hWAR', 'hWAR_se'):
                r[k] = None
        return None
    rpw = 4.0 * lg_ra9 / (2.0 * lg_ra9) ** WAR_PYTH_EXP
    club = [r for r in live if not is_combined_team(r.get('team'))]
    lg_games = sum(team_games.values()) / 2.0
    lg_pa = sum(r['pa'] for r in club)
    # double plays: league rate and mean cost
    opp = sum(r.get('gdpOpp') or 0 for r in club); gdp = sum(r.get('gdp') or 0 for r in club)
    cost = sum(r.get('gdpCost') or 0.0 for r in club)
    lg_gdp_rate = gdp / opp if opp else 0.0; lg_gdp_cost = cost / gdp if gdp else 0.0
    # season-level components split across a traded hitter's stints by PA share
    pa_by_id = {}
    for r in club:
        mid = r.get('mlbId')
        if mid:
            pa_by_id[mid] = pa_by_id.get(mid, 0) + r['pa']
    bsr_fill, fill_const = baserunning_fill(baserunning, club, [r for r in live if is_combined_team(r.get('team'))])
    pos_tab, pos_center = positional_table(innings)
    n_fld = n_bsr = n_pos = n_filled = 0
    for r in rows:
        if r.get('hBatRuns') is None:
            for k in ('hBsrRuns', 'hFldRuns', 'hPosRuns', 'hReplRuns', 'hWAR', 'hWAR_se'):
                r[k] = None
            continue
        mid = str(r.get('mlbId') or '')
        share = 1.0 if is_combined_team(r.get('team')) else (r['pa'] / pa_by_id[r['mlbId']] if r.get('mlbId') and pa_by_id.get(r['mlbId']) else 1.0)
        fr = fielding.get(mid); fld = (fr.get('total') or 0.0) if fr else 0.0; n_fld += 1 if fr else 0
        br = baserunning.get(mid)
        if br:
            bsr_sav = br['tot']; n_bsr += 1
        else:
            bsr_sav = bsr_fill.get(mid, 0.0); n_filled += 1 if mid in bsr_fill else 0
        wgdp = lg_gdp_rate * (r.get('gdpOpp') or 0) * lg_gdp_cost - (r.get('gdpCost') or 0.0)
        inn = innings.get(mid) or {}
        pos = sum((inn.get(p, 0.0) if p != 'DH' else 9.0 * inn.get('DH_games', 0)) * adj / HWAR_POS_INNINGS
                  for p, adj in pos_tab.items()); n_pos += 1 if inn else 0
        r['hBsrRuns'] = round(bsr_sav * share + wgdp, 2)
        r['hFldRuns'] = round(fld * share, 2)
        r['hPosRuns'] = round(pos * share, 2)
    # replacement runs per PA, pinned so the club-row total is exactly the share of the pool:
    # the fWAR positional values sum to about -17.5 runs per team-season (the DH), so a fixed
    # per-PA replacement would leave the league at 92% of its share (452 of 493 on 2026-09-05)
    target = HWAR_REPL_SHARE * WAR_POOL * rpw * (lg_games / WAR_POOL_GAMES)
    above = sum(r['hBatRuns'] + r['hBsrRuns'] + r['hFldRuns'] + r['hPosRuns'] for r in club)
    repl_per_pa = (target - above) / lg_pa
    for r in rows:
        if r.get('hBatRuns') is None:
            continue
        r['hReplRuns'] = round(repl_per_pa * r['pa'], 2)
        r['hWAR'] = round((r['hBatRuns'] + r['hBsrRuns'] + r['hFldRuns'] + r['hPosRuns'] + r['hReplRuns']) / rpw, 2)
        n = r.get('_xwOBAn') or 0
        if n > 0:
            mid = str(r.get('mlbId') or '')
            share = 1.0 if is_combined_team(r.get('team')) else (r['pa'] / pa_by_id[r['mlbId']] if r.get('mlbId') and pa_by_id.get(r['mlbId']) else 1.0)
            fr = fielding.get(mid)
            outs = sum((fr.get('outs_by_pos') or {}).values()) if fr else 0
            bat = (n / (n + HWAR_N0_BAT)) * WAR_XW_PA_SD * math.sqrt(r['pa']) / woba_scale
            fld_se = HWAR_FLD_NOISE_SD * math.sqrt(outs * share / HWAR_FLD_NOISE_OUTS) if outs else 0.0
            bsr_se = HWAR_BSR_NOISE_SD * math.sqrt(r['pa'] * share / HWAR_BSR_NOISE_PA)
            r['hWAR_se'] = round(math.sqrt(bat * bat + fld_se * fld_se + bsr_se * bsr_se) / rpw, 2)
        else:
            r['hWAR_se'] = None
    tot = sum(r['hWAR'] for r in club)
    const = {'rpw': round(rpw, 4), 'replShare': HWAR_REPL_SHARE, 'replPerPa': round(repl_per_pa, 5),
             'lgGames': lg_games, 'lgPa': lg_pa, 'gdpRate': round(lg_gdp_rate, 4), 'gdpCost': round(lg_gdp_cost, 3),
             'posAdj': {p: round(v, 2) for p, v in pos_tab.items()}, 'posAdjBase': HWAR_POS_ADJ, 'posSpread': HWAR_POS_SPREAD,
             'posCenter': round(pos_center, 3), 'posInnings': HWAR_POS_INNINGS,
             'seFldSd': HWAR_FLD_NOISE_SD, 'seFldOuts': HWAR_FLD_NOISE_OUTS, 'seBsrSd': HWAR_BSR_NOISE_SD, 'seBsrPa': HWAR_BSR_NOISE_PA, 'nFld': n_fld, 'nBsr': n_bsr, 'nPos': n_pos,
             'nBsrFilledRows': n_filled, 'bsrFill': fill_const,
             'sumWar': round(tot, 1), 'sumFld': round(sum(r['hFldRuns'] for r in club), 1),
             'sumBsr': round(sum(r['hBsrRuns'] for r in club), 1), 'sumPos': round(sum(r['hPosRuns'] for r in club), 1)}
    print(f'  hWAR (hitters): {len(live)} rows, RPW {rpw:.2f}, replacement {repl_per_pa * 600:.1f} runs per 600 PA, '
          f'GIDP rate {lg_gdp_rate:.3f} at {lg_gdp_cost:.3f} runs each, fielding listed {n_fld}, baserunning listed {n_bsr} '
          f'(+{n_filled} rows filled), '
          f'innings listed {n_pos}; positional spread {HWAR_POS_SPREAD} of fWAR around {pos_center:+.2f} '
          f'(C {pos_tab["C"]:+.1f} SS {pos_tab["SS"]:+.1f} 1B {pos_tab["1B"]:+.1f} DH {pos_tab["DH"]:+.1f}); '
          f'club-row sums WAR {tot:.1f} fld {const["sumFld"]:+.1f} bsr {const["sumBsr"]:+.1f} pos {const["sumPos"]:+.1f}')
    return const


# ── hpWAR: the projected sibling (2026-10-02) ─────────────────────────────────────────────
# hpWAR is NOT computed here: the projection is a static artifact built offline by
# scripts/builders/build_hpwar.py (method and backtests in its docstring and in
# scripts/research/projection/), because it does not move during a season. This only merges it
# onto the rows by mlbId. A RATE, unlike hWAR (site label hdWAR): hitters per 600 PA; pitchers per
# 180 IP if the base-season start share is .5 or more, else per 60 IP (hpWAR_unit says which).
# hpWAR / hpWAR3 / hpWAR5 = 1 / 3 / 5 seasons past the base. Triple-A rows get none (per Wally).
HPWAR_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'hpwar_projections.json')
HPWAR_KEYS = ('hpWAR', 'hpWAR3', 'hpWAR5')
# hpWARtot (2026-10-07): the one-season TOTAL, hpWAR x projected playing time (hpWAR_pt, IP or PA).
HPWAR_EXTRA = {'hpWARtot': 'tot', 'hpWAR_pt': 'pt'}


def apply_hpwar(pitcher_rows, hitter_rows, aaa_teams=('ROC', 'AAA')):
    """Set hpWAR / hpWAR3 / hpWAR5 / hpWAR_unit (and hpWAR_thin, the flagged target years) on MLB
    rows, stint and combined rows alike (a player-level value). Returns the metadata block.
    A missing file aborts: it is committed, so its absence is a broken checkout, and a silent
    blank column is the failure this repo guards against. Repair: scripts/builders/build_hpwar.py."""
    if not os.path.exists(HPWAR_PATH):
        raise FileNotFoundError(f'{HPWAR_PATH} is missing; rebuild it with python3 scripts/builders/build_hpwar.py')
    with open(HPWAR_PATH) as f:
        src = json.load(f)
    aaa = set(aaa_teams)
    counts = {}
    for side, rows in (('pitchers', pitcher_rows), ('hitters', hitter_rows)):
        table = src[side]
        n = 0
        for r in rows:
            if r.get('team') in aaa:
                continue
            rec = table.get(str(r.get('mlbId'))) if r.get('mlbId') is not None else None
            if not rec:
                continue
            for k in HPWAR_KEYS:
                r[k] = None if rec.get('low') else rec.get(k)   # below the sample minimums (build_hpwar.py): blank rate, total stays
            for k, src_k in HPWAR_EXTRA.items():
                r[k] = rec.get(src_k)
            r['hpWAR_unit'] = rec.get('unit')
            r['hpWAR_thin'] = rec.get('thin') or None
            n += 1
        counts[side] = n
    print(f"  hpWAR (static, base {src['base']}, built {src['built']}): {counts['hitters']} hitter rows, "
          f"{counts['pitchers']} pitcher rows; MLB rows without a projection stay blank")
    # faHitAdj (WAR per 600 PA): the free-agent hitter correction, which the SITE applies to hitters on data/free_agents.json
    # (js/data.js applyFreeAgentHitterAdj). A file built before 2026-11-28 has no key and holds the correction in its rows.
    return {'base': src['base'], 'targets': src['targets'], 'built': src['built'], 'spShare': src['spShare'],
            'faHitAdj': src.get('faHitAdj'), 'rows': counts}

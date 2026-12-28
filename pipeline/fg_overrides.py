#!/usr/bin/env python3
"""fg_overrides.py — Scrape canonical FanGraphs values for hitters and
pitchers and cache them locally for the pipeline.

Why this exists
---------------
Our pipeline computes wRC+, FIP, xFIP, and SIERA from sheet data. These
match the public FanGraphs values *approximately* but not exactly because
of small differences in:

- Rounding and intermediate precision
- Park-factor versioning (FG updates park factors mid-season)
- League-average wOBA weights (FG re-anchors as the season progresses)
- For AAA hitters specifically: FG uses AAA-baseline wOBA + IL/PCL park
  factors, while our pipeline applies MLB constants by default

When the card shows wRC+ = 151 and FanGraphs shows wRC+ = 152, that
1-point gap reads as a bug to anyone cross-referencing. Pulling FG's
authoritative numbers and overriding the pipeline's computed values
keeps the card aligned with what readers see on FanGraphs.

Cache structure (data/fg_overrides.json):

    {
        "fetchedAt": "2026-05-14T...",
        "season": 2026,
        "mlbHitters":  { "<mlbId>": {"wRCplus": 152, "pa": 204, "name": "James Wood"} },
        "mlbPitchers": { "<mlbId>": {"fip": 3.42, "xfip": 3.55,
                                       "siera": 3.45, "ip": 50.1, "name": "..."} },
        "aaaHitters":  { "<mlbId>": {"wRCplus": 94, "pa": 156, "name": "Dylan Crews"} }
    }

Usage:
    python3 fg_overrides.py                 # refresh all three groups
    python3 fg_overrides.py --year 2026

From other modules:
    from pipeline.fg_overrides import refresh_if_stale
    cache = refresh_if_stale(max_age_hours=24)
    wood_wrc = cache['mlbHitters'].get('695578', {}).get('wRCplus')
"""

import argparse
import datetime
import json
import re
import os
import urllib.request

from pipeline.utils import DATA_DIR
CACHE_PATH = os.path.join(DATA_DIR, 'fg_overrides.json')

FG_API = 'https://www.fangraphs.com/api/leaders/major-league/data'
FG_MILB_API = 'https://www.fangraphs.com/api/leaders/minor-league/data'
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                  'AppleWebKit/605.1.15 (KHTML, like Gecko) '
                  'Version/17.0 Safari/605.1.15',
    'Accept': 'application/json',
    'Referer': 'https://www.fangraphs.com/leaders/major-league',
}


def _http_get_json(url, timeout=30):
    req = urllib.request.Request(url, headers=HEADERS)
    body = urllib.request.urlopen(req, timeout=timeout).read().decode('utf-8')
    return json.loads(body)


FG_PAGE = 200        # the most rows either leaders endpoint serves in one answer (found 2026-12-28)
MILB_PAGE = FG_PAGE


def _fetch_leader_rows(api, label, query, timeout=30):
    """Every row of one FanGraphs leaderboard query, read page by page.

    Both leaders endpoints serve at most FG_PAGE rows for each page since late
    2026, whatever pageitems asks for (the minor-league one was a bare list of
    every row until then; the major-league one served 5000). This reads every
    page and raises unless the row count equals totalCount, so a short read
    never passes as a full leaderboard. Any pageitems / pagenum in the query is
    replaced."""
    query = re.sub(r'&?(pageitems|pagenum)=[^&]*', '', query).lstrip('&')
    rows, total, page = [], None, 1
    while True:
        got = _http_get_json(f'{api}?{query}&pageitems={FG_PAGE}&pagenum={page}', timeout=timeout)
        if isinstance(got, list):          # the old minor-league shape: one answer holds every row
            return got
        if not isinstance(got, dict) or not isinstance(got.get('data'), list):
            raise RuntimeError(f'Unexpected response from FG {label} API: {type(got).__name__}')
        total = got.get('totalCount')
        rows += got['data']
        if not got['data'] or (total is not None and len(rows) >= total) or page >= 100:
            break
        page += 1
    if total is None or len(rows) != total:
        raise RuntimeError(f'FG {label} API: read {len(rows)} rows, totalCount {total}')
    return rows


def fetch_milb_rows(query, timeout=30):
    """Every row of one minor-league leaderboard query (see _fetch_leader_rows)."""
    return _fetch_leader_rows(FG_MILB_API, 'minor-league', query, timeout)


def fetch_mlb_rows(query, timeout=30):
    """Every row of one major-league leaderboard query (see _fetch_leader_rows).
    On 2026-12-28 a run read 200 of 1,472 hitters through the old one-page read
    and shipped the FanGraphs values on those 200 only, with no error."""
    return _fetch_leader_rows(FG_API, 'major-league', query, timeout)


def fetch_mlb_hitters(year=2026):
    """Returns dict keyed by xMLBAMID with wRC+, xwOBA, xBA, xSLG, WAR, PA, name.

    Override scope:
    - wRC+, xwOBA, xBA, xSLG — pulled because the pipeline's rounded
      values flip the displayed third decimal (or whole number for wRC+)
      vs FG for a substantial fraction of hitters.
    - wOBA / AVG / OBP / SLG / BABIP / OPS / ISO — NOT pulled. Pipeline
      matches FG to within ±0.0005 (rounding noise) since we already use
      FG's published wOBA linear weights from the Guts page. Override
      would be cosmetically identical.
    - HardHit%, Barrel% — not pulled yet. The deltas (~0.003) hint at
      methodology differences (EV cutoffs / denominators), so an
      override would paper over an underlying mismatch rather than fix
      it. Worth auditing the pipeline definitions before deciding.

    FG field naming quirks:
    - "xAVG" on the API → exposed as `xBA` here to match pipeline naming.
    - `xSLG` and `xwOBA` use FG's names directly (same as pipeline).
    """
    params = (
        f'pos=all&stats=bat&lg=all&qual=0&type=1'
        f'&season={year}&seasonEnd={year}'
        f'&ind=0&pageitems=5000&pagenum=1'
    )
    rows = fetch_mlb_rows(params)
    out = {}
    for r in rows:
        mid = r.get('xMLBAMID')
        wrc = r.get('wRC+')
        if mid is None or wrc is None:
            continue
        xwoba = r.get('xwOBA')
        xba = r.get('xAVG')
        xslg = r.get('xSLG')
        out[str(int(mid))] = {
            'wRCplus': round(float(wrc)),
            'xwOBA':   round(float(xwoba), 3) if xwoba is not None else None,
            'xBA':     round(float(xba),   3) if xba   is not None else None,
            'xSLG':    round(float(xslg),  3) if xslg  is not None else None,
            # fWAR (2026-09-15): the results-based reference column beside hWAR
            'war':     round(float(r['WAR']), 2) if r.get('WAR') is not None else None,
            'pa':      int(r.get('PA') or 0),
            'name':    r.get('PlayerName') or r.get('Name'),
        }
    return out


def fetch_mlb_hitters_range(start_date, end_date, year=2026):
    """FanGraphs hitter wRC+ for a CUSTOM DATE RANGE.

    FanGraphs does serve date ranges - `month=1000` is its custom-range
    selector, with startdate/enddate alongside. This exists so a date-window
    card shows FG's wRC+ for that window instead of the pipeline's own
    formula, which differs by a couple of points (Wood over 2026-03-26 to
    2026-07-12: FG 166, pipeline 168).

    Also returns the OFFICIAL counting line for the range. This is the window
    equivalent of the season path's boxscore merge, and it exists because a
    no-pitch intentional walk leaves no pitch to count: Wood over
    2026-03-26..2026-07-12 is 449 PA from pitches against an official 454,
    which drags BB% to 16.5% from 17.4% and OBP to .403 from .410.

    IBB policy, which FanGraphs' fields already follow and which matches the
    season path: an IBB is a PA, and for HITTERS it counts as a walk (PA and
    BB% both include it). Pitcher BB% uses unintentional walks only, but an
    IBB still counts toward a pitcher's batters faced.

    Returns {xMLBAMID(str): {...}}. Raises on a failed fetch.
    """
    params = (
        f'pos=all&stats=bat&lg=all&qual=0&type=1'
        f'&season={year}&seasonEnd={year}&month=1000'
        f'&startdate={start_date}&enddate={end_date}'
        f'&ind=0&pageitems=5000&pagenum=1'
    )
    out = {}
    for r in fetch_mlb_rows(params):
        mid = r.get('xMLBAMID')
        if mid is None:
            continue
        out[str(int(mid))] = {
            'name': r.get('PlayerName'),
            'wRCplus': (int(round(r['wRC+'])) if r.get('wRC+') is not None else None),
            'pa': r.get('PA'), 'ab': r.get('AB'), 'h': r.get('H'),
            'doubles': r.get('2B'), 'triples': r.get('3B'), 'hr': r.get('HR'),
            'bb': r.get('BB'), 'ibb': r.get('IBB'), 'so': r.get('SO'),
            'hbp': r.get('HBP'), 'sf': r.get('SF'),
            'avg': r.get('AVG'), 'obp': r.get('OBP'), 'slg': r.get('SLG'),
            'ops': r.get('OPS'), 'wOBA': r.get('wOBA'),
            'bbPct': r.get('BB%'), 'kPct': r.get('K%'), 'babip': r.get('BABIP'),
        }
    return out


def fetch_mlb_pitchers(year=2026):
    """Returns dict keyed by xMLBAMID with FIP, xFIP, SIERA, WAR, IP, name."""
    params = (
        f'pos=all&stats=pit&lg=all&qual=0&type=1'
        f'&season={year}&seasonEnd={year}'
        f'&ind=0&pageitems=5000&pagenum=1'
    )
    rows = fetch_mlb_rows(params)
    out = {}
    for r in rows:
        mid = r.get('xMLBAMID')
        if mid is None:
            continue
        fip = r.get('FIP')
        xfip = r.get('xFIP')
        siera = r.get('SIERA')
        # Skip rows with no rate stats at all (relievers with 0 IP, etc.)
        if fip is None and xfip is None and siera is None:
            continue
        out[str(int(mid))] = {
            'fip':   round(float(fip), 2) if fip is not None else None,
            'xfip':  round(float(xfip), 2) if xfip is not None else None,
            'siera': round(float(siera), 2) if siera is not None else None,
            'war':   round(float(r['WAR']), 2) if r.get('WAR') is not None else None,   # fWAR beside hWAR (2026-09-15)
            'ip':    float(r.get('IP') or 0),
            'name':  r.get('PlayerName') or r.get('Name'),
        }
    return out


# FanGraphs' org id for Washington, whose AAA affiliate is Rochester. Its splitTeam
# parameter does nothing on this endpoint, so a player's line for one club comes from
# the org filter (Kennedy: 273 PA across AAA, 55 for Rochester).
ROC_FG_ORG = 24


def fetch_aaa_pitchers(year=2026, org=''):
    """Returns dict keyed by xMLBAMID with FIP, xFIP, IP, name for AAA.

    The pitcher twin of fetch_aaa_hitters, on the same minor-league endpoint
    with level=1. NO SIERA: FanGraphs does not publish it for the minors, and
    the field comes back null on every row.

    Why this exists (2026-09-01): the pipeline computed ROC/AAA FIP and xFIP
    with the MLB FIP constant (3.084) and the MLB league HR/FB rate, against
    AAA components. Measured on 29 Rochester arms matched to FanGraphs on
    identical IP, that ran FIP +0.426 (sd 0.003 -- a pure constant) and xFIP
    +0.577 too low; the implied FanGraphs AAA constant is 3.510. The number
    was comparable to neither league: wrong constant for the International
    League, unadjusted components for MLB. Overriding from the source is the
    same thing we already do for MLB rows.
    """
    params = (
        f'pos=all&level=1&lg=&stats=pit&qual=0&type=1'
        f'&season={year}&seasonEnd={year}'
        f'&org={org}&ind=0&splitTeam=false'
        f'&pageitems=5000&pagenum=1'
    )
    rows = fetch_milb_rows(params, timeout=30)
    out = {}
    for r in rows:
        mid = r.get('xMLBAMID')
        if mid is None:
            continue
        fip, xfip = r.get('FIP'), r.get('xFIP')
        if fip is None and xfip is None:
            continue
        out[str(int(mid))] = {
            'fip':  round(float(fip), 2) if fip is not None else None,
            'xfip': round(float(xfip), 2) if xfip is not None else None,
            'ip':   float(r.get('IP') or 0),
            'bbPct':  round(float(r['BB%']), 4) if r.get('BB%') is not None else None,
            'kbbPct': round(float(r['K-BB%']), 4) if r.get('K-BB%') is not None else None,
            'name': r.get('PlayerName') or r.get('Name'),
        }
    return out


def fetch_aaa_hitters(year=2026, org=''):
    """Returns dict keyed by xMLBAMID with wRC+, PA, name. Uses the
    minor-league endpoint with level=1 (AAA). org empty returns one line per
    player across every AAA club; org=ROC_FG_ORG returns his line for that
    affiliate alone, which is the line a ROC row must match."""
    params = (
        f'pos=all&level=1&lg=&stats=bat&qual=0&type=1'
        f'&season={year}&seasonEnd={year}'
        f'&org={org}&ind=0&splitTeam=false'
        f'&pageitems=5000&pagenum=1'
    )
    rows = fetch_milb_rows(params, timeout=30)
    out = {}
    for r in rows:
        mid = r.get('xMLBAMID')
        wrc = r.get('wRC+')
        if mid is None or wrc is None:
            continue
        out[str(int(mid))] = {
            'wRCplus': round(float(wrc)),
            'pa': int(r.get('PA') or 0),
            'wOBA': round(float(r['wOBA']), 3) if r.get('wOBA') is not None else None,
            'iso': round(float(r['ISO']), 3) if r.get('ISO') is not None else None,
            'g': int(r['G']) if r.get('G') is not None else None,
            'name': r.get('PlayerName') or r.get('Name'),
        }
    return out


def fetch_milb_hitters(level, year=2026):
    """One minor league level, keyed by xMLBAMID: {'wRCplus' (unrounded), 'pa', 'sb', 'line' (every
    numeric column FanGraphs serves, under its own name, so a card can match it)}. FanGraphs
    level codes: 1 AAA, 2 AA, 3 A+, 4 A, 7 and 8 the two rookie complexes."""
    params = (f'pos=all&level={level}&lg=&stats=bat&qual=0&type=1&season={year}&seasonEnd={year}'
              f'&org=&ind=0&splitTeam=false&pageitems=5000&pagenum=1')
    rows = fetch_milb_rows(params, timeout=30)
    return {str(int(r['xMLBAMID'])): {'wRCplus': float(r['wRC+']), 'pa': int(r.get('PA') or 0),
                                      'sb': int(r.get('SB') or 0),
                                      'line': {k: v for k, v in r.items()
                                               if isinstance(v, (int, float)) and not isinstance(v, bool)}}
            for r in rows if r.get('xMLBAMID') is not None and r.get('wRC+') is not None}


def _ip_to_float(ip):
    """FanGraphs IP is baseball notation: 7.2 means 7 and two thirds."""
    ip = float(ip); whole = int(ip)
    return whole + round((ip - whole) * 10) / 3.0


def fetch_milb_pitcher_line(mlb_id, year=2026, levels=(1, 2, 3, 4, 5, 6)):
    """ERA / FIP / xFIP for one minor-league arm, IP-weighted across every level
    he pitched at, from the same endpoint fetch_aaa_pitchers uses (level=1 is
    AAA; 2 AA; 3 A+; higher codes lower levels). Returns None when no level has
    a row for this xMLBAMID.

    Why IP-weighting: FanGraphs' combined MiLB row IS the IP-weighted mean of
    the per-level rows — Susana 2026 (7.2 IP AA + 6.1 IP A+) reproduces its
    5.14 / 2.68 / 2.43 to the second decimal. Why not the pipeline formula: the
    failure log measures the MLB FIP constant +0.43 low at AAA, and A+/AA are
    unmeasured. NO SIERA: FanGraphs does not publish it for the minors.
    """
    rows_found = []
    for lvl in levels:
        params = (f'pos=all&level={lvl}&lg=&stats=pit&qual=0&type=1'
                  f'&season={year}&seasonEnd={year}&org=&ind=0&splitTeam=false'
                  f'&pageitems=5000&pagenum=1')
        rows = fetch_milb_rows(params, timeout=30)
        for r in rows:
            if r.get('xMLBAMID') is None or int(r['xMLBAMID']) != int(mlb_id):
                continue
            ip = _ip_to_float(r.get('IP') or 0)
            if ip <= 0 or r.get('FIP') is None or r.get('xFIP') is None or r.get('ERA') is None:
                continue
            rows_found.append({'level': lvl, 'ip': ip, 'era': float(r['ERA']),
                               'fip': float(r['FIP']), 'xfip': float(r['xFIP'])})
    if not rows_found:
        return None
    ip = sum(x['ip'] for x in rows_found)
    w = lambda k: sum(x[k] * x['ip'] for x in rows_found) / ip
    return {'ip': ip, 'era': w('era'), 'fip': w('fip'), 'xfip': w('xfip'),
            'levels': [x['level'] for x in rows_found]}


def build_cache(year=2026, verbose=False):
    """Fetch all three groups and shape the cache."""
    if verbose:
        print(f'  FG override: fetching MLB hitters for {year}...')
    mlb_h = fetch_mlb_hitters(year)
    if verbose:
        print(f'  FG override: fetched {len(mlb_h)} MLB hitters')
        print(f'  FG override: fetching MLB pitchers for {year}...')
    mlb_p = fetch_mlb_pitchers(year)
    if verbose:
        print(f'  FG override: fetched {len(mlb_p)} MLB pitchers')
        print(f'  FG override: fetching AAA hitters for {year}...')
    aaa_h = fetch_aaa_hitters(year)
    if verbose:
        print(f'  FG override: fetched {len(aaa_h)} AAA hitters')
        print(f'  FG override: fetching AAA pitchers for {year}...')
    aaa_p = fetch_aaa_pitchers(year)
    if verbose:
        print(f'  FG override: fetched {len(aaa_p)} AAA pitchers')
    roc_h = fetch_aaa_hitters(year, org=ROC_FG_ORG)
    roc_p = fetch_aaa_pitchers(year, org=ROC_FG_ORG)
    if verbose:
        print(f'  FG override: fetched {len(roc_h)} Rochester hitters, {len(roc_p)} pitchers')
    return {
        'fetchedAt': datetime.datetime.now().isoformat(timespec='seconds'),
        'season': year,
        'mlbHitters': mlb_h,
        'mlbPitchers': mlb_p,
        'aaaHitters': aaa_h,
        'aaaPitchers': aaa_p,
        'rocHitters': roc_h,
        'rocPitchers': roc_p,
    }


def save_cache(cache, path=CACHE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(cache, f, indent=2, sort_keys=True)
    return path


def load_cache(path=CACHE_PATH):
    """Return cached dict or None if missing/unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_stale(cache, max_age_hours=24):
    """True if cache is missing, malformed, or older than max_age_hours."""
    if not cache or 'fetchedAt' not in cache:
        return True
    # Also stale if any of the three groups is missing (older cache shape)
    for k in ('mlbHitters', 'mlbPitchers', 'aaaHitters', 'aaaPitchers', 'rocHitters', 'rocPitchers'):
        if k not in cache:
            return True
    try:
        fetched = datetime.datetime.fromisoformat(cache['fetchedAt'])
    except (ValueError, TypeError):
        return True
    age = datetime.datetime.now() - fetched
    return age.total_seconds() > max_age_hours * 3600


RELEASE_CACHE_URL = ('https://github.com/wjhuron/Huronalytics/releases/download/'
                     'latest-data/fg_overrides.json.enc')


def _stuff_data_key():
    """STUFF_DATA_KEY from .env, else the environment (same source the
    pitch pickle's release asset uses)."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
    try:
        for line in open(env_path):
            if line.startswith('STUFF_DATA_KEY='):
                return line.split('=', 1)[1].strip()
    except OSError:
        pass
    return os.environ.get('STUFF_DATA_KEY')


def fetch_from_release(timeout=30):
    """The cache as CI last published it, from the latest-data release.

    FanGraphs sits behind Cloudflare bot scoring, which challenges some
    client IPs while letting others (GitHub's runners among them) straight
    through — so a local run can 403 on every endpoint at the same moment
    CI fetches all three cleanly. The cache is gitignored, so without this
    a blocked machine has no route to fresh values at all and silently
    serves an ever-older cache. Same pattern the pitch pickle already uses,
    including AES-256 at rest: the repo is public and this is a third
    party's leaderboard data, so it does not ship in the clear.
    """
    import subprocess
    import tempfile
    key = _stuff_data_key()
    if not key:
        raise RuntimeError('STUFF_DATA_KEY missing from .env — cannot '
                           'decrypt the release cache')
    req = urllib.request.Request(RELEASE_CACHE_URL, headers=HEADERS)
    blob = urllib.request.urlopen(req, timeout=timeout).read()
    enc_path = dec_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.enc') as f:
            f.write(blob)
            enc_path = f.name
        dec_path = enc_path + '.dec'
        subprocess.run(['openssl', 'enc', '-d', '-aes-256-cbc', '-pbkdf2',
                        '-pass', 'env:STUFF_DATA_KEY',
                        '-in', enc_path, '-out', dec_path],
                       check=True, env={**os.environ, 'STUFF_DATA_KEY': key})
        with open(dec_path) as f:
            return json.load(f)
    finally:
        for p in (enc_path, dec_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _fetched_at(cache):
    """Cache timestamp as a datetime; datetime.min when absent/unparseable."""
    try:
        return datetime.datetime.fromisoformat((cache or {}).get('fetchedAt') or '')
    except (TypeError, ValueError):
        return datetime.datetime.min


def refresh_if_stale(year=2026, max_age_hours=24, path=CACHE_PATH, verbose=False):
    """Refresh the cache if it's older than max_age_hours. Returns the
    cache dict (refreshed or current). A failed direct fetch falls back to
    the release copy, then to the existing cache, then to an empty-but-valid
    shape."""
    cache = load_cache(path)
    if not is_stale(cache, max_age_hours):
        return cache
    try:
        if verbose:
            print(f'  FG overrides cache stale — refreshing for season {year}')
        cache = build_cache(year=year, verbose=verbose)
        save_cache(cache, path)
        if verbose:
            print(f'  -> wrote cache to {path}')
    except Exception as e:
        if verbose:
            print(f'  WARNING: FG overrides refresh failed ({type(e).__name__}: {e})')
        try:
            rel = fetch_from_release()
        except Exception as e2:
            rel = None
            if verbose:
                print(f'  release fallback also failed ({type(e2).__name__}: {e2})')
        # Only adopt it if it actually beats what we already have.
        if rel and _fetched_at(rel) > _fetched_at(cache):
            save_cache(rel, path)
            cache = rel
            if verbose:
                print(f"  -> using CI-published cache from the release "
                      f"(fetched {rel.get('fetchedAt')})")
        if cache is None:
            return {
                'fetchedAt': '', 'season': year,
                'mlbHitters': {}, 'mlbPitchers': {}, 'aaaHitters': {},
                'aaaPitchers': {},
                'rocHitters': {},
                'rocPitchers': {},
            }
    return cache


def main():
    parser = argparse.ArgumentParser(description='Refresh FG overrides cache')
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--out', default=CACHE_PATH)
    parser.add_argument('--max-age-hours', type=float, default=0,
                        help='skip the refresh when the cache is younger than '
                             'this (default 0 = always refresh). Unlike the '
                             'old direct-fetch-only main(), this goes through '
                             'refresh_if_stale\'s full ladder — direct fetch '
                             '-> release asset -> existing cache — so a '
                             'Cloudflare-blocked morning degrades to the best '
                             'available cache instead of crashing the cron.')
    args = parser.parse_args()

    print(f'Refreshing FanGraphs overrides for {args.year}...')
    cache = refresh_if_stale(year=args.year, max_age_hours=args.max_age_hours,
                             path=args.out, verbose=True)
    print(f'\nCache at {args.out}')
    print(f'  MLB hitters:  {len(cache["mlbHitters"])}')
    print(f'  MLB pitchers: {len(cache["mlbPitchers"])}')
    print(f'  AAA hitters:  {len(cache["aaaHitters"])}')
    print(f'  AAA pitchers: {len(cache.get("aaaPitchers", {}))}')

    # Show a few samples
    print('\nSample MLB hitters:')
    for mid in list(cache['mlbHitters'].keys())[:3]:
        p = cache['mlbHitters'][mid]
        print(f"  mlbId={mid}  {p['name']:25s}  PA={p['pa']:3d}  wRC+={p['wRCplus']}")
    print('\nSample MLB pitchers:')
    for mid in list(cache['mlbPitchers'].keys())[:3]:
        p = cache['mlbPitchers'][mid]
        print(f"  mlbId={mid}  {p['name']:25s}  IP={p['ip']:5.1f}  "
              f"FIP={p['fip']}  xFIP={p['xfip']}  SIERA={p['siera']}")


if __name__ == '__main__':
    main()

"""PitcherTargets folder (~/Downloads/PitcherTargets): resolve each card to an mlbId and pull
his 2026 official lines at MLB, AAA and AA from the MLB Stats API, plus birth date and hand.

The folder holds social cards named LastFirst-vsAAA/-vsMLB.png. A card name resolves to the
mlbId of the card pool (data/_milb_fa/card_targets.csv), or, for a card made after that pool,
of the corpus player table; a name with two ids is settled by the club in the corpus. Every id
is then checked against the API's full name. From here on only the id is used.

    python3 scripts/research/milb_fa/targets_pull.py
Writes data/_milb_fa/_targets_ids.csv and data/_milb_fa/_targets_mlbapi.json.
"""
import glob, json, os, re, sys, time, unicodedata, urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', '_milb_fa')
FOLDER = os.path.expanduser('~/Downloads/PitcherTargets')
SPORTS = {1: 'MLB', 11: 'AAA', 12: 'AA'}   # levels below AA are out of scope
# A corpus name that is two players, settled by club (IND = Pittsburgh's AAA club; folder PIT).
SETTLED = {'martEyunior'.lower(): 628708}


def norm(s):
    return re.sub(r'[^a-z]', '', unicodedata.normalize('NFC', str(s)).lower())


def last_first_key(n):
    last, _, first = n.partition(',')
    return norm(last + first)


def get(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except OSError:
            time.sleep(2 + 2 * i)
    raise SystemExit(f'MLB API failed three times: {url}')


def resolve():
    ct = pd.read_csv(os.path.join(D, 'card_targets.csv'))
    ct = ct[ct.side == 'pitcher']
    pool = {}
    for n, i in zip(ct.name, ct.mlbId):
        pool.setdefault(last_first_key(n), set()).add(int(i))
    pl = pd.read_csv(os.path.join(ROOT, 'data', '_milb2026', 'players.csv.gz'))
    corp = {}
    for n, i in zip(pl.name, pl.mlbId):
        corp.setdefault(last_first_key(n), set()).add(int(i))
    rows = []
    for f in sorted(glob.glob(os.path.join(FOLDER, '**', '*.png'), recursive=True)):
        b = os.path.basename(f)
        m = re.match(r'(?:Social-Season-)?(.+)-vs(AAA|MLB)\.png$', b)
        if not m:
            continue
        rel = os.path.relpath(f, FOLDER)
        k = norm(m.group(1))
        ids = set(SETTLED.get(k) and {SETTLED[k]} or pool.get(k) or corp.get(k) or set())
        if len(ids) != 1:
            sys.exit(f'{rel}: {len(ids)} ids {sorted(ids)}; settle it in SETTLED')
        rows.append({'file': rel, 'org': rel.split(os.sep)[0], 'card': m.group(1),
                     'cardLevel': m.group(2), 'mlbId': ids.pop()})
    return pd.DataFrame(rows)


def main():
    ids = resolve()
    uniq = sorted(ids.mlbId.unique())
    print(f'{len(ids)} cards, {len(uniq)} pitchers')
    people = get('https://statsapi.mlb.com/api/v1/people?personIds=' + ','.join(map(str, uniq)))['people']
    out = {}
    for p in people:
        out[p['id']] = {'fullName': p['fullName'], 'birthDate': p.get('birthDate'),
                        'hand': p.get('pitchHand', {}).get('code'), 'height': p.get('height'),
                        'lines': {}}
    for mid in uniq:
        for sid, lvl in SPORTS.items():
            js = get(f'https://statsapi.mlb.com/api/v1/people/{mid}/stats?stats=season&group=pitching'
                     f'&season=2026&sportId={sid}&gameType=R')
            for st in js.get('stats', []):
                for sp in st.get('splits', []):
                    s = sp['stat']
                    out[mid]['lines'].setdefault(lvl, []).append(
                        {'team': sp.get('team', {}).get('name'), 'parent': sp.get('team', {}).get('parentOrgId'),
                         'G': s.get('gamesPlayed'), 'GS': s.get('gamesStarted'), 'IP': s.get('inningsPitched'),
                         'outs': s.get('outs'), 'BF': s.get('battersFaced'), 'K': s.get('strikeOuts'),
                         'BB': s.get('baseOnBalls'), 'IBB': s.get('intentionalWalks'),
                         'HBP': s.get('hitByPitch'), 'HR': s.get('homeRuns'), 'ER': s.get('earnedRuns'),
                         'GO': s.get('groundOuts'), 'AO': s.get('airOuts')})
            time.sleep(0.2)
    # name check: the API's name must match the card name, or the id is wrong
    bad = []
    for _, r in ids.drop_duplicates('mlbId').iterrows():
        api = out[r.mlbId]['fullName']
        toks = api.split()
        keys = {norm(''.join(toks[i:]) + ''.join(toks[:i])) for i in range(1, len(toks))}
        if norm(r.card) not in keys:
            bad.append((r.card, r.mlbId, api))
    print('name check mismatches (review by hand):', bad)
    ids.to_csv(os.path.join(D, '_targets_ids.csv'), index=False)
    with open(os.path.join(D, '_targets_mlbapi.json.tmp'), 'w') as f:
        json.dump({str(k): v for k, v in out.items()}, f, indent=1)
    os.replace(os.path.join(D, '_targets_mlbapi.json.tmp'), os.path.join(D, '_targets_mlbapi.json'))


if __name__ == '__main__':
    main()

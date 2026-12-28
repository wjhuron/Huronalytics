"""Pull full-season preseason projections from the FanGraphs API.

In the offseason the live engine needs full-season projections, not the
rest-of-season exports. This writes one raw file per system in the shape
tradevalue_ensemble.py reads:
  data/proj_raw/pre{season}_{bat|pit}_{system}.csv
  (Name, Team, G, GS, WAR, PlayerId, MLBAMID)
then run:  python3 scripts/tradevalue/tradevalue_ensemble.py pre{season}

A system with no rows yet (ZiPS in December) is skipped loudly. The corpus
fit weights preseason systems 0.80 Steamer / 0.20 ZiPS; Steamer alone is
the fallback until ZiPS is published.
"""

import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = Path("/Users/wallyhuron/Huronalytics")
RAW = BASE / "data" / "proj_raw"
SEASON = 2027
SYSTEMS = ("steamer", "zips")
# Cloudflare challenges browser-shaped UAs on this API; a tool UA passes
UA = {"User-Agent": "tradevalue-tool/1.0"}
URL = ("https://www.fangraphs.com/api/projections"
       "?type={sys}&stats={kind}&pos=all&team=0&players=0&lg=all")
MIN_ROWS = 1000   # a real preseason payload has thousands of players


def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    wrote = 0
    for system in SYSTEMS:
        for kind in ("bat", "pit"):
            rows = fetch(URL.format(sys=system, kind=kind))
            if len(rows) < MIN_ROWS:
                print(f"SKIP {system} {kind}: {len(rows)} rows "
                      f"(not published yet)")
                continue
            out = RAW / f"pre{SEASON}_{kind}_{system}.csv"
            tmp = out.with_suffix(".tmp")
            with open(tmp, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["Name", "Team", "G", "GS", "WAR",
                            "PlayerId", "MLBAMID"])
                for r in rows:
                    if r.get("WAR") is None:
                        continue
                    w.writerow([r["PlayerName"], r.get("Team") or "",
                                r.get("G") or "",
                                (r.get("GS") or "") if kind == "pit" else "",
                                r["WAR"], r.get("playerid") or "",
                                r.get("xMLBAMID") or ""])
            tmp.replace(out)
            wrote += 1
            print(f"{system} {kind}: {len(rows)} rows -> {out.name}")
            time.sleep(1)
    if not wrote:
        sys.exit("no projection system returned rows; nothing written")


if __name__ == "__main__":
    main()

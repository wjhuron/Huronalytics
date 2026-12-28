"""Build data/tradevalue_fg_board.csv (THE BOARD) from the FanGraphs API.

The universe builder reads a Board export with the columns below. In the
offseason FanGraphs publishes next season's preseason list one org at a
time, so the current Board is a mix:
  - an org whose {SEASON} preseason list is out  -> that list
  - every other org                              -> {SEASON-1} updated list
A player on a new list is dropped from the old one (he may have changed
orgs). Each org's source is printed.
"""

import csv
import json
import sys
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BASE = Path("/Users/wallyhuron/Huronalytics")
OUT_PATH = BASE / "data" / "tradevalue_fg_board.csv"
SEASON = 2027
MIN_ORG_ROWS = 20    # a published org list has 25-70 players (convention)
MIN_TOTAL = 1000     # a full Board has ~1,300 players
UA = {"User-Agent": "tradevalue-tool/1.0"}
URL = ("https://www.fangraphs.com/api/prospects/board/prospects-list"
       "?draft={key}&pos=all&type=0")
COLS = ["Top 100", "Org Rk", "Name", "Org", "Pos", "Current Level", "ETA",
        "FV", "Risk", "Age", "PlayerId", "BirthDate"]
EXCEL_EPOCH = date(1899, 12, 30)   # the API sends BirthDate as a serial day


def birth_iso(v):
    """'39210' -> '2007-05-08'; blank when the cell is not a serial."""
    try:
        n = int(float(str(v).strip()))
    except (TypeError, ValueError):
        return ""
    if not 20000 < n < 45000:      # 1954 .. 2023
        return ""
    return (EXCEL_EPOCH + timedelta(days=n)).isoformat()


def fetch(key):
    req = urllib.request.Request(URL.format(key=key), headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def to_row(r):
    def s(v):
        return "" if v is None else str(v).strip()
    return [s(r.get("Ovr_Rank")), s(r.get("Org_Rank")), s(r.get("playerName")),
            s(r.get("Team")), s(r.get("Position")), s(r.get("mlevel")),
            s(r.get("cETA")), s(r.get("cFV")), s(r.get("cRisk")),
            s(r.get("Age")), s(r.get("PlayerId")),
            birth_iso(r.get("BirthDate"))]


def main():
    new = fetch(f"{SEASON}prospect")
    old = fetch(f"{SEASON - 1}updated")
    by_org = {}
    for r in new:
        by_org.setdefault(r.get("Team"), []).append(r)
    new_orgs = {o for o, rows in by_org.items() if len(rows) >= MIN_ORG_ROWS}
    keep_new = [r for r in new if r.get("Team") in new_orgs]
    new_ids = {r.get("PlayerId") for r in keep_new}
    keep_old = [r for r in old
                if r.get("Team") not in new_orgs
                and r.get("PlayerId") not in new_ids]
    rows = keep_new + keep_old
    print(f"{SEASON} preseason lists used for {len(new_orgs)} orgs: "
          f"{sorted(new_orgs)} ({len(keep_new)} players)")
    print(f"{SEASON - 1} updated list used for the rest "
          f"({len(keep_old)} players)")
    if len(rows) < MIN_TOTAL:
        sys.exit(f"only {len(rows)} Board rows; refusing to write")
    tmp = OUT_PATH.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for r in rows:
            w.writerow(to_row(r))
    tmp.replace(OUT_PATH)
    print(f"Wrote {len(rows)} Board rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()

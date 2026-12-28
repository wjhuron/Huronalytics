"""Convert a browser capture of eephus.io PROSPX into data/eephus_prospx.json.

eephus.io blocks direct pulls (Cloudflare), so the data is captured from the
page context in a browser. Since late 2026 the page loads one payload,
/partials/boot?v={stamp}, with `players` (active ranked prospects, each
with surplus.value_mm on the Clemens-2026 dollar scale). The capture is
the trimmed JSON string  EEPHUS_BEGIN{...}EEPHUS_END  saved by the tool as
a [{type, text}] file.

Usage: python3 scripts/tradevalue/tradevalue_eephus.py CAPTURE.txt

The draft2026 block (name-keyed fallback for fresh draftees) is carried
from the existing file: the new payload ranks those players directly.
"""

import json
import sys
from pathlib import Path

BASE = Path("/Users/wallyhuron/Huronalytics")
OUT_PATH = BASE / "data" / "eephus_prospx.json"
MIN_PLAYERS = 1000   # the active list holds ~1,400 prospects


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    raw = Path(sys.argv[1]).read_text()
    text = raw
    if raw.lstrip().startswith("["):
        text = "".join(b.get("text", "") for b in json.loads(raw))
    a = text.find("EEPHUS_BEGIN")
    b = text.find("EEPHUS_END")
    if a < 0 or b < 0:
        sys.exit("capture markers not found; nothing written")
    body = text[a + len("EEPHUS_BEGIN"):b]
    try:
        cap = json.loads(body)
    except json.JSONDecodeError:
        # the tool returns the JS string JSON-encoded one more time
        cap = json.loads(json.loads('"' + body + '"'))
    players = [p for p in cap["players"]
               if p.get("mlbam") and p.get("valueMM") is not None]
    if len(players) < MIN_PLAYERS:
        sys.exit(f"only {len(players)} valued players; nothing written")
    ids = [p["mlbam"] for p in players]
    if len(ids) != len(set(ids)):
        sys.exit("repeated mlbam in the capture; nothing written")
    old = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    out = {"generated": cap["generated"], "players": players,
           "draft2026": old.get("draft2026", [])}
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False))
    tmp.replace(OUT_PATH)
    print(f"Wrote {len(players)} prospects (generated {cap['generated']}), "
          f"{len(out['draft2026'])} carried draft rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()

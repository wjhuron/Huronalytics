# The data-load states of the site

State machine of how `index.html` loads its data (`js/data.js`, `js/app.js`):
the states a visitor's page can be in, what is enabled in each, and the invalid
states that can be reached. Audited 2026-11-29 (code read; one candidate
reproduced in the browser on the local preview, port 8899).

Keep this file current: change it with any change to the chunk split
(`data_core` / `data_tables` / `data_heavy`), to `DataStore.load`, or to
`handleRoute` / `enableMicroFilters` in `js/app.js`. Line numbers are as of the
audit date.

Evidence labels: **browser** = reproduced on the preview. **checked** = read in
the code by the auditor. **reported** = found by a code-reading subagent and not
re-read.

## 1. States

| State | Loaded | What works |
|---|---|---|
| S0 | Nothing. Overlay shown | Nothing |
| S1 Core | `data_core`: pitcher rows, `metadata` | Pitcher Stats. vs Hand and the date inputs are disabled, the view toggle is hidden |
| S2 Tables | plus `data_tables`: pitch rows, hitter rows, free-agent ids | Every tab shows shipped season rows. Filters as S1 |
| S3 Heavy | plus `data_heavy`: micro data, hitter details. `Aggregator.loaded` | Everything |
| S1x | Core failed | "Error loading data. Please refresh." |
| S2x | Tables failed | Pitcher Stats only, under a line that says so. Heavy still loads after it, so `heavyReady` does NOT imply `tablesReady` here |
| S3x | Heavy failed | Season rows under a line that says splits, dates, team view and player pages are unavailable; filters stay disabled |
| Shard pending | A player's `pitchdetails` shard is in flight | The player page waits; a failed shard is retried on the next open |

## 2. Transitions

| Trigger | Awaited | On failure |
|---|---|---|
| `DataStore.load()` (core) | Yes, first paint | Error text. No retry |
| Tables + `free_agents.json` | No, background | `console.error` only. No retry, no message |
| Heavy (starts after tables, also when tables failed) | No, background | `console.error` only. No retry, no message |
| Shard | On player open and on idle prefetch | Memo dropped, retried on the next use |

No fetch has a timeout (no `AbortController` in `js/data.js`, checked): a stalled
request holds its state for good. No request carries a generation token, so a
slow response is never dropped in favour of a newer one (reported).

Versions: every chunk URL carries the one `?v=` stamp read from the `data.js`
script tag, and only `data_core` carries `metadata`. Nothing compares the chunks
with each other (reported).

## 3. Invalid states that can be reached

| # | What the visitor sees | How it is reached | Evidence | Status |
|---|---|---|---|---|
| L1 | A shared team-view link opens the player view, and the URL loses `view=team` | Fresh load of `#pitchers/stats?view=team`. `handleRoute` runs right after core, when `Aggregator.loaded` is always false, so `viewMode` becomes `player`; `saveURLState` then rewrites the hash | Browser: the hash became `#pitchers/stats?sort=hpERA&dir=asc` at load. Checked: `app.js:288` | Fixed 2026-11-29 (`pendingTeamView`): the request is kept, `view=team` stays in the URL, and the view switches when the micro data arrives. Browser: 30 team rows, hash intact |
| L2 | A deep link with `vsHand` or dates shows SEASON rows under a control that reads "L" | Fresh load of `#hitters/stats?vsHand=L`. The control is set while disabled, and until heavy arrives the table is the shipped season rows. It corrects itself in S3; if heavy fails it stays wrong | Reported. On the local preview heavy arrived in 1.7 s, so the wrong rows were not caught on screen. A slow connection is needed | Fixed 2026-11-29: `refresh` renders nothing and shows a line above the table ("Loading the full data for this filter") until the data exists, and the failure text if it never arrives. Browser: both texts seen, the second on a copy of the site with no `data_heavy` |
| L3 | A hitter tab that never renders, with no message | `data_tables` fails. `refresh` on any non-pitcher tab returns early and waits for a callback that never fires. Heavy still loads, so the view toggle appears and Team does nothing | Checked: `app.js:1159-1161`; the tables failure path logs to the console only (`data.js:348-351`) | Fixed 2026-11-29: `DataStore.whenTablesFail`; a tab that cannot render empties its body and shows one line ("only the Pitcher Stats table is available"). Browser, on a copy of the site with no `data_tables`: Hitters tab and team view show the line and no rows, Pitcher Stats still renders 50 rows |
| L4 | A player link that shows an empty table for a long time, or for good | Fresh load of `#player=<id>`: `handleRoute` returns before `showHome` or `refresh`, the overlay is removed, and the open is queued until heavy (29.6 MB) arrives. Permanent if heavy fails or the id is unknown. Also: a name click before S3 is queued, and opens later OVER whatever the visitor moved to; two quick clicks open in shard-arrival order | Checked: the early return at `app.js:229-234`. The queue and the ordering are reported | Fixed 2026-11-29: a direct link keeps the loading overlay until the data is in, an unknown id goes to `#home`, a failed load goes to the pitcher board under the failure line; a click before S3 keeps ONE queued open and drops it if the hash changed; a shard that arrives late no longer overrides a newer open. Browser: direct link, unknown id and failed load checked. The click-before-S3 and two-click paths are not reproduced (the data arrives in under 2 s locally) |
| L5 | "Error loading data. Please refresh." although the data loaded | `localStorage.getItem('compactMode')` in `setupToolbar` has no `try`. With site data blocked it throws inside the load chain, and the catch prints the load error | Checked: `app.js:1294` | Fixed 2026-11-29: both `compactMode` storage calls are guarded. Browser, on a copy whose `localStorage` getter throws: the page loads 50 rows with no error text, and the compact toggle works |
| L6 | Mixed deploys in one tab: `metadata` from deploy A, micro rows from deploy B | A tab loads core, a deploy lands, and heavy or a shard then arrives under the old stamp's URL with new content. K% and BB% lose the official-TBF value for pitchers who pitched since (`pa === pre.pa` fails); a removed shard gives the no-data path. A reload repairs it | Reported, and it depends on how the host caches a stamped URL across a deploy | Open, low |
| L7 | vs Hand and the view toggle enabled with no micro data behind them | Heavy arrives without `microData`. `Aggregator.load` swallows the failed fallback fetch, and `enableMicroFilters` enables the controls without a check | Checked: `aggregator.js:100-110`, `app.js:143-145` | Fixed 2026-11-29: `enableMicroFilters` returns when `Aggregator.loaded` is false, and `refresh` shows the failure line. Browser, on a copy whose `Aggregator.load` settles unloaded: vs Hand stays disabled, the toggle stays hidden, the line shows |

Also found and fixed on 2026-11-29 while testing L4: the heavy-ready `refresh()` ran
`saveURLState` while the HOME page was showing and replaced an empty hash with
`#pitchers/stats?sort=hpERA&dir=asc`, so a reload of the home page landed on the pitcher
board. `saveURLState` now returns when `currentSection` is `home` (browser: the hash stays
empty).

A failed `data_heavy` is no longer silent: `DataStore.whenHeavyFails` runs its callbacks
and `app.js` shows one line above the table. A failed `data_tables` does the same through
`DataStore.whenTablesFail`. Neither chunk is retried: the line tells the visitor to reload.

## 4. Looked for and not found

- A DOM lookup guarded by `if (el)` whose id is missing from `index.html` (the
  `vs-hand-select` failure of 2026-10-08): none in `js/app.js`; `js/data.js` has
  no DOM lookup (reported).
- Saved state that can blank a table: `localStorage` holds only `compactMode`
  and a validated `xmoveBasis`; no column set persists (reported).

## 5. The common cause

L1, L2 and L4 are one defect: `handleRoute` applies URL state once, right after
core, and nothing applies it again when tables or heavy arrive. L3 and the
failed-heavy half of L2 and L4 are a second one: a failed background chunk has
no retry and no message.

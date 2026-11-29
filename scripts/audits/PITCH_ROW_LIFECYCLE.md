# The life of a sheet pitch row

State machine of one pitch row in the division workbooks and `MiLB2026`: its
states, the invariants each writer assumes, and the invalid states the code can
reach. Audited 2026-11-29 (code read plus checks on the pitch pickle built
2026-11-29 11:18, 757,966 rows, games through 2026-09-27).

Keep this file current: when a writer changes how it finds a row, what it
overwrites, or what it assumes ran before it, change the tables here in the same
commit. Line numbers are as of the audit date and will drift; the function and
constant names are the stable reference.

Evidence labels: **checked** = read in the code by the auditor or measured on
the pickle. **reported** = found by a code-reading subagent and not re-read.

## 1. States

| # | State | What the row holds | Entered by |
|---|---|---|---|
| S0 | Absent | Nothing | |
| S1 | Appended | Feed columns. PlateX/PlateZ on the Savant plane if `gf` answered, else the FEED plane with no marker on the row. Barrel is the EV/LA estimate. `Stuff+`, `Loc+` blank | `scrapers/pitcher2026.py` then `sheets_append.push_team_data` |
| S1m | Marker | A no-pitch IBB: `PitchID` ends `_00`, Event `Intent Walk`, every measurement blank. Terminal: no later stage writes it | `scripts/ops/write_missing_ibb.py` |
| S2 | Supplemented | Savant columns: ArmAngle, RunExp, xBA/xSLG/xwOBA, Outs, Runners, Barrel (official), bat tracking, Savant PlateX/PlateZ | `scrapers/backfill_supplement.py` |
| S3 | Reconciled | Feed and Savant columns re-checked against source; accepted drift written | `scrapers/backfill_full.py --apply` |
| S4a | Neutral movement | `xIndVrtBrk`, `xHorzBrk` | `scripts/builders/backfill_neutral_movement.py` |
| S4b | Neutral metrics | `xVelocity`, `xSpinRate`, `xExtension`, `xArmAngle`, `xVAA`, `xHAA`, and the hitter x columns | `scripts/builders/backfill_neutral_metrics.py` |
| S5 | Graded | `Stuff+`, `Loc+` integers | `scripts/ci/sheets_write_grades.py` in CI |

A row is never "done". S2 through S5 re-run over every row, and S3 can send a
row back: a raw-column write makes S4b and S5 out of date.

## 2. Transitions

| Writer | Finds the row by | Check at write time | Overwrites or fills | Assumes |
|---|---|---|---|---|
| Append (S0 to S1) | `len(column A) + 1`, one `ws.update` per tab | `PitchID` not already in the tab | Append only. Never updates an existing row | No other writer between its read and its write. `PTeam` is stable. A pitch goes to the pitcher's tab only |
| Supplement (S1 to S2) | Row number from its own read | None | `ALWAYS_OVERWRITE_COLS` fill and overwrite; `OVERWRITE_ONLY_COLS` overwrite only, never fill. A Savant null never clears a cell | Rows do not move during the Savant download. Savant `pitch_number` minus automatic balls equals the feed number |
| Reconcile (S2 to S3) | Row number from its own read | None | `IN_SCOPE` columns. Never PlateX/PlateZ, Pitch Type, grades, or the six x metrics. Never blanks a cell | Rows do not move. The parsed-feed cache is current |
| Neutral movement (to S4a) | Row number; column by header name | `check_rows_unmoved` | Recomputes every row. Large moves are listed, and written | The weather sidecar is current |
| Neutral metrics (to S4b) | Row number; column block by header name | None | Recomputes every row | S4a is current on the sheet. Raw columns are final |
| Grades (to S5) | Row number from the pipeline read (`tab\trow`); columns X:Y guarded by header | None | Full overwrite of every row, blank where no grade | No row moved between the pipeline read and the write |
| `fix_duplicate_pa_events` | Cached `_sheet_row`, then `PitchID` re-check, then lookup by `PitchID` | Yes | Clears `PA_OUTCOME_COLUMNS` on the stale row | The highest pitch number is the terminal pitch |
| `fix_pitch_types` | Fresh read, `PitchID` map | Yes | Pitch Type | |
| `append_missing_pitches` | `last + 1` from a fresh read | `PitchID`, same tab only | Append. Leaves the x columns and Savant plane blank | No other append lands during its run |

No audited tool inserts, deletes or sorts rows (reported). Only a manual edit
during a run shifts a row number, and then five writers put values on the wrong
row with no error.

## 3. Invariants and their state on 2026-11-29

All checked on the pickle.

| Invariant | Result |
|---|---|
| One row per `PitchID` | Holds. 757,966 rows, 757,966 ids |
| Pitch numbers in an at-bat run 1..N with no gap | Holds. 195,163 at-bats |
| At most one Event per at-bat, on the last pitch | Holds |
| No ball in play on a non-final pitch | Holds |
| `Count` is one of the 12 values | Holds |
| One Game Date per gamePk | Holds. 2,577 games |
| MLB row's tab equals `PTeam` | Holds. 714,483 rows |
| Stored `xIndVrtBrk` / `xHorzBrk` equal a recompute from the row and the sidecar | Holds. 755,411 rows, none off by 0.15 in or more |
| Neutral minus tracked is constant within a game (Velocity, Spin Rate, Extension, ArmAngle) | Holds. No row departs from its game |
| Every row carries the `_raw` keys (no tab read as tracked) | Holds |
| Every real pitch has `RunExp` | 7 exceptions, all in at-bat `824212_043` (below) |

Count sequences: 176 at-bats have a count that advances with no row between
(automatic ball or strike). That is expected, and it is the population where a
join on Savant's raw `pitch_number` would go wrong.

## 4. Anomalies in the data

- **`824212_043`** (Bello, 2026-03-31, BOS tab): pitches 3 to 9 have no `RunExp`,
  and pitch 3 is a Swinging Strike at 0-2 after which the at-bat continues. Cause
  not found.
- **17 rows** carry a bat speed on a take (Ball, Called Strike, one Hit By Pitch).
  One of them (`822768_044_05`) is in a count-jump at-bat.
- **1 ball in play** has Barrel 6 and no xwOBA.

## 5. Invalid states the code can reach

None of these shows in the data of section 3. They are latent. Fixes of 2026-11-29 were tested offline with stub worksheets
(19 checks); none has run against a live sheet yet.

| # | State | How it is reached | Evidence | Status |
|---|---|---|---|---|
| R1 | A game appended twice in one batch | `get_team_games` in `scrapers/pitcher2026.py` gates on `abstractGameState == "Final"`. A postponed game is Final on its original date and the makeup reuses the gamePk. A date range that spans both downloads it twice; the append compares new rows with the sheet only, not with each other | Gate checked. `pipeline/fetch.py` already uses `codedGameState == 'F'` (`_game_is_completed`). Batch dedupe reported | Fixed 2026-11-29: the gate is `codedGameState == 'F'` and a gamePk is taken once per pull. Tested on a stub schedule. A game at coded `O` (game over, not yet final) is now skipped until it is final |
| R2 | Every pre-2026-10-09 IBB marker duplicated | `scrapers/backfill_ibb.py --apply` reads the same CSV as `write_missing_ibb.py` but has no legacy-id check | Checked: `_legacy_id` exists only in `write_missing_ibb.py` | Fixed 2026-11-29: `--apply` exits with the two commands to use; the dry run stays. The file is untracked |
| R3 | A card prints grades from an older bundle | A tab's grade write fails (the CI step is continue-on-error) or the dump is missing, so old cells stay. `_atom_of` in `cards/pitcher.py` reads the sheet cell first and computes only when it is blank | Checked (`_atom_of`). | Partly fixed 2026-11-29: the grade writer raises a GitHub error annotation for a missing dump and for each tab it fails to write, and its docstring now names the card as a reader. The card still trusts the cell; a fix there needs a decision |
| R4 | Neutral metrics in newer air than the neutral movement beside them | A dry run of the movement backfill upgrades and SAVES `data/game_weather_rs.json` (forecast to archive) before the apply gate, unless `NO_SIDECAR=1`. A metrics apply then uses the new air on old-air x movement | Checked | Fixed 2026-11-29: the record is saved on an `APPLY=1` run only. Tested with a stub run |
| R5 | Reviewable changes silenced by a dry run | `backfill_full` records what it surfaced by default (`record=not a.no_record`), dry run included. The next `--apply` classes those cells as already offered | Checked | Not a defect. It is the 2026-08-17 rule: a value already surfaced is not raised again, and reviewed changes land through `--decisions-from`. The report text says so and names `--no-record` |
| R6 | One scrape overwrites another on the same tab | Two invocations both read column A, then both write to the same fixed start row | Reported | Fixed 2026-11-29 for runs on this machine: `push_team_data` holds a per-tab file lock from its dedupe read to its write. Tested with two processes. `append_missing_pitches` re-reads its target row and stops if it is no longer empty |
| R7 | Stale neutral twin after a raw write | `backfill_full` writes Velocity, Spin Rate, Extension, ArmAngle, VAA, HAA and never the x twins; `append_missing_pitches` leaves them blank. Only a manual `backfill_neutral_metrics.py` run repairs it. No tool enforces the order | Reported. Section 3 shows it is repaired today | Announced 2026-11-29, not enforced: `backfill_full --apply` prints an OWED line that names the neutral backfills when a tracked source column changed (`NEUTRAL_SOURCE_COLS`), and `append_missing_pitches` prints the four owed steps. Tested |
| R8 | A held x movement cell that is wrong for good | Until 2026-11-29 the movement backfill kept the OLD x when old x over new raw fell outside 0.90 to 1.40, a band that described the old density model. Under nm1 valid cells sit outside it (0.75% of IVB and 1.8% of HB rows, Coors first), so a corrected raw value could not move its x | Checked on the pickle and on a read of NEW and R5 (2026-11-29): the band covered 3,293 NEW and 773 R5 cells, and 4 of those differed from the model value | Fixed 2026-11-29: the hold is removed. Every x cell follows its raw value and the air. A cell that moves by more than `LARGE_CHANGE_IN` (1.0 in, a reporting convention) is listed in a dated CSV and still written. Tested with a stub run |
| R9 | Values on the wrong row | Supplement, reconcile, both neutral backfills and the grade writer address rows by position from an earlier read | Reported. Needs a manual sort or delete during a run | Fixed 2026-11-29 for four of five writers: supplement, reconcile and both neutral backfills call `check_rows_unmoved` (`scrapers/sheets_append.py`) right before the write and write nothing to a tab whose rows moved. Tested. The grade writer is NOT covered: its dump is keyed `tab\trow` with no PitchID, so the check needs a pipeline output change |

## 6. Looked for and not found

- `Count` stored as a date after a supplement or reconcile write (no text force
  on those paths). Zero such cells in the data. The whole-column format may be
  what prevents it; not established.
- A Savant at-bat with a missing mid-PA pitch shifting later pitches by one
  (the supplement renumbers by cumulative sum). No sign in the data.
- The scrape's Savant merge on raw `pitch_number` leaving a neighbour's values
  after an automatic ball. Extension is at 4 decimals on all 754,234 rows, so the
  2-decimal Savant-derived value that would mark it is absent.

## 7. Not checked

The pickle drops marker rows and holds no NEW or R5 rows, so these need a Sheets
read: duplicate IBB markers, a ROC/AAA marker dated in UTC
(`enumerate_missing_ibb.py` takes `about.startTime[:10]` for ROC rows, reported),
rows still on the feed plane for PlateX/PlateZ, and sheet grades against the
grade dump of the same run.

## 8. Order that the code does not enforce

1. `backfill_supplement` before `backfill_neutral_metrics` (ArmAngle arrives with the supplement).
2. `backfill_neutral_movement` before `backfill_neutral_metrics` (the angles read x movement).
3. `backfill_neutral_metrics` after any `backfill_full --apply` and after `append_missing_pitches`.
4. `backfill_supplement` and `fix_unformatted_blocks` after `append_missing_pitches`.
5. A fresh pickle before `enumerate_missing_ibb` and before `fix_duplicate_pa_events`.
6. A CI run after `fix_pitch_types` and after any append, so the grades match the rows.

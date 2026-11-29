# The states of the local checkout

State machine of `~/Huronalytics` on this machine: who writes the worktree, the
index and `HEAD`, what each writer assumes, and the invalid states that can be
reached. Audited 2026-11-29 (code read, plus the auto-pull log
`~/Library/Logs/huronalytics-autopull.log`, 2,719 lines).

Keep this file current: change it with any change to `scripts/auto-pull.sh`,
`.githooks/pre-commit`, the commit step of
`.github/workflows/update-leaderboard.yml`, or
`scripts/tools/golden_harness/golden_run.py`.

Evidence labels: **checked** = read in the code or measured in the log.
**derived** = follows from checked code, not observed.

## 1. Writers

| Writer | Trigger | Writes | Assumes |
|---|---|---|---|
| A session or Wally | Any time | Worktree, index, `HEAD` | Nothing else moves the tree under it |
| `scripts/auto-pull.sh` (launchd `com.huronalytics.autopull`, KeepAlive) | Every 120 s, only when `origin/main` has commits `HEAD` lacks | `git pull --rebase --autostash`: stashes EVERY uncommitted change, moves `HEAD`, rebases unpushed local commits, pops the stash | The tree has no unmerged path. No process writes a tracked file during the stash window. Unpushed local commits rebase cleanly |
| CI (`update-leaderboard`) | Manual dispatch | Pushes one commit to `origin/main`: `data/ index.html trade.html catch.html css/ js/ stuff_plus/pitcher_stuff.csv` | No push lands on `main` during the run that touches a path it commits |
| Local `python3 -m pipeline.process_data` | By hand | `data/`, the `?v=` stamp in `index.html`, `trade.html`, `catch.html` | Its output is never committed |
| Golden run | By hand | Runs the pipeline, then copies back from `prestate/` every watched file (`data`, `js`, `index.html`) whose mtime is newer than the run's start | Nothing but the pipeline wrote a watched file during the run |
| `.githooks/pre-commit` | A commit that includes a `js/` or `css/` file | Stamps `index.html` and `catch.html` in the worktree and `git add`s them | The commit's path list includes both pages |

## 2. States

| State | How to see it | Safe to commit | Safe to start a pipeline or golden run |
|---|---|---|---|
| W0 Level | `git status -sb` shows no ahead/behind | Yes | Yes, if no CI run is in flight |
| W1 Ahead (unpushed commits) | `[ahead N]` | Yes | Yes |
| W2 CI in flight | `gh run list --workflow update-leaderboard.yml --limit 1` | Yes, but do not push | No: its push arrives mid-run through auto-pull |
| W3 Behind (origin has new commits) | `[behind N]`; lasts up to 120 s | No: wait for the pull | No |
| W4 Stash window | A pull is running; the worktree briefly holds NO uncommitted change | No | No |
| W5 Conflicted | `UU` paths; `git stash list` holds an `autostash` | No | No |
| W6 Stuck | W5, or a rebase conflict in an unpushed commit, while origin moves on: every 120 s the pull fails again | No | No |
| W7 Golden run in flight | The harness process is alive | Only paths outside `data`, `js`, `index.html` | No |

## 3. What the log shows

Checked on the log (it is appended to, never rotated):

| Count | Line |
|---|---|
| 169 | `Updated to <hash>` (a pull that worked) |
| 276 | `PULL FAILED` |
| 269 | `Pulling is not possible because you have unmerged files` |
| 8 | `Applying autostash resulted in conflicts` |
| 5 | `would be overwritten` |

The longest run of failures with no success between them is **269**: about nine
hours in state W6, with one line every two minutes in a log nobody reads. So
8 real conflicts produced 276 failure lines, and the checkout fell behind origin
for the whole time without any signal in a session.

## 4. Invalid states that can be reached

| # | State | How it is reached | Evidence | Status |
|---|---|---|---|---|
| T1 | A CI run loses its whole output to a stamp conflict in `catch.html` | A `js/` or `css/` commit is pushed during a run. The pre-commit hook stamped `index.html` AND `catch.html`; the pipeline stamps both too, plus `trade.html`. The workflow's rebase resolver handles `UU index.html` only, so `rebase --continue` fails on `catch.html`, the step aborts, and the run's output (and a retrain's bundle) is dropped | Checked: the resolver greps `^UU index.html$` and re-stamps that one file. Failure log 2026-08-23 (v14 retrain lost) is this path | Fixed 2026-11-29: the step re-stamps every conflicted page of `index.html`, `trade.html`, `catch.html` against main and continues; any other unmerged path still aborts. Tested by running the step's own text in throwaway repos (13 checks; the old step fails the same case). Not yet exercised by a real run |
| T2 | The checkout is stuck behind origin for hours | A pull leaves `UU` paths (T4), or an unpushed local commit conflicts in the rebase. Each later cycle fails, and each failed rebase that got as far as the autostash re-stashes and re-applies every dirty file | Checked in the log: 269 consecutive failures. `auto-pull.sh` prints to the log only | Fixed 2026-11-29: a blocked state is logged ONCE and raised as a macOS notification; an unmerged tree is not pulled over, and a failed pull is not retried until `HEAD` or `origin/main` moves. Tested in throwaway repos (11 checks). The launchd job runs the OLD script until it is restarted: `launchctl kickstart -k gui/$(id -u)/com.huronalytics.autopull` |
| T3 | Uncommitted edits vanish from the worktree during a pull | The autostash reverts every dirty tracked file to `HEAD` for the length of the rebase. A tool that reads a file then sees the committed text, and an edit by exact string fails or lands on the wrong base. A process that WRITES a tracked file in the window makes the pop fail for it; the edits then live only in `git stash list` | Derived. The 8 `autostash resulted in conflicts` lines are the pop failing | Open. A session cannot see the window; `git status -sb` before a write to a dirty file shows `[behind N]` when one is due |
| T4 | A pull lands in the middle of a local pipeline or golden run | The run starts in W2 or W3. The stash takes the pipeline's half-written `data/` files, the pop conflicts on the ones the pipeline rewrote, and the pop also STAGES every other dirty file | Failure log 2026-09-14 (1,343 staged, 47 unmerged). Nothing checked W2/W3 before a run started | Fixed 2026-11-29 for Claude sessions: the guard hook (`.claude/hooks/guard_bash.py`, local, gitignored) refuses `golden_run.py run` and `python -m pipeline.process_data` while a CI run is in flight or `origin/main` is ahead. A run typed in a terminal is not covered |
| T5 | After a golden run, `data/` holds OLD artifacts that `git status` shows as modified | A pull lands mid-run and updates `data/*.json` to the new `HEAD`. Those files now have an mtime after the run's start, so the harness "restores" them from `prestate/`, the pre-pull copy | Checked: the manifest takes every watched file with `st_mtime > marker`, and the restore loop copies `prestate/` over each one. The failure log covers the carried-key diff (2026-08-28) and another session's scratch (2026-11-19), not this | Announced 2026-11-29: `golden_run.py run` compares `HEAD` before and after; when it moved it prints that the run is not valid and the `git checkout HEAD -- <files>` lines for the files it overwrote. The helper is tested; the warning has not fired in a real run |
| T6 | A pathspec commit of `js/` leaves the real index one stamp behind | `git commit -- <paths>` uses a temporary index, and the hook's `git add` of the pages goes there | Failure log 2026-10-24 | Known. `/commit-js` runs the `git reset -q -- index.html catch.html` |
| T7 | A session commits or resets another session's staged paths | Sessions share one index | Failure log (concurrent sessions) | Known. The guard hook refuses a bare `git commit` |

## 5. Rules that follow

1. Before a local pipeline run, a golden run, or a long backfill: no CI run in
   flight, and `git status -sb` shows no `behind`.
2. Before an edit to a file with uncommitted changes, when a CI run has just
   finished: wait for the `Updated to` line, or run `git status -sb`.
3. After any `PULL FAILED` in the log, run `/fix-autopull` before more work.
4. Never push a `js/` or `css/` commit while a run is in flight (the guard hook
   refuses the push).

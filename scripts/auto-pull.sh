#!/bin/bash
# Auto-pull: watches for new pipeline commits and pulls automatically.
# Runs every 2 minutes. Only pulls when origin/main has new commits.
# --autostash handles a dirty working tree by stashing → rebasing → restoring.
# Stderr on git pull is NOT suppressed so failures are visible in the log.
#
# It does NOT retry a pull that cannot succeed. Until 2026-11-29 it tried again
# every cycle: 8 real conflicts produced 276 "PULL FAILED" lines, one run of 269
# in a row (about nine hours behind origin), in a log nobody was reading, and
# each failed rebase re-stashed and re-applied every dirty file
# (scripts/audits/WORKTREE_STATES.md, T2). Now a blocked state is logged ONCE,
# raised as a macOS notification, and left alone until something changes: the
# unmerged paths are resolved, or HEAD or origin/main moves.
#
# Test hooks (never set under launchd): AUTOPULL_REPO, AUTOPULL_INTERVAL,
# AUTOPULL_CYCLES (stop after N cycles), AUTOPULL_NOTIFY=0.

REPO_DIR="${AUTOPULL_REPO:-$HOME/Huronalytics}"
INTERVAL="${AUTOPULL_INTERVAL:-120}"  # seconds between checks

cd "$REPO_DIR" || exit 1

log() { echo "[$(date '+%H:%M:%S')] $*"; }

notify() {
  [ "${AUTOPULL_NOTIFY:-1}" = "0" ] && return 0
  osascript -e "display notification \"$1\" with title \"Huronalytics auto-pull\"" >/dev/null 2>&1 || true
}

blocked=""      # why the last cycle could not pull; empty when healthy
cycles=0

while true; do
  git fetch origin main --quiet 2>/dev/null

  # Only pull when origin/main has commits we don't have. Comparing hashes
  # directly (the previous check) treats local-ahead and remote-ahead the
  # same, so unpushed local commits made every cycle a no-op pull that still
  # touched the working tree via --autostash.
  if [ "$(git rev-list HEAD..origin/main --count 2>/dev/null)" -gt 0 ] 2>/dev/null; then
    unmerged=$(git diff --name-only --diff-filter=U 2>/dev/null | wc -l | tr -d ' ')
    state="$(git rev-parse HEAD 2>/dev/null) $(git rev-parse origin/main 2>/dev/null)"
    if [ "$unmerged" -gt 0 ]; then
      # A pull cannot run over unmerged paths. Say so once, not every cycle.
      if [ "$blocked" != "unmerged" ]; then
        log "BLOCKED: $unmerged unmerged path(s); origin/main is ahead and will NOT be pulled until they are resolved. Run /fix-autopull in a Claude session."
        notify "Blocked: $unmerged unmerged file(s). The checkout is behind origin. Run /fix-autopull."
        blocked="unmerged"
      fi
    elif [ "$blocked" = "failed $state" ]; then
      :   # the same pull already failed and neither side has moved: do not churn the worktree again
    else
      log "New commits detected, pulling..."
      if git pull --rebase --autostash origin main --quiet; then
        log "Updated to $(git rev-parse --short HEAD)"
        blocked=""
      else
        log "PULL FAILED — aborting rebase. Manual intervention needed. Not retried until HEAD or origin/main moves; run /fix-autopull in a Claude session."
        git rebase --abort 2>/dev/null
        # Recover any autostash that didn't get popped due to the failed rebase
        git stash list | grep -q 'autostash' && \
          log "Autostash still present; run 'git stash pop' manually when ready."
        notify "Pull failed. The checkout is behind origin. Run /fix-autopull."
        blocked="failed $state"
      fi
    fi
  elif [ -n "$blocked" ]; then
    log "No longer behind origin; auto-pull is healthy again."
    blocked=""
  fi

  cycles=$((cycles + 1))
  if [ -n "$AUTOPULL_CYCLES" ] && [ "$cycles" -ge "$AUTOPULL_CYCLES" ]; then exit 0; fi
  sleep "$INTERVAL"
done

#!/usr/bin/env bash
# On the VM, as the engineer: switch to a phase and start the research loop for it.
# Usage: deploy/run_phase.sh online|protected
set -euo pipefail
PHASE="${1:?usage: deploy/run_phase.sh online|protected}"
CODE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${SCI_PYTHON:-python3}"
cd "$CODE"

case "$PHASE" in
  online)    OTHER=protected; STORE=/srv/sci/public;    OTHER_STORE=/srv/sci/protected; EXTRA=() ;;
  protected) OTHER=online;    STORE=/srv/sci/protected; OTHER_STORE=/srv/sci/public;    EXTRA=(--public /srv/sci/public) ;;
  *) echo "phase must be online or protected" >&2; exit 2 ;;
esac
cfg() { "$PY" -c "from gpu.common import load_config; c = load_config(); print($1)"; }
STATE="$(cfg 'c["state_dir"]')"
LOOP_USER="$(cfg "c['phases']['$PHASE']['loop_user']")"
OTHER_USER="$(cfg "c['phases']['$OTHER']['loop_user']")"
# One pid folder per phase, each writable only by that phase's loop user (no folder both phases can write).
PIDFILE="$STATE/loop_$PHASE/loop.pid"

# 1. Ask the running loop to stop, wait up to 120 s, then kill it.
# Both phases are checked, so restarting the same phase never leaves two loops running.
sudo -n -u "$OTHER_USER" touch "$OTHER_STORE/STOP" 2>/dev/null || true
sudo -n -u "$LOOP_USER" touch "$STORE/STOP" 2>/dev/null || true
for OLD in "$STATE/loop_$OTHER/loop.pid" "$PIDFILE"; do
  for _ in $(seq 120); do [ -e "$OLD" ] || break; sleep 1; done
  if [ -e "$OLD" ]; then
    PID="$(sudo -n cat "$OLD")"
    echo "loop did not stop within 120 s; killing pid $PID"
    sudo -n kill -TERM "$PID" 2>/dev/null || true; sleep 10
    sudo -n kill -KILL "$PID" 2>/dev/null || true
    sudo -n rm -f "$OLD"
  fi
done

# 2. Fresh server for the new phase (stop, drain check, scrub, driver check, start).
"$PY" -m gpu.phase switch "$PHASE"

# 3. Start the loop as the phase's loop user.
sudo -n -u "$LOOP_USER" rm -f "$STORE/STOP"
HOME_DIR="/srv/sci/home/$LOOP_USER"
sudo -n -u "$LOOP_USER" env HOME="$HOME_DIR" XDG_CACHE_HOME="$HOME_DIR/.cache" \
  nohup "$PY" -m scientist.loop --phase "$PHASE" --store "$STORE" "${EXTRA[@]}" --gate --idle-sleep 300 --pidfile "$PIDFILE" \
  >> "$HOME_DIR/loop.log" 2>&1 < /dev/null &
echo "loop started: phase=$PHASE user=$LOOP_USER"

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
# The pid file is written by a loop user, so its content is not trusted: it must be a plain number, the
# process must belong to that loop user and be a research loop, and it is signalled as that user, never as root.
stop_loop() {  # stop_loop PIDFILE USER
  local file="$1" user="$2" pid
  for _ in $(seq 120); do [ -e "$file" ] || [ -L "$file" ] || return 0; sleep 1; done
  if [ -L "$file" ]; then echo "refusing to use $file: it is a symlink" >&2; exit 1; fi
  pid="$(head -c 16 "$file" 2>/dev/null | tr -d '[:space:]')"
  case "$pid" in
    ''|*[!0-9]*) echo "refusing to use $file: its content is not a process id" >&2; exit 1 ;;
  esac
  if [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$(id -u "$user")" ] \
     && ps -o args= -p "$pid" 2>/dev/null | grep -q 'scientist\.loop'; then
    echo "loop did not stop within 120 s; stopping pid $pid as $user"
    sudo -n -u "$user" kill -TERM "$pid" 2>/dev/null || true; sleep 10
    sudo -n -u "$user" kill -KILL "$pid" 2>/dev/null || true
  else
    echo "pid $pid is not a research loop of $user; leaving it alone"
  fi
  sudo -n -u "$user" rm -f "$file"
}
sudo -n -u "$OTHER_USER" touch "$OTHER_STORE/STOP" 2>/dev/null || true
sudo -n -u "$LOOP_USER" touch "$STORE/STOP" 2>/dev/null || true
stop_loop "$STATE/loop_$OTHER/loop.pid" "$OTHER_USER"
stop_loop "$PIDFILE" "$LOOP_USER"

# 2. Fresh server for the new phase (stop, drain check, scrub, driver check, start).
"$PY" -m gpu.phase switch "$PHASE"

# 3. Start the loop as the phase's loop user.
sudo -n -u "$LOOP_USER" rm -f "$STORE/STOP"
HOME_DIR="/srv/sci/home/$LOOP_USER"
sudo -n -u "$LOOP_USER" env HOME="$HOME_DIR" XDG_CACHE_HOME="$HOME_DIR/.cache" \
  nohup "$PY" -m scientist.loop --phase "$PHASE" --store "$STORE" "${EXTRA[@]}" --gate --idle-sleep 300 --pidfile "$PIDFILE" \
  >> "$HOME_DIR/loop.log" 2>&1 < /dev/null &
echo "loop started: phase=$PHASE user=$LOOP_USER"

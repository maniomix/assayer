#!/usr/bin/env bash
# Pull both stores from the VM every INTERVAL seconds (no --delete; partial files kept).
# Usage: SCI_PUBLIC_DEST=... SCI_PROTECTED_DEST=... SCI_PULL_LOG=... deploy/pull.sh HOST [INTERVAL=300]
# Log line (tab-separated): time, run label, files transferred, bytes, status. Prints counts only.
set -uo pipefail
HOST="${1:?usage: deploy/pull.sh HOST [INTERVAL]}"
INTERVAL="${2:-300}"
: "${SCI_PUBLIC_DEST:?set SCI_PUBLIC_DEST}" "${SCI_PROTECTED_DEST:?set SCI_PROTECTED_DEST}" "${SCI_PULL_LOG:?set SCI_PULL_LOG}"

check_dest() { # refuse when the destination's volume is not mounted
  local parent; parent="$(dirname "$1")"
  case "$1" in
    /Volumes/*)
      local vol; vol="/Volumes/$(echo "$1" | cut -d/ -f3)"
      local mp; mp="$(df -P "$parent" 2>/dev/null | awk 'NR==2 {print $6}')"
      if [ "$mp" != "$vol" ]; then echo "refusing: volume $vol is not mounted" >&2; return 1; fi ;;
    *)
      if [ ! -d "$parent" ]; then echo "refusing: $parent does not exist (volume not mounted?)" >&2; return 1; fi ;;
  esac
  mkdir -p "$1"
}

pull_one() { # pull_one LABEL REMOTE_DIR DEST
  local label="$1" src="$2" dest="$3" out rc files bytes status
  check_dest "$dest" || { printf '%s\t%s\t0\t0\tnot-mounted\n' "$(date -u +%FT%TZ)" "$label" >> "$SCI_PULL_LOG"; return 1; }
  out="$(rsync -rlt --partial --stats "$HOST:$src" "$dest/" 2>/dev/null)"; rc=$?
  files="$(echo "$out" | awk -F': ' '/Number of (regular )?files transferred/ {gsub(/,/, "", $2); print $2; exit}')"
  bytes="$(echo "$out" | awk -F': ' '/Total transferred file size/ {gsub(/[^0-9]/, "", $2); print $2; exit}')"
  if [ "$rc" = 0 ]; then status=ok; else status="rsync-$rc"; fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$label" "${files:-0}" "${bytes:-0}" "$status" >> "$SCI_PULL_LOG"
  echo "pull $label files=${files:-0} bytes=${bytes:-0} status=$status"
}

while true; do
  pull_one public /srv/sci/public/ "$SCI_PUBLIC_DEST"
  pull_one protected /srv/sci/protected/ "$SCI_PROTECTED_DEST"
  sleep "$INTERVAL"
done

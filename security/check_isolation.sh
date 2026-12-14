#!/usr/bin/env bash
# Check phase isolation on the VM. Run as the engineer (needs password-less sudo).
# Prints PASS/FAIL/SKIP per line; exits 1 on any FAIL.
set -uo pipefail

CODE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${SCI_PYTHON:-python3}"
FAILS=0

as() { local u="$1"; shift; sudo -n -u "$u" -H "$@" >/dev/null 2>&1; }
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; FAILS=$((FAILS + 1)); }
expect_ok()   { local what="$1"; shift; if "$@"; then pass "$what"; else fail "$what"; fi; }
expect_fail() { local what="$1"; shift; if "$@"; then fail "$what"; else pass "$what"; fi; }

for u in sci_protected srv_protected srv_online; do
  expect_fail "$u cannot reach https://example.org" as "$u" curl -sS -m 5 -o /dev/null https://example.org
done
expect_ok "sci_online can reach https://example.org" as sci_online curl -sS -m 5 -o /dev/null https://example.org

for d in /srv/sci/protected /srv/data; do
  for u in sci_online srv_online srv_protected; do
    expect_fail "$u cannot list $d" as "$u" ls "$d"
  done
done
expect_ok "sci_protected can read /srv/sci/public" as sci_protected ls /srv/sci/public
PROBE="/srv/sci/public/.isolation_probe_$$"
if as sci_protected touch "$PROBE"; then
  fail "sci_protected cannot create files in /srv/sci/public"
  sudo -n rm -f "$PROBE"
else
  pass "sci_protected cannot create files in /srv/sci/public"
fi
expect_fail "sci_online cannot read sci_protected's home" as sci_online ls /srv/sci/home/sci_protected

if curl -s -m 5 -o /dev/null http://127.0.0.1:8100/v1/models; then
  for u in sci_online sci_protected; do
    expect_ok "$u reaches the server on loopback port 8100" as "$u" curl -s -m 5 -o /dev/null http://127.0.0.1:8100/v1/models
  done
else
  echo "SKIP  loopback port 8100 (no server running; run again with the server up)"
fi

DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
MIN="$(cd "$CODE" && "$PY" -c 'from gpu.common import load_config; print(load_config()["min_driver"])')"
if [ -n "$DRV" ] && (cd "$CODE" && "$PY" -c "import sys; from gpu.nvsmi import driver_ok; sys.exit(0 if driver_ok('$DRV', '$MIN') else 1)"); then
  pass "driver $DRV >= $MIN"
else
  fail "driver ${DRV:-unknown} >= $MIN (the fix for cross-process memory disclosure is in $MIN)"
fi

echo "failures: $FAILS"
[ "$FAILS" = 0 ]

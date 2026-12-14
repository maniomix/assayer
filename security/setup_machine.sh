#!/usr/bin/env bash
# One-time machine setup (run as root on the VM): users, groups, folders, per-user network rules.
# Usage: sudo bash security/setup_machine.sh --engineer USER [--dry-run]
# Idempotent: safe to run again; the firewall chain SCI_OUT is rebuilt from scratch each time.
set -euo pipefail

ENGINEER="" DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --engineer) ENGINEER="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$ENGINEER" ] || { echo "usage: $0 --engineer USER [--dry-run]" >&2; exit 2; }
if [ "$DRY" = 0 ] && [ "$(id -u)" != 0 ]; then echo "run as root (or use --dry-run)" >&2; exit 2; fi
if [ "$DRY" = 0 ]; then id -u "$ENGINEER" >/dev/null || { echo "no such user: $ENGINEER" >&2; exit 2; }; fi

run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }

USERS="sci_online sci_protected srv_online srv_protected"
NOLOGIN=/usr/sbin/nologin

# --- groups and users -------------------------------------------------------------------------
for g in scipub protdata srvmodels; do
  getent group "$g" >/dev/null 2>&1 || run groupadd --system "$g"
done
for u in $USERS; do
  id -u "$u" >/dev/null 2>&1 || run useradd --system --shell "$NOLOGIN" --home-dir "/srv/sci/home/$u" --no-create-home "$u"
done
run usermod -aG scipub sci_online
run usermod -aG scipub,protdata sci_protected
run usermod -aG scipub,protdata "$ENGINEER"
run usermod -aG srvmodels srv_online
run usermod -aG srvmodels srv_protected

# --- folders ----------------------------------------------------------------------------------
mkd() { # mkd PATH OWNER GROUP MODE
  run mkdir -p "$1"; run chown "$2:$3" "$1"; run chmod "$4" "$1"
}
mkd /srv/sci            root          root        0755
mkd /srv/sci/code       root          root        0755
mkd /srv/sci/models     root          srvmodels   0750
mkd /srv/sci/state      "$ENGINEER"   "$ENGINEER" 0755
mkd /srv/sci/state/loop_online    sci_online    sci_online    0755   # pid file of the online loop
mkd /srv/sci/state/loop_protected sci_protected sci_protected 0755   # pid file of the protected loop
mkd /srv/sci/public     sci_online    scipub      2750
mkd /srv/sci/protected  sci_protected protdata    2770
mkd /srv/data           "$ENGINEER"   protdata    2750
mkd /srv/sci/home       root          root        0755
for u in $USERS; do
  mkd "/srv/sci/home/$u" "$u" "$u" 0700
  mkd "/srv/sci/home/$u/.cache" "$u" "$u" 0700
done

# --- network: per-user OUTPUT rules (IPv4 and IPv6) --------------------------------------------
for ipt in iptables ip6tables; do
  if [ "$DRY" = 1 ]; then
    echo "+ $ipt -N SCI_OUT (if missing); $ipt -F SCI_OUT; $ipt -I OUTPUT 1 -j SCI_OUT (if missing)"
  else
    $ipt -N SCI_OUT 2>/dev/null || true
    $ipt -F SCI_OUT
    $ipt -C OUTPUT -j SCI_OUT 2>/dev/null || $ipt -I OUTPUT 1 -j SCI_OUT
  fi
  for u in sci_protected srv_protected srv_online; do
    run $ipt -A SCI_OUT -m owner --uid-owner "$u" -o lo -j ACCEPT
    run $ipt -A SCI_OUT -m owner --uid-owner "$u" -j REJECT
  done
  run $ipt -A SCI_OUT -m owner --uid-owner sci_online -o lo -j ACCEPT
  run $ipt -A SCI_OUT -m owner --uid-owner sci_online -p udp --dport 53 -j ACCEPT
  run $ipt -A SCI_OUT -m owner --uid-owner sci_online -p tcp --dport 53 -j ACCEPT
  run $ipt -A SCI_OUT -m owner --uid-owner sci_online -p tcp --dport 443 -j ACCEPT
  run $ipt -A SCI_OUT -m owner --uid-owner sci_online -j REJECT
done
if command -v netfilter-persistent >/dev/null 2>&1; then
  run netfilter-persistent save
else
  echo "note: netfilter-persistent not installed; rules last until reboot (run this script again after a reboot)"
fi

# --- summary ----------------------------------------------------------------------------------
printf '\n%-16s %-26s %s\n' "user" "network" "groups"
for u in $USERS "$ENGINEER"; do
  case "$u" in
    sci_online) net="loopback, DNS, tcp 443" ;;
    sci_protected|srv_online|srv_protected) net="loopback only" ;;
    *) net="unrestricted (engineer)" ;;
  esac
  grp=$( { id -nG "$u" 2>/dev/null || echo "(created on real run)"; } | tr ' ' ',')
  printf '%-16s %-26s %s\n' "$u" "$net" "$grp"
done
printf '\n%-22s %-15s %-12s %s\n' "folder" "owner" "group" "mode"
for d in /srv/sci/code /srv/sci/models /srv/sci/state /srv/sci/state/loop_online /srv/sci/state/loop_protected /srv/sci/public /srv/sci/protected /srv/data; do
  if [ "$DRY" = 0 ]; then
    printf '%-22s %-15s %-12s %s\n' "$d" "$(stat -c %U "$d")" "$(stat -c %G "$d")" "$(stat -c %a "$d")"
  else
    printf '%-22s %s\n' "$d" "(created on real run)"
  fi
done

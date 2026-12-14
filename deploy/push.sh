#!/usr/bin/env bash
# Copy the code to the VM: deploy/push.sh HOST   (HOST is an ssh alias)
set -euo pipefail
HOST="${1:?usage: deploy/push.sh HOST}"
cd "$(dirname "$0")/.."
rsync -rltp --rsync-path="sudo rsync" --chmod=go-w,Dgo+rx,Fgo+r \
  --exclude notes --exclude __pycache__ --exclude runs \
  scientist gpu security evalkit config deploy "$HOST:/srv/sci/code/"
echo "pushed: scientist gpu security evalkit config deploy"

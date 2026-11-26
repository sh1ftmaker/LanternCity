#!/usr/bin/env bash
# The render queue daemon in the foreground (for a process supervisor: `sbg start renderd -- tools/renderd_fg.sh`).
# Same loop as tools/renderd.sh start, without detaching.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"; mkdir -p out/queue logs; rm -f out/queue/renderd.lock
export TSQ_ROOT="$ROOT" BU_NAME=tsq BU_CDP_URL=http://localhost:9223 PATH="$ROOT/tools:$PATH"
tools/gpu_chrome.sh || exit 1
while true; do
  browser-use < tools/renderd.py; rc=$?
  [ $rc -eq 0 ] && break
  echo "$(date +%T) renderd exited rc=$rc, restarting"
  [ $rc -eq 3 ] && { tools/gpu_chrome.sh stop; sleep 2; }
  tools/gpu_chrome.sh; sleep 2
done

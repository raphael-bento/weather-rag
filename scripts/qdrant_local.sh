#!/usr/bin/env bash
# Qdrant server without Docker (official release binary), same version as docker-compose.yml.
#   QDRANT_BIN=~/qdrant scripts/qdrant_local.sh start|stop|status
# Binary: https://github.com/qdrant/qdrant/releases (qdrant-<arch>-<os>.tar.gz). Data in data/qdrant_server.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QDRANT_BIN="${QDRANT_BIN:-$HOME/.local/opt/qdrant/qdrant}"
DATA="$ROOT/data/qdrant_server"
pid() { pgrep -f "^$QDRANT_BIN" || true; }
case "${1:-}" in
  start)
    [ -n "$(pid)" ] && { echo "already running (pid $(pid))"; exit 0; }
    mkdir -p "$DATA"
    (cd "$DATA" && QDRANT__STORAGE__STORAGE_PATH="$DATA/storage" QDRANT__STORAGE__SNAPSHOTS_PATH="$DATA/snapshots" \
      QDRANT__TELEMETRY_DISABLED=true nohup "$QDRANT_BIN" >"$DATA/server.log" 2>&1 &)
    for _ in $(seq 1 30); do curl -fs localhost:6333/readyz >/dev/null 2>&1 && { echo "qdrant up on localhost:6333 (pid $(pid))"; exit 0; }; sleep 1; done
    echo "qdrant did not start, see $DATA/server.log"; exit 1 ;;
  stop)   p=$(pid); [ -n "$p" ] && kill "$p" && echo "stopping $p" || echo "not running" ;;
  status) p=$(pid); [ -n "$p" ] && echo "running (pid $p)" || { echo "not running"; exit 1; } ;;
  *) echo "usage: $0 start|stop|status"; exit 2 ;;
esac

#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-7860}"
WORKERS="${WORKERS:-1}"

exec uvicorn defense_env.server:app \
    --host "$HOST" \
    --port "$PORT" \
    --workers "$WORKERS"

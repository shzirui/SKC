#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
exec python -u -m src.run "$@"

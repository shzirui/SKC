#!/usr/bin/env bash
# Compatibility entry point; prefer train.sh for new runs.
set -euo pipefail
if [[ $# -gt 0 && "$1" != *=* ]]; then
    export ENGINE="$1"
    shift
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train.sh" "$@"

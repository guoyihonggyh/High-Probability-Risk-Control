#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "$repo_dir/bandits/run.py" breast --method rcl-hp --seed 0 --output outputs/breast "$@"

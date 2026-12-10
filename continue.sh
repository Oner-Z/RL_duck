#!/usr/bin/env bash
set -euo pipefail
duck_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$duck_repo_dir/run.sh" python "$duck_repo_dir/code/continue_training.py" "$@"

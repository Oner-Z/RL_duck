#!/usr/bin/env bash
set -euo pipefail
duck_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$duck_repo_dir/run.sh" python "$duck_repo_dir/code/record_policy.py" "$@"

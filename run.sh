#!/usr/bin/env bash
set -euo pipefail

# ./run.sh train 保存目录；其余命令保持 ./run.sh python ... 的形式。
if [[ $# -eq 0 || ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'USAGE'
用法：
  ./run.sh train 保存目录
  ./run.sh train 保存目录 --resume 已有的model_2000.pt
  ./run.sh python code/train_v3_ppo.py --save-dir 保存目录
  ./run.sh 其他命令 [参数...]
训练轮数和并行数：RL_DUCK_MAX_ITERATIONS=600 RL_DUCK_NUM_ENVS=512 ./run.sh train 保存目录
续训时 RL_DUCK_MAX_ITERATIONS 表示目标总迭代数，设为 6000、从 2000 续训会再跑 4000 次。
USAGE
    exit 0
fi

duck_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 本机 shell 里 source 了 ROS 2 Humble，PYTHONPATH 指向 python3.10，与本 venv 的 3.12 冲突
unset PYTHONPATH
export PATH="$duck_repo_dir/.venv/bin:$PATH"
# 数据与 checkpoint 根目录；外部已设置则优先采用
export DATASETS_ROOT="${DATASETS_ROOT:-$duck_repo_dir/dataset}"

if [[ $1 == train ]]; then
    if [[ $# -lt 2 || -z ${2:-} ]]; then
        echo '用法：./run.sh train 保存目录' >&2
        exit 2
    fi
    if [[ $2 == --help || $2 == -h ]]; then
        exec python "$duck_repo_dir/code/train_v3_ppo.py" --help
    fi
    duck_save_dir=$2
    shift 2
    exec python "$duck_repo_dir/code/train_v3_ppo.py" --save-dir "$duck_save_dir" "$@"
fi

exec "$@"

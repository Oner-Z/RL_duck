#!/usr/bin/env bash
# Official mjlab / RSL-RL trainer, using the version pinned by this project.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ ${CUDA_VISIBLE_DEVICES-0} == "" || ${CUDA_VISIBLE_DEVICES-0} == GPU-* ]]; then
    echo "mjlab 1.3 入口需要数字显卡编号，例如 CUDA_VISIBLE_DEVICES=7" >&2
    exit 2
fi
exec "$root/run.sh" python -m mjlab.scripts.train Mjlab-SitStand-Flat-MicroDuck \
    --env.scene.num-envs "${RL_DUCK_NUM_ENVS:-4096}" \
    --agent.max-iterations "${RL_DUCK_MAX_ITERATIONS:-15000}" \
    --agent.save-interval "${RL_DUCK_SAVE_INTERVAL:-250}" \
    --agent.logger tensorboard "$@"

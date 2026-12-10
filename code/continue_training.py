"""按额外迭代数续训 PPO，权重和日志保存回输入 checkpoint 所在目录。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


def main() -> None:
    """读取 checkpoint 的迭代数和任务，再启动 PPO 续训。"""
    parser = argparse.ArgumentParser(
        prog="continue.sh",
        description="从已有 PPO 权重继续训练指定轮次，保存到原文件夹",
        epilog="示例：./continue.sh ./dataset/models/trained/test2/model_2000.pt 4000",
    )
    parser.add_argument("checkpoint", type=Path, help="已有的 PPO 权重文件")
    parser.add_argument("iterations", type=int, help="在此权重基础上额外训练的轮次（正整数）")
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("额外训练轮次必须是正整数。")

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"权重文件不存在：{checkpoint}")
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    iteration = data.get("iteration")
    if not isinstance(iteration, int) or iteration <= 0:
        parser.error("权重文件中缺少有效的 iteration，无法确定续训起点。")
    settings = data.get("training_settings", {})
    if "num_learning_epochs" not in settings or "num_mini_batches" not in settings:
        parser.error("仅支持本仓 train_v3_ppo.py 生成的 PPO 权重。")

    target_iterations = iteration + args.iterations
    training_env = os.environ.copy()
    # 这两个位置参数决定续训预算；当前 env.py 的任务默认值不影响已保存的任务。
    training_env["RL_DUCK_MAX_ITERATIONS"] = str(target_iterations)
    if settings.get("task"):
        training_env["RL_DUCK_TASK"] = settings["task"]
    # 默认沿用原训练配置，显式环境变量仍可调整并行数、种子和存盘间隔。
    for key, variable in (
        ("num_envs", "RL_DUCK_NUM_ENVS"),
        ("seed", "RL_DUCK_SEED"),
        ("save_interval", "RL_DUCK_SAVE_INTERVAL"),
    ):
        if key in settings:
            training_env.setdefault(variable, str(settings[key]))

    print(f"从第 {iteration} 次继续，再训练 {args.iterations} 次，目标为第 {target_iterations} 次。", flush=True)
    print(f"权重与日志继续保存到：{checkpoint.parent}", flush=True)
    trainer = Path(__file__).resolve().with_name("train_v3_ppo.py")
    os.execve(
        sys.executable,
        [sys.executable, str(trainer), "--resume", str(checkpoint), "--save-dir", str(checkpoint.parent)],
        training_env,
    )


if __name__ == "__main__":
    main()

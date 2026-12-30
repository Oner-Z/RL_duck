"""依次训练三种行走策略，核对实际采样和更新次数后在同一条直线上评测。"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import fmean

import torch
from env import task_slug
from evaluate_motion import evaluate
from walking import TASK

TRAINERS = {
    "reinforce": "train_v1_reinforce.py",
    "a2c": "train_v2_a2c.py",
    "ppo": "train_v3_ppo.py",
}
COMMON = ("task", "seed", "num_envs", "num_steps_per_env", "env_steps", "obs_dim",
          "critic_obs_dim", "action_dim", "gamma", "learning_rate", "entropy_coef")


def run_dir(root, algo):
    return root / f"{task_slug(TASK)}-{algo}"


def train(root, iterations, num_envs, seed):
    """各子进程重新初始化 mjlab，避免沿用上一组的随机数、课程进度或演示指令。"""
    env = dict(os.environ, RL_DUCK_TASK=TASK, RL_DUCK_SEED=str(seed),
               RL_DUCK_NUM_ENVS=str(num_envs), RL_DUCK_MAX_ITERATIONS=str(iterations))
    env.pop("RL_DUCK_FORCE_CMD", None)
    for algo in TRAINERS:
        directory = run_dir(root, algo)
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"{directory} 非空，请用新目录，已有实验可用 --eval-only")
    for algo, script in TRAINERS.items():
        directory = run_dir(root, algo)
        print(f"训练 {algo}，输出至 {directory}", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name(script)),
                        "--save-dir", str(directory)], env=env, check=True)


def check_budget(data, algo, iterations):
    """拒绝只看文件名相同、实际课程进度或优化轮数却不同的权重。"""
    cfg = data["training_settings"]
    if cfg.get("algo") != algo or cfg["task"] != TASK or cfg.get("resume_from"):
        raise ValueError(f"{algo} 需要本次从头训练的平地行走权重")
    if data["iteration"] != iterations or cfg.get("env_steps") != iterations * cfg["num_steps_per_env"]:
        raise ValueError(f"{algo} 采样步数与预算不符")
    updates = iterations
    if algo == "ppo":
        updates *= cfg["num_learning_epochs"] * cfg["num_mini_batches"]
    if {int(state["step"]) for state in data["optimizer"]["state"].values()} != {updates}:
        raise ValueError(f"{algo} 权重中的 Adam 更新次数与预算不符")
    shared = {name: cfg[name] for name in COMMON}
    shared["walking"] = cfg.get("walking")
    return shared, updates


def compare(root, iterations, eval_envs, eval_seed):
    """先核对三份权重和训练日志，缺档或设置有差异时不生成对照表。"""
    common = None
    critic_settings = None
    rows = {}
    for algo in TRAINERS:
        folder = run_dir(root, algo)
        checkpoint = folder / f"model_{iterations}.pt"
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        settings, updates = check_budget(data, algo, iterations)
        if common is not None and settings != common:
            mismatched = [key for key in settings if settings[key] != common[key]]
            raise ValueError(f"{algo} 与前一组设置不同，检查 {mismatched}")
        common = settings
        cfg = data["training_settings"]
        if algo in ("a2c", "ppo"):
            critic = (cfg["lam"], cfg["value_loss_coef"])
            if critic_settings is not None and critic_settings != critic:
                raise ValueError("A2C 与 PPO 的 GAE 或价值损失系数不一致")
            critic_settings = critic
        with (folder / "metrics.jsonl").open(encoding="utf-8") as fh:
            metrics = [json.loads(line) for line in fh]
        if [row["iteration"] for row in metrics] != list(range(1, iterations + 1)):
            raise ValueError(f"{folder} 的日志混入其他实验或缺少迭代")
        rewards = [row["reward"] for row in metrics]
        if not all(map(math.isfinite, rewards)):
            raise ValueError(f"{algo} 有无效奖励")
        rows[algo] = {"checkpoint": str(checkpoint.relative_to(root)), "updates": updates,
                      "train_reward_last_20": fmean(rewards[-20:])}

    if common["walking"] is None:
        print("这些权重未保存训练奖励快照，需依据原训练命令核对奖励与指令。")
    eval_weights = None
    for row in rows.values():
        row["evaluation"] = evaluate(root / row["checkpoint"], num_envs=eval_envs, seed=eval_seed)
        weights = row["evaluation"]["reward_weights"]
        if eval_weights is not None and weights != eval_weights:
            raise ValueError("三组评测的实际奖励权重不一致")
        eval_weights = weights
    summary = {"training": common, "iterations": iterations,
               "samples_per_algorithm": common["env_steps"] * common["num_envs"], "results": rows}
    path = root / "comparison.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")
    print(f"\n每组 {summary['samples_per_algorithm']:,} 个环境步，结果已写入 {path}")
    print("算法\t训练末段奖励\t评测奖励\t完成数\t终止次数\t前进(m)\t横偏(m)")
    for algo, row in rows.items():
        ev = row["evaluation"]
        print(f"{algo.upper()}\t{row['train_reward_last_20']:.4f}\t{ev['mean_reward']:.4f}\t"
              f"{ev['completed']}/{eval_envs}\t{ev['terminated_count']}\t"
              f"{ev['forward_m']:.3f}\t{ev['abs_lateral_m']:.3f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="实验根目录，三组各用一个子目录")
    parser.add_argument("--iterations", type=int, default=200, help="三组统一训练或评测的迭代数")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-envs", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true", help="只评测已有的三组权重")
    args = parser.parse_args()
    if min(args.iterations, args.num_envs, args.eval_envs) <= 0:
        parser.error("迭代和环境数必须为正")
    root = args.root.expanduser().resolve()
    if not args.eval_only:
        train(root, args.iterations, args.num_envs, args.seed)
    compare(root, args.iterations, args.eval_envs, args.eval_seed)


if __name__ == "__main__":
    main()

"""从各实验的 metrics.jsonl 生成奖励曲线，按 checkpoint 中的并行数和采样步数换算横轴。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import NUM_ENVS, result_base, task_slug

ALGOS = (
    ("reinforce", "v1 REINFORCE", "#9e9e9e"),
    ("a2c", "v2 A2C", "#1f77b4"),
    ("ppo", "v3 PPO", "#d62728"),
)
NUM_STEPS_PER_ENV = 24  # 与三份 train 脚本的 main() 一致；读不到 run 自己的设置时的回落值


def read_metrics(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """从 run 目录的 `metrics.jsonl` 里读出「迭代 → 平均奖励」序列。

    **只保留最后一次运行那一段。** 这个文件是追加写的，同一个 run 名重跑或续训时
    新的迭代号会从小数字重新开始，于是文件里躺着多段。若把整份按迭代号排序，
    两段会交错混在一起 —— 画出来是一条上下横跳的锯齿，看着像"训练不稳定"，
    其实是两次运行被叠在了一起。实测 velocity-flat-reinforce 那份就是
    3153 行旧段 + 新段，共 5164 行。判据：迭代号不再递增的地方就是重启点。

    Args:
        run_dir: 形如 `<ckpt_root>/<run_name>/` 的目录。

    Returns:
        (迭代序号数组, 平均奖励数组)，按迭代升序；文件不存在或没有 reward 时返回空数组。
    """
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return np.asarray([]), np.asarray([])
    steps, rewards = [], []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "reward" not in row or "iteration" not in row:
                continue
            steps.append(int(row["iteration"]))
            rewards.append(float(row["reward"]))
    start = 0
    for i in range(1, len(steps)):
        if steps[i] <= steps[i - 1]:
            start = i
    return np.asarray(steps[start:]), np.asarray(rewards[start:])


def read_run_settings(run_dir: Path) -> dict:
    """从该 run 自己的 checkpoint 里取出这次训练的设置。

    `save_checkpoint` 把整份 `training_settings` 存进了每个 `model_*.pt`，
    所以 run 目录是自描述的，不必再存一份侧写文件、也不必信当前进程的环境变量。
    `weights_only=False` 是必需的：这个字典里除了数字还有 symmetry 配置对象。

    Args:
        run_dir: 形如 `<ckpt_root>/<run_name>/` 的目录。

    Returns:
        `training_settings` 字典；没有 checkpoint 或里面没存设置时返回空字典。
    """
    ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        return {}
    blob = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
    return blob.get("training_settings") or {}


def smooth(values: np.ndarray, window: int = 21) -> np.ndarray:
    """滑动平均，把单点噪声压下去，趋势才看得出来。

    Args:
        values: 原始序列。
        window: 窗口长度，会被压到不超过序列长度的奇数。

    Returns:
        与输入等长的平滑序列。
    """
    if values.size < 3:
        return values
    window = min(window, values.size if values.size % 2 else values.size - 1)
    if window < 3:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: values.size]


def main():
    """生成各算法的独立曲线和对照图。"""
    slug = task_slug()
    ckpt_root = Path(
        os.environ.get("RL_DUCK_CKPT_ROOT")
        or Path(os.environ["DATASETS_ROOT"]) / "models" / "trained" / "rl_duck"
    )
    out_dir = result_base() / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    series = {}
    for algo, label, color in ALGOS:
        run_name = f"{slug}-{algo}"
        run_dir = ckpt_root / run_name
        if not run_dir.is_dir():
            print(f"跳过 {run_name}：{run_dir} 不存在（还没训 / 目录不对）")
            continue
        iters, rewards = read_metrics(run_dir)
        if iters.size == 0:
            print(f"跳过 {run_name}：{run_dir / 'metrics.jsonl'} 里没有可用记录")
            continue
        settings = read_run_settings(run_dir)
        # 两个因子**分别**判来源。先前只看 num_envs 就打印 "checkpoint"，
        # 于是步数因子悄悄回落时诊断行仍然说"来自 checkpoint" —— 诊断行本身在说谎。
        n_envs = settings.get("num_envs") or NUM_ENVS
        n_steps = settings.get("num_steps_per_env") or NUM_STEPS_PER_ENV
        src_envs = "ckpt" if settings.get("num_envs") else f"回落{NUM_ENVS}"
        src_steps = "ckpt" if settings.get("num_steps_per_env") else f"回落{NUM_STEPS_PER_ENV}"
        if "回落" in src_envs or "回落" in src_steps:
            # 盘上真有 8192 与 4096 两种 run，横轴因子差两倍。回落只能是"没别的办法"，
            # 不能是默认路径 —— 所以它必须显眼。
            print(f"⚠ {run_name}: 换算因子有一项取不到该 run 自己的设置，"
                  f"横轴可能整倍数偏差（envs={src_envs}, steps={src_steps}）")
        series[algo] = (iters * n_envs * n_steps, rewards, label, color)
        print(
            f"{run_name}: 迭代 {iters[0]}–{iters[-1]}（{iters.size} 点），"
            f"每迭代 {n_envs}({src_envs})×{n_steps}({src_steps}) 环境步，"
            f"末段 reward = {rewards[-1]:.4f}"
        )

    if not series:
        raise SystemExit(f"三档一条曲线都没读到，检查 {ckpt_root} 下有没有 {slug}-* 的 run 目录")

    factors = {int(s[0][1] - s[0][0]) if s[0].size > 1 else 0 for s in series.values()}
    if len(factors) > 1:
        print(f"各组每轮环境步数不同，比较时请以横轴为准。各组步数为 {sorted(factors)}")

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    for algo, _label, _color in ALGOS:
        if algo not in series:
            continue
        env_steps, rewards, label, color = series[algo]
        ax.plot(env_steps, rewards, color=color, alpha=0.22, linewidth=0.8)
        ax.plot(env_steps, smooth(rewards), color=color, linewidth=1.8, label=label)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Mean reward per step")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    combined = out_dir / "ladder-reward.png"
    fig.savefig(combined)
    plt.close(fig)
    print(f"写出 {combined}")

    for algo, (env_steps, rewards, _label, color) in series.items():
        fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=200)
        ax.plot(env_steps, rewards, color=color, alpha=0.22, linewidth=0.8)
        ax.plot(env_steps, smooth(rewards), color=color, linewidth=1.8)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Mean reward per step")
        ax.grid(alpha=0.25, linewidth=0.5)
        fig.tight_layout()
        single = out_dir / f"reward-{algo}.png"
        fig.savefig(single)
        plt.close(fig)
        print(f"写出 {single}")


if __name__ == "__main__":
    main()

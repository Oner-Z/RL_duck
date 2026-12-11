"""按统一口径评测三个版本训练出的策略，并录成对照视频。

讲义里 5.6、6.5、7.7 节的每一个"评测平均奖励"和"摔倒率"都由本文件产出：同一个
环境、同样 16 个并行环境跑 400 步、一律取确定性动作。口径统一，版本之间的数字
才可比。摘要写成 `result/<task-slug>/<run>.json`，视频写成同名 `.mp4`。

**"摔倒率"这个词只对得上 `terminated_fraction`，不对 `done_fraction`。** 环境把
"摔倒终止"和"超时截断"合并成一个 `done` 返回（对回报截断的作用相同），而这里评测
要区分它们：走路是长回合、400 步内几乎不超时，把 `done` 当摔倒读恰好没错；但起身、
坐站、前滚翻的回合只有 250–300 步，400 步里必然超时重置，那时 `done` 里绝大部分是
"时间到了"。把它当摔倒率写进讲义，就是把一个纯由回合长度决定的数字当成策略质量。

讲义对应：1.5 节（评测口径）、5.5 节（关联代码）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mediapy as media
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import MAX_ITERATIONS, TASK, DuckEnv, result_base, task_slug
from model import ActorCritic


def result_root() -> Path:
    """给出本模块结果目录的路径。

    结果按任务分目录，目录名从 env.py 的 `TASK` 算出来——换任务不会覆盖上一个任务的结果。

    Returns:
        `result/<task-slug>/` 的绝对路径。
    """
    return result_base() / task_slug()


def load_policy(checkpoint, device):
    """从 checkpoint 里恢复一个可推理的策略。

    网络的三个维度不写死在这里，而是从 checkpoint 存的 `training_settings` 里读——
    环境一改维度就跟着变，硬编码迟早对不上。

    Args:
        checkpoint: checkpoint 文件路径。
        device: 模型放到哪个设备上。

    Returns:
        (模型, 该 checkpoint 对应的训练迭代数, 那次训练的全部设置)。设置一并回传是因为
        评测还要用它把环境的课程表对齐到同一档（见 `align_curriculum`）。
    """
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    settings = data.get("training_settings", {})
    model = ActorCritic(
        obs_dim=settings["obs_dim"],
        critic_obs_dim=settings["critic_obs_dim"],
        action_dim=settings["action_dim"],
    )
    model.load_state_dict(data["actor_critic"])
    model.eval()
    model.to(device)
    return model, int(data.get("iteration", -1)), settings


def check_task_match(env, settings, checkpoint) -> None:
    """确认这份权重就是当前任务训出来的，不是的话当场停下。

    为什么非查不可：注册表里那 33 个任务**共用同一份观测布局**（61 维观测、14 维动作，用不到的
    指令槽位填零而不是删掉，见讲义 8.9 节）。好处是策略可以随时互换，代价是
    **跨任务评测在形状上完全合法** —— 拿旋转的权重去评起身，模型加载成功、
    环境跑得动、分数算得出来，只是那个分毫无意义，而且它会按 run 名覆盖掉起身的真结果。
    批量出图时一台机器七个进程各带一份 `RL_DUCK_TASK` 与 `RL_DUCK_CHECKPOINT`，
    错配一次就是一份说不清来源的结果。

    老 checkpoint 里没存 `task`（v1/v2 是后来才补的字段），那种情况只警告不拦：
    拦下来会让已经跑完的那些档没法评，而它们本来就是对的。

    Args:
        env: 当前环境。
        settings: checkpoint 里的 `training_settings`。
        checkpoint: 权重路径，报错时指名道姓。

    Raises:
        SystemExit: checkpoint 存了 task 且与当前任务不一致。
    """
    # 旧 checkpoint 的 face_forward 只描述采样指令的翻转；当时观测与奖励同步
    # 翻转，策略学到的仍是机体速度指令。因此这些权重可直接在机体坐标下使用。
    trained_task = settings.get("task")
    if not trained_task:
        print(f"⚠ {Path(checkpoint).name} 里没存 task 字段（早于该字段的老权重）——"
              f" 无法核对它是不是 {env.task} 训的，自己确认")
        return
    if trained_task != env.task:
        raise SystemExit(
            f"任务对不上：{Path(checkpoint).name} 是 {trained_task} 训的，"
            f"当前环境是 {env.task}。两者观测/动作维度相同，所以不会报形状错 —— "
            "但评出来的分没有意义，而且会覆盖当前任务的真结果。"
        )


def align_curriculum(env, iteration, settings) -> int:
    """把环境的课程表对齐到这份权重训练到的那一档，**必须在 reset 之前调**。

    不对齐会让评测系统性地把任务测简单：课程表按环境步分段，新建环境从第 0 步开始，
    于是起身那档评测时"仰躺"这种初始姿态的概率是 0（它要到第 600 迭代才开始出现），
    各惩罚项也停在最轻的一档。数字照样出、图照样渲、脚本照样退 0。

    优先用 PPO 新权重保存的实际环境步数 `env_steps`；旧权重则按迭代数 × 每轮步数
    对齐。旧版 Lightning 曾额外采样，只有迭代号时，这个历史口径可能低估实际进度。

    Args:
        env: 已建好、**还没 reset** 的 `DuckEnv`。
        iteration: checkpoint 的迭代号。
        settings: checkpoint 里的 `training_settings`。

    Returns:
        对齐到的环境步数。

    Raises:
        RuntimeError: checkpoint 里缺迭代号或每轮步数，算不出档位。**不回落到第 0 档** ——
            那正是本函数要修的错，回落等于把已知错误的口径当成默认值继续跑，
            而那一行提示会被几百步的进度刷过去。三份训练脚本写 `training_settings`
            时这两个键必带，所以缺字段只可能是 checkpoint 不是本仓产的。
    """
    steps_per_iter = int(settings.get("num_steps_per_env", 0))
    if iteration <= 0 or steps_per_iter <= 0:
        raise RuntimeError(
            "课程表对不齐：checkpoint 里 "
            f"iteration={iteration!r}、training_settings['num_steps_per_env']={steps_per_iter!r}，"
            "至少有一个缺失或非正。评测必须知道这份权重训到了课程表的哪一档 —— "
            "按第 0 档跑会系统性地把任务测简单，而且不报错。"
        )
    step = int(settings.get("env_steps", iteration * steps_per_iter))
    if step <= 0:
        raise RuntimeError(f"课程表对不齐：checkpoint 的 env_steps={step} 必须为正。")
    env.set_curriculum_step(step)
    print(f"课程表对齐到第 {step} 环境步（checkpoint 迭代 {iteration}）。")
    return step


def _recorded_frame(frame) -> np.ndarray:
    frame = frame[0] if isinstance(frame, np.ndarray) and frame.ndim == 4 else frame
    frame = np.asarray(frame)
    if frame.dtype != np.uint8:
        frame = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
    return frame


def run_rollout(checkpoint, run_name, num_envs=16, num_steps=400, device="cuda:0", seed=1,
                *, output_path=None, demo_forward=False):
    """跑一段确定性 rollout，落盘评测摘要与视频。

    动作取 `act_inference`（分布均值）而不是采样，评测成绩才不掺探索噪声。

    Args:
        checkpoint: 要评测的权重文件。
        run_name: 结果文件名前缀，同时写进摘要里便于溯源。
        num_envs: 并行环境数，三个版本必须一致。
        num_steps: 每个环境跑多少步。
        device: 仿真与推理所在设备。
        seed: 随机种子，固定它三个版本才面对同一批初始状态。
        output_path: 可选的视频文件路径；摘要写入同名 .json。
        demo_forward: 速度任务默认使用固定前进指令；显式 RL_DUCK_FORCE_CMD 优先。

    Returns:
        评测摘要字典，字段与落盘的 `.json` 一致。
    """
    torch.manual_seed(seed)
    model, iteration, settings = load_policy(checkpoint, device)
    task = settings.get("task") or TASK
    if demo_forward and task.startswith(("Mjlab-Velocity-", "Mjlab-VelStand-")):
        os.environ.setdefault("RL_DUCK_FORCE_CMD", "lin_vel_x=0.3,lin_vel_y=0,ang_vel_z=0")
    video_output = (Path(output_path).expanduser().resolve() if output_path is not None
                    else result_base() / task_slug(task) / f"{run_name}.mp4")
    out_dir = video_output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    json_output = video_output.with_suffix(".json")

    # 分辨率与取景必须显式给。mjlab 的默认是 320×240、相机 5 米外近乎水平 ——
    # 那样录出来的评测视频里鸭子只有几十像素、上面还压着一条黑边，而且它不报错。
    # 这里与关键帧用同一套取景，两者才对得上。
    env = DuckEnv(
        task=task,
        num_envs=num_envs,
        device=device,
        seed=seed,
        render_mode="rgb_array",
        shadows=False,
        render_size=(1280, 960),
        camera_distance=float(os.environ.get("RL_DUCK_VIDEO_DISTANCE") or 0.9),
        camera_elevation=-15.0,
        # 跟拍：策略在按速度指令行走，固定机位下它几秒就出画，长镜头会变成一段空地板。
        # 但跟拍也有代价：镜头锁死在鸭子身上、地板又是无特征的格子，**位移就看不出来了**。
        # 轮滑那档实测 5 秒走 1.553 米，录出来却像原地踏步。
        # 所以留一个固定机位开关：短镜头（4–5 秒）配固定机位，让它横穿画面。
        camera_origin="world" if os.environ.get("RL_DUCK_VIDEO_FIXED") else "asset_root",
        # 关掉速度指令那根调试箭头。它是给开发者看的，交付的视频里不该有 ——
        # 而它默认是开的，于是先前录出来的每一段里都插着一根绿的或紫的箭头。
        debug_vis=False,
    )
    rewards, action_abs_means, frames = [], [], []
    roulade_episodes = 0
    roulade_successes = 0
    roulade_heads = 0
    roulade_angle_sum = 0.0
    # mjlab 把两类完全不同的东西混在同一个 extras["log"] 字典里，**刷新时机不一样**：
    #
    #   · `Episode_Reward/*` 和 `Episode_Metrics/*` 在回合结束、环境被重置时刷新。
    #   · `Metrics/*` 与 `Curriculum/*` 是**逐步**更新的。
    #
    # 先前这里把整个字典按步数求平均，于是走路那档（回合 1000 步、评测只跑 400 步、
    # 一次重置都没有）写出来的 16 个 `Episode_Reward/*` **全都恰好是 0.0** ——
    # 而那时的注释还写着"总奖励会骗人，要看主任务那一项"，把一个恒为零的字段
    # 推荐成核心判据。已交付的两份 json 里就是这样。
    #
    # 现在两类分开数、分母各算各的，并且重置次数为 0 时在摘要里明说
    # `Episode_Reward/*` 这一半没有意义 —— 一个字段是"真的零"还是"没刷新过"，
    # 读的人必须能分得出来。
    #
    # 前滚翻另记站立起点的完整动作成功率；奖励分项仍然只是诊断信号。
    episode_sums: dict[str, float] = {}
    episode_metric_sums: dict[str, float] = {}
    step_sums: dict[str, float] = {}
    episode_refreshes = 0
    term_count = 0
    # 回合是怎么结束的，两种分开数。`terminated & ~time_outs` 才是"摔了/被判失败"；
    # 光看合并后的 done，短回合任务会把每次超时重置都记成一次摔倒。
    terminated_count = 0
    timeout_count = 0
    try:
        # 顺序是硬的：先核对任务、再对齐课程表、最后 reset。
        # 初始姿态的混合是在 reset 那一刻按当前档位抽的，reset 之后再改只影响下一个回合。
        check_task_match(env, settings, checkpoint)
        curriculum_step = align_curriculum(env, iteration, settings)
        if task == "Mjlab-Roulade-Flat-MicroDuck":
            # 评测完整动作不能混入已经翻了半圈的课程出生，否则只会起身也可能过关。
            mix = env.unwrapped.curriculum_manager.get_term_cfg("roulade_spawn_mix")
            mix.params["param_stages"] = [
                {"step": 0, "params": {"standing_prob": 1.0, "midroll_prob": 0.0}},
            ]
        obs, _critic_obs = env.reset()
        for _ in range(num_steps):
            with torch.no_grad():
                actions = model.act_inference(obs)
            obs, _critic_obs, reward, done, info = env.step(actions)
            rewards.append(float(reward.mean().detach().cpu()))
            time_outs = info["time_outs"]
            terminated = info["terminated"]
            # 同一步里两个信号可能同时为真（撞上边界那一步刚好也超时），
            # 那一次回合结束只算一次，归给"终止"这一类。
            terminated_count += int(terminated.detach().sum().cpu())
            timeout_count += int((time_outs & ~terminated).detach().sum().cpu())
            if "roulade" in info:
                outcome = info["roulade"]
                ended = done & outcome["from_standing"]
                roulade_episodes += int(ended.sum().cpu())
                roulade_successes += int((ended & outcome["success"]).sum().cpu())
                roulade_heads += int((ended & outcome["head_contact"]).sum().cpu())
                roulade_angle_sum += float(outcome["max_angle_deg"][ended].sum().cpu())
            log = info.get("mjlab_extras", {}).get("log", {})
            if log:
                term_count += 1
                # 这一步有环境被重置吗？有才说明 Episode_Reward/* 这一半刚刷新过。
                reset_here = bool((terminated | time_outs).any())
                episode_refreshes += int(reset_here)
                for key, value in log.items():
                    scalar = float(value.mean() if hasattr(value, "mean") else value)
                    if key.startswith(("Episode_Reward/", "Episode_Metrics/")):
                        if reset_here:
                            sums = episode_sums if key.startswith("Episode_Reward/") else episode_metric_sums
                            sums[key] = sums.get(key, 0.0) + scalar
                    else:
                        step_sums[key] = step_sums.get(key, 0.0) + scalar
            action_abs_means.append(float(actions.detach().abs().mean().cpu()))
            frame = env.render()
            if frame is not None:
                frames.append(_recorded_frame(frame))
    finally:
        env.close()

    summary = {
        "run_name": run_name,
        "checkpoint": str(Path(checkpoint)),
        "checkpoint_iteration": iteration,
        "task": task,
        "forced_command": os.environ.get("RL_DUCK_FORCE_CMD"),
        "curriculum_step": curriculum_step,
        "video_output": str(video_output),
        "video_frames": len(frames),
        "num_envs": int(num_envs),
        "steps": int(num_steps),
        "mean_reward": float(sum(rewards) / len(rewards)) if rewards else 0.0,
        "action_abs_mean": float(sum(action_abs_means) / len(action_abs_means)) if action_abs_means else 0.0,
        # 分母是**回合数**，不是环境步数：说"率"的时候想的是"多少个回合是摔着结束的"。
        # 一个回合都没结束（走路 400 步不到一个回合长度）时两个率都给 0，
        # 而 episodes = 0 这个字段会把"没有样本"和"零摔倒"区分开。
        "episodes": int(terminated_count + timeout_count),
        "terminated_count": int(terminated_count),
        "timeout_count": int(timeout_count),
        "terminated_fraction": float(terminated_count / (terminated_count + timeout_count))
        if (terminated_count + timeout_count)
        else 0.0,
        "timeout_fraction": float(timeout_count / (terminated_count + timeout_count))
        if (terminated_count + timeout_count)
        else 0.0,
        # 逐步指标：按步数平均，可以直接横向比。
        "step_metrics": {k: v / term_count for k, v in sorted(step_sums.items())} if term_count else {},
        # 回合累计奖励分项：只在有环境被重置的那些步上取到，分母是重置步数。
        # `episode_refreshes == 0` 时这里是空字典，而不是一堆 0.0 ——
        # "没测到"和"测出来是零"必须长得不一样。
        "episode_reward_terms": (
            {k: v / episode_refreshes for k, v in sorted(episode_sums.items())}
            if episode_refreshes
            else {}
        ),
        "episode_metrics": (
            {k: v / episode_refreshes for k, v in sorted(episode_metric_sums.items())}
            if episode_refreshes else {}
        ),
        "episode_refreshes": episode_refreshes,
    }
    if task == "Mjlab-Roulade-Flat-MicroDuck":
        summary["roulade_evaluation"] = {
            "start": "standing",
            "episodes": roulade_episodes,
            "success_count": roulade_successes,
            "success_fraction": roulade_successes / roulade_episodes if roulade_episodes else None,
            "head_contact_fraction": roulade_heads / roulade_episodes if roulade_episodes else None,
            "mean_max_angle_deg": roulade_angle_sum / roulade_episodes if roulade_episodes else None,
            "stable_seconds": 0.3,
        }
    if not frames:
        raise RuntimeError("没有渲染到任何帧，视频未生成")
    fps = float(getattr(env, "metadata", {}).get("render_fps", 50.0))
    media.write_video(str(video_output), frames, fps=fps)
    json_output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main():
    """依次评测三个版本各自最新的 checkpoint。

    三档必须**全部**评到，缺一档就报错退出：这份评测的用途就是三算法同台对照，
    只评到两档的输出看着完整、实际上是一张缺腿的表。

    Raises:
        SystemExit: 三档里有任何一档拿不到 checkpoint。

    先前这里按 `model_{MAX_ITERATIONS}.pt` 拼死路径，找不到就打印一行 skip 然后
    **退 0**。真实后果：REINFORCE 那档当时只到 `model_3000.pt`，于是它从头到尾
    没有被评过一次，`result/` 里一份 reinforce 的 json 都没有，而讲义里 v1 那几格
    的数字无处可来 —— 而脚本每次都"成功"。
    改成取各档实际最新的那个 checkpoint（与 `render_gallery.latest_checkpoint`
    同一种数值排序），并在缺档时退非零。
    """
    root = os.environ.get("RL_DUCK_CKPT_ROOT")
    trained = Path(root) if root else Path(os.environ["DATASETS_ROOT"]) / "models" / "trained" / "rl_duck"

    slug = task_slug()
    missing = []
    for algo in ("reinforce", "a2c", "ppo"):
        run_name = f"{slug}-{algo}"
        found = sorted((trained / run_name).glob("model_*.pt"),
                       key=lambda p: int(p.stem.split("_")[1])) if (trained / run_name).is_dir() else []
        if not found:
            print(f"★ {run_name}: {trained / run_name} 下没有任何 checkpoint")
            missing.append(run_name)
            continue
        checkpoint = found[-1]
        if int(checkpoint.stem.split("_")[1]) < MAX_ITERATIONS:
            print(f"⚠ {run_name}: 最新只到 {checkpoint.name}，"
                  f"不足预定的 {MAX_ITERATIONS} 迭代 —— 三档同台的「同一份预算」这句话对它不成立")
        summary = run_rollout(checkpoint=checkpoint, run_name=run_name, device="cuda:0")
        print(json.dumps(summary, indent=2, sort_keys=True))
    if missing:
        raise SystemExit(f"这几档没评到：{missing} —— 三算法对照缺一档就不成立")


if __name__ == "__main__":
    main()

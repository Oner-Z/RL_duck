"""不渲染的直线实测。行走测 +0.3 m/s 跟踪，轮滑测蹬滑后切换刹车。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from env import DuckEnv
from rollers import TASK as ROLLERS_TASK
from rollers import RollerHeadingAssist
from rollout import align_curriculum, load_policy
from walking import TASK as WALKING_TASK
from walking import wrap

FORWARD = "lin_vel_x=0.3,lin_vel_y=0,ang_vel_z=0"


def summarize_forward(positions, headings, contacts, terminated, timeouts, rewards, dt):
    """世界位置投影到各自的出生坐标。第 0 帧是初始姿态，done 帧已经是新回合。"""
    done = terminated | timeouts
    valid = ~done.cummax(dim=0).values
    last = valid.long().sum(dim=0)
    ids = torch.arange(last.numel(), device=last.device)
    delta = positions[last, ids] - positions[0]
    c, s = headings[0].cos(), headings[0].sin()
    along = c * delta[:, 0] + s * delta[:, 1]
    cross = -s * delta[:, 0] + c * delta[:, 1]
    yaw = wrap(headings[last, ids] - headings[0]).abs().rad2deg()
    return {
        # 奖励和终止计数覆盖整个固定窗口，包含自动重置后的样本。
        "mean_reward": float(rewards.mean()),
        "terminated_count": int(terminated.sum()),
        "timeout_count": int((timeouts & ~terminated).sum()),
        # 路线只取各环境的第一次尝试，失败后不再累加距离。
        "completed": int((~done.any(dim=0)).sum()),
        "first_trial_seconds": float(last.float().mean()) * dt,
        "forward_m": float(along.mean()),
        "abs_lateral_m": float(cross.abs().mean()),
        "abs_yaw_deg": float(yaw.mean()),
        "single_support_fraction": (
            float((contacts[valid] == 1).float().mean()) if valid.any() else None
        ),
    }


def summarize_brake(positions, done, steps, dt):
    """只给真正进入运动状态且未重置的试次计刹停，途中摔倒也计作失败。"""
    window = round(0.5 / dt)
    speed = (positions[steps] - positions[steps - window]).norm(dim=-1) / (dt * window)
    moving = ~done[:steps].any(dim=0) & (speed >= 0.1)
    intact = moving & ~done[steps:].any(dim=0)
    # 末半秒的位置跨度能识别倒滑和侧滑，避免正负速度相抵。
    tail = positions[-window - 1:]
    span = (tail.amax(dim=0) - tail.amin(dim=0)).norm(dim=-1)
    travel = (positions[steps:] - positions[steps]).norm(dim=-1).amax(dim=0)
    stopped = intact & (span <= 0.025)
    return {
        "moving": int(moving.sum()),
        "stopped": int(stopped.sum()),
        "stop_fraction": float(stopped.sum() / moving.sum()) if moving.any() else None,
        "resets": int((moving & ~intact).sum()),
        "mean_excursion_m": float(travel[intact].mean()) if intact.any() else None,
        "mean_final_span_m": float(span[intact].mean()) if intact.any() else None,
    }


@torch.no_grad()
def evaluate(checkpoint, *, num_envs=32, seed=42, device="cuda:0", steps=400, roller_assist=False):
    """固定同一初始分布、指令和课程档位。轮滑在直滑窗口后继续刹车 3 秒。"""
    model, iteration, settings = load_policy(checkpoint, device)
    task = settings["task"]
    if task not in (WALKING_TASK, ROLLERS_TASK):
        raise ValueError(f"仅支持平地行走和轮滑，收到 {task}")
    torch.manual_seed(seed)
    env = DuckEnv(num_envs=num_envs, task=task, device=device, seed=seed,
                  forced_command=FORWARD, debug_vis=False)
    try:
        stage = align_curriculum(env, iteration, settings)
        obs, _ = env.reset()
        assist = RollerHeadingAssist(env) if roller_assist else None
        sim = env.unwrapped
        dt = sim.step_dt
        braking_steps = round(3.0 / dt) if task == ROLLERS_TASK else 0
        if not round(0.5 / dt) <= steps < env.episode_steps - braking_steps:
            raise ValueError("直行至少 0.5 秒，含刹车在内的总时长须短于一个回合")
        robot = sim.scene["robot"].data
        feet = sim.scene["feet_ground_contact"]
        positions = [robot.root_link_pos_w[:, :2].clone()]
        headings = [robot.heading_w.clone()]
        contacts, terminated, timeouts, rewards = [], [], [], []
        for step in range(steps + braking_steps):
            if step == steps:
                command = sim.command_manager.get_term("twist")
                command.cfg.ranges.lin_vel_x = (-0.5, -0.5)
                command.vel_command_b[:, 0] = -0.5
                obs, _ = env.get_observations()
            # 每次 step 内部先 +1 再检查课程，防止某组因重置较多而提前换档。
            env.set_curriculum_step(stage - 1)
            actions = model.act_inference(obs)
            obs, _, reward, _, info = env.step(assist(actions) if assist else actions)
            positions.append(robot.root_link_pos_w[:, :2].clone())
            terminated.append(info["terminated"].clone())
            timeouts.append(info["time_outs"].clone())
            if step < steps:
                headings.append(robot.heading_w.clone())
                contacts.append((feet.data.current_contact_time > 0).sum(-1))
                rewards.append(reward.clone())
        pos, term, timeout = map(torch.stack, (positions, terminated, timeouts))
        summary = {
            "task": task, "iteration": iteration, "curriculum_step": stage,
            "reward_weights": {name: sim.reward_manager.get_term_cfg(name).weight
                               for name in sim.reward_manager.active_terms},
            "num_envs": num_envs, "seed": seed, "steps": steps, "dt": dt, "command": FORWARD,
            **summarize_forward(pos[:steps + 1], torch.stack(headings), torch.stack(contacts),
                                term[:steps], timeout[:steps], torch.stack(rewards), dt),
        }
        if braking_steps:
            summary["roller_assist"] = roller_assist
            summary["brake"] = summarize_brake(pos, term | timeout, steps, dt)
        return summary
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--roller-assist", action="store_true", help="轮滑直行时开启航向辅助")
    args = parser.parse_args()
    report = evaluate(args.checkpoint, num_envs=args.num_envs, seed=args.seed,
                      roller_assist=args.roller_assist)
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    print(data)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

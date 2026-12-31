"""Evaluate one SitStand checkpoint on two consecutive command reversals."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from env import DuckEnv, microduck_mdp
from rollout import _recorded_frame, align_curriculum, load_policy
from sitstand import override_sitstand_command

TASK = "Mjlab-SitStand-Flat-MicroDuck"


def posture_errors(sim, goal, legs):
    robot = sim.scene["robot"]
    data = robot.data
    height = data.root_link_pos_w[:, 2] - sim.scene.terrain.env_origins[:, 2]
    quat = data.root_link_quat_w
    tilt = (1 - 2 * quat[:, 1:3].square().sum(-1)).clamp(-1, 1).acos().rad2deg()
    joints = microduck_mdp._servo_joint_pos(sim, robot)
    error = (joints[:, legs] - goal).square().mean(-1).sqrt()
    return height, tilt, error, joints


def within_target(height, goal_height, tilt, error):
    return ((height - goal_height).abs() <= 0.015) & (tilt <= 20.0) & (error <= 0.35)


def check_standing(env, model, obs, stand, cfg, steps, clear_cycle, writer=None):
    """从刚站起的物理状态继续，不能用重新生成的站姿代替持续平衡。"""
    sim = env.unwrapped
    legs = cfg["joint_indices"]
    target = stand[:, legs]
    start = sim.scene["robot"].data.root_link_pos_w[:, :2].clone()
    held = torch.ones_like(clear_cycle)
    contact = torch.zeros_like(held)
    support = torch.zeros_like(held, dtype=torch.long)
    drift = torch.zeros_like(start[:, 0])
    peak_tilt = torch.zeros_like(drift)
    for _ in range(steps):
        obs, _, _, done, _ = env.step(model.act_inference(obs))
        height, tilt, error, _ = posture_errors(sim, target, legs)
        held &= ~done & within_target(height, cfg["stand_z"], tilt, error)
        contact |= microduck_mdp._sensor_any_contact(sim, "head_floor")
        feet = sim.scene.sensors["feet_ground_contact"].data.found.flatten(1)
        support += (feet > 0).all(1)
        xy = sim.scene["robot"].data.root_link_pos_w[:, :2]
        drift = torch.maximum(drift, (xy - start).norm(dim=1))
        peak_tilt = torch.maximum(peak_tilt, tilt)
        if writer is not None:
            writer.add_image(_recorded_frame(env.render()))
    stable = clear_cycle & held & ~contact
    return {
        "seconds": steps * sim.step_dt,
        "clear_cycles_and_still_standing": int(stable.sum()),
        "clear_cycles_and_standing_with_95pct_double_support": int(
            (stable & (support >= steps * 0.95)).sum()
        ),
        "head_contact_any": int(contact.sum()),
        "stable_median_double_support_fraction": (
            float(support[stable].float().median()) / steps if stable.any() else None
        ),
        "stable_median_peak_xy_drift_m": float(drift[stable].median()) if stable.any() else None,
        "stable_median_peak_tilt_deg": float(peak_tilt[stable].median()) if stable.any() else None,
    }


@torch.no_grad()
def evaluate(args):
    model, iteration, settings = load_policy(args.checkpoint, "cuda:0")
    if settings.get("task") != TASK:
        raise ValueError("需要平地 SitStand 权重")
    n = 1 if args.video else args.num_envs
    stand_seconds = getattr(args, "stand_seconds", 0)
    if stand_seconds < 0:
        raise ValueError("--stand-seconds 不能为负")
    view = (
        {
            "render_mode": "rgb_array",
            "render_size": (1280, 960),
            "shadows": False,
            "camera_origin": "world",
            "camera_distance": 0.48,
            "camera_elevation": -14,
        }
        if args.video
        else {}
    )
    with ExitStack() as stack:
        env = DuckEnv(
            num_envs=n,
            task=TASK,
            device="cuda:0",
            seed=args.seed,
            sitstand_reward_version=settings.get("sitstand_reward_version", 1),
            measure_head=True,
            debug_vis=False,
            forced_command="",
            **view,
        )
        stack.callback(env.close)
        sim = env.unwrapped
        step = align_curriculum(env, iteration, settings)
        if getattr(args, "full_curriculum", False):
            step = max(step, 72000)
            env.set_curriculum_step(step)
        hz = round(1 / sim.step_dt)
        assert hz == 50
        if stand_seconds:
            sim.cfg.episode_length_s = 12.0 + stand_seconds
        assert env.episode_steps > 550
        if not args.perturbed:
            curriculum = sim.curriculum_manager
            curriculum.get_term_cfg("push_magnitude").params["push_stages"] = [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}}
            ]
            curriculum.get_term_cfg("head_pose_range").params["range_stages"] = [
                {"step": 0, "ranges": ((0.0, 0.0),) * 4}
            ]
        if args.video or stand_seconds:
            sim.event_manager.get_term_cfg("set_ground_state").params.update(
                sitting_prob=0.0, standing_prob=1.0
            )
        obs, _ = env.reset()
        robot = sim.scene["robot"]
        data = robot.data
        ground = sim.scene.terrain.env_origins[:, 2]
        cfg = sim.reward_manager.get_term_cfg(
            "command_transition"
            if settings.get("sitstand_reward_version") == 4
            else "posture_composite"
        ).params
        legs = cfg["joint_indices"]
        stand = microduck_mdp._servo_default_joint_pos(sim, robot)
        assert robot.joint_names[microduck_mdp._servo_joint_ids(sim, robot)[5]] == "neck_pitch"
        sit = stand.clone()
        for i, angle in cfg["sit_overrides"].items():
            sit[:, i] = angle
        initial = (data.root_link_pos_w[:, 2] - ground) < 0.09
        if stand_seconds:
            assert not initial.any()
        writer = None
        if args.video:
            import imageio_ffmpeg
            import mediapy as media

            assert not initial.any()
            media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
            writer = stack.enter_context(
                media.VideoWriter(str(args.video), shape=(960, 1280), fps=hz)
            )
            camera = sim._offline_renderer._cam
            x, y, _ = data.root_link_pos_w[0].tolist()
            camera.lookat[:] = [x, y, float(ground[0]) + 0.116]
            camera.azimuth = float(data.heading_w[0].rad2deg()) + 126
        cmd = sim.command_manager.get_term("twist")
        cmd.time_left.fill_(20.0 + stand_seconds)
        done_any = torch.zeros_like(initial)
        held, measures, contacts, necks, requested = [], [], [], [], []
        for flag, duration in ((initial, 100), (~initial, 225), (initial, 225)):
            obs = override_sitstand_command(obs, cmd, flag)
            goal_height = torch.where(flag, cfg["sit_z"], cfg["stand_z"])
            goal = torch.where(flag[:, None], sit, stand)[:, legs]
            window = []
            touches = []
            for t in range(duration):
                action = model.act_inference(obs)
                obs, _, _, done, _ = env.step(action)
                done_any |= done
                touches.append(microduck_mdp._sensor_any_contact(sim, "head_floor"))
                if t == 0:
                    assert torch.equal(obs[~done_any, 48], flag[~done_any].float())
                if args.video:
                    writer.add_image(_recorded_frame(env.render()))
                if t >= duration - 25:
                    height, tilt, error, joints = posture_errors(sim, goal, legs)
                    knee = joints[:, [3, 12]].abs().mean(-1)
                    window.append(torch.stack([height, tilt, error, knee], dim=1))
            assert torch.equal(cmd.command[~done_any, 0], flag[~done_any].float())
            if not args.perturbed:
                assert not sim.command_manager.get_command("head_pose").any()
            height, tilt, error, knee = torch.stack(window).unbind(-1)
            valid = within_target(height, goal_height, tilt, error)
            held.append(valid.all(0) & ~done_any)
            contacts.append(torch.stack(touches, 1))
            necks.append((joints - stand)[:, 5:9])
            joint_term = sim.action_manager.get_term("joint_pos")
            col = list(joint_term.target_ids).index(microduck_mdp._servo_joint_ids(sim, robot)[5])
            requested.append(joint_term._processed_actions[:, col].clone())
            measures.append(torch.stack(window).mean(0))
        first = held[0] & held[1]
        second = held[1] & held[2]
        cycle = first & second
        clear = ~torch.cat(contacts, dim=1).any(1)
        result = {
            "cycles_without_head_contact": int((cycle & clear).sum()),
            "checkpoint": args.checkpoint.name,
            "iteration": iteration,
            "env_steps": step,
            "seed": args.seed,
            "num_envs": n,
            "perturbations": args.perturbed,
            "start_sitting": int(initial.sum()),
            "start_standing": int((~initial).sum()),
            "resets": int(done_any.sum()),
            "initial_hold": int(held[0].sum()),
            "cycles": int(cycle.sum()),
            "stand_sit_stand": int((cycle & ~initial).sum()),
            "sit_stand_sit": int((cycle & initial).sum()),
            "schedule_s": [2.0, 4.5, 4.5],
            "hold_s": 0.5,
            "max_height_error_m": 0.015,
            "max_tilt_deg": 20.0,
            "max_leg_rmse_rad": 0.35,
        }
        for label, first_mask in (("sit_down", ~initial), ("stand_up", initial)):
            success = torch.where(first_mask, first, second)
            stats = torch.where(first_mask[:, None], measures[1], measures[2])
            contact = torch.where(first_mask[:, None], contacts[1], contacts[2])
            neck = torch.where(first_mask[:, None], necks[1], necks[2])
            actual = neck[:, 0] + stand[:, 5]
            target = torch.where(first_mask, requested[1], requested[2])
            idx = torch.arange(1, duration + 1, device=contact.device)
            runs = idx - torch.where(contact, 0, idx).cummax(1).values
            result[label] = {
                "first_command_trials": int(first_mask.sum()),
                "first_command_targets_held": int((first_mask & held[1]).sum()),
                "first_command_height_m": (
                    float(measures[1][first_mask, 0].median()) if first_mask.any() else None
                ),
                "median_actual_neck_rad": float(actual.median()),
                "median_requested_neck_rad": float(target.median()),
                "near_lower_stop": int((actual < -1.54).sum()),
                "head_contact_any": int(contact.any(1).sum()),
                "head_contact_all_last_half_second": int(contact[:, -25:].all(1).sum()),
                "head_contact_any_last_half_second": int(contact[:, -25:].any(1).sum()),
                "median_total_contact_s": float(contact.sum(1).median()) / hz,
                "median_longest_contact_s": float(runs.amax(1).median()) / hz,
                "median_neck_delta_rad": neck.median(0).values.tolist(),
                "successes": int(success.sum()),
                "targets_held": int(torch.where(first_mask, held[1], held[2]).sum()),
                "median_height_m": float(stats[:, 0].median()),
                "median_tilt_deg": float(stats[:, 1].median()),
                "median_leg_rmse_rad": float(stats[:, 2].median()),
                "median_abs_knee_rad": float(stats[:, 3].median()),
            }
        if stand_seconds:
            result["extended_stand"] = check_standing(
                env, model, obs, stand, cfg, stand_seconds * hz, cycle & clear, writer
            )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perturbed", action="store_true")
    parser.add_argument(
        "--stand-seconds", type=int, default=0, help="固定站姿开场，站→坐→站之后额外连续站立的秒数"
    )
    parser.add_argument(
        "--full-curriculum", action="store_true", help="对早期权重也使用至少第 72000 步的随机化难度"
    )
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args)
    print(json.dumps(result, indent=2))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

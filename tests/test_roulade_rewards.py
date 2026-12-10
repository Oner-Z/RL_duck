"""前滚翻回正奖励：门限、目标姿态与真实环境接线。"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import env as duck_env
from mjlab.tasks.registry import load_env_cfg

ROULADE_TASK = "Mjlab-Roulade-Flat-MicroDuck"


class _HeadAsset:
    # 被动关节故意穿插在头颈关节之间，不能把动作维度当作实体关节下标。
    joint_names = (
        "neck_pitch", "passive_neck_pitch_backlash", "head_pitch",
        "head_yaw", "head_roll", "left_knee",
    )

    def __init__(self, num_envs):
        home = torch.tensor([[0.3491, 0.0, 0.3491, 0.0, 0.0, -0.0049]])
        self.data = SimpleNamespace(
            default_joint_pos=home.expand(num_envs, -1).clone(),
            joint_pos=home.expand(num_envs, -1).clone(),
        )

    def find_joints(self, pattern):
        ids = [i for i, name in enumerate(self.joint_names) if re.fullmatch(pattern, name)]
        return ids, [self.joint_names[i] for i in ids]


def _reward_env(angles, head_latches):
    num_envs = len(angles)
    return SimpleNamespace(
        scene={"robot": _HeadAsset(num_envs)},
        common_step_counter=0,
        _roulade_last_update_step=0,
        _roulade_accum=torch.deg2rad(torch.tensor(angles, dtype=torch.float)),
        _roulade_max=torch.deg2rad(torch.tensor(angles, dtype=torch.float)),
        _roulade_paid=torch.zeros(num_envs),
        _roulade_head_latch=torch.tensor(head_latches),
    )


def test_neck_cost_waits_for_over_head_roll_and_stays_active_after_backfall():
    """起手与翻滚中不罚，落地逐渐启用；后倒不能关掉已开启的代价。"""
    env = _reward_env([0, 180, 260, 295, 330, 360, 360], [True] * 6 + [False])
    env.scene["robot"].data.joint_pos[:, 0] += 0.5

    cost = duck_env.roulade_neck_return_cost(env, math.radians(260), math.radians(330))
    torch.testing.assert_close(cost, torch.tensor([0, 0, 0, 0.125, 0.25, 0.25, 0]))

    # 累计最大转角仍然记录已完成翻滚，即使当前姿态又向后倒。
    env._roulade_accum[5] = math.radians(180)
    after_backfall = duck_env.roulade_neck_return_cost(
        env, math.radians(260), math.radians(330),
    )
    torch.testing.assert_close(after_backfall, cost)


def test_neck_cost_targets_home_and_ignores_legs_and_passive_joints():
    """站立 HOME 零代价；两种俯仰偏差都会受罚，腿和被动关节不参与。"""
    env = _reward_env([360] * 5, [True] * 5)
    joints = env.scene["robot"].data.joint_pos
    joints[0, [1, 5]] += 1.0  # 被动关节、腿部不受这一项约束。
    joints[1, 0] += 0.5
    joints[2, 0] -= 0.5
    joints[3, 2] += 0.5
    joints[4, :3:2] = 0.0  # 全零并不是默认站立头颈姿态。

    cost = duck_env.roulade_neck_return_cost(env, math.radians(260), math.radians(330))
    torch.testing.assert_close(cost, torch.tensor([0, 0.25, 0.25, 0.25, 2 * 0.3491**2]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo Warp 需要 CUDA")
def test_roulade_env_runs_with_neck_reward_and_resets_completion_gate():
    """真实环境必须注册负权重奖励，能前进一步，并在 reset 后关闭门限。"""
    env = duck_env.DuckEnv(num_envs=2, device="cuda:0", seed=0, task=ROULADE_TASK)
    try:
        base = env.unwrapped
        reward = base.reward_manager.get_term_cfg("roulade_neck_return")
        assert reward.weight == pytest.approx(-1.0)
        landing = base.reward_manager.get_term_cfg("roulade_landing_composite")
        assert reward.params == {k: landing.params[k] for k in ("gate_lo", "gate_hi")}
        # 通过运行中的课程表固定站立起点；env.cfg 是配置副本，直接改它不生效。
        mix = base.curriculum_manager.get_term_cfg("roulade_spawn_mix")
        mix.params["param_stages"] = [
            {"step": 0, "params": {"standing_prob": 1.0, "midroll_prob": 0.0}},
        ]
        env.reset()

        actions = torch.zeros(2, env.action_dim, device=env.device)
        obs, _, rewards, _, _ = env.step(actions)
        assert obs.shape == (2, 61)
        assert torch.isfinite(rewards).all()
        torch.testing.assert_close(reward.func(base, **reward.params), torch.zeros(2, device=env.device))

        # 即便 rollout 的进度奖励已在本步更新，新增项也不应再次积分。
        before = base._roulade_accum.clone()
        reward.func(base, **reward.params)
        torch.testing.assert_close(base._roulade_accum, before)

        base._roulade_max.fill_(2 * math.pi)
        base._roulade_head_latch.fill_(True)
        env.reset()
        torch.testing.assert_close(reward.func(base, **reward.params), torch.zeros(2, device=env.device))
    finally:
        env.close()


@pytest.mark.parametrize("task", ["Mjlab-Velocity-Flat-MicroDuck", "Mjlab-StandUp-Flat-MicroDuck"])
def test_head_return_does_not_change_other_tasks(task):
    cfg = load_env_cfg(task)
    before = {name: term.weight for name, term in cfg.rewards.items()}
    duck_env.configure_roulade_head_return(cfg, task)
    assert {name: term.weight for name, term in cfg.rewards.items()} == before

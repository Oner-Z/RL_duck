"""前滚翻防刷分：踱步、门限棘轮、完整翻转、课程出生与自动重置。"""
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
from mjlab_microduck.tasks import mdp as microduck_mdp

ROULADE_TASK = "Mjlab-Roulade-Flat-MicroDuck"
PROGRESS_PARAMS = {
    "target_angle": 2 * math.pi, "max_paid_rate": 5.0, "min_angle": 0.0,
}
GATES = {"gate_lo": math.radians(260), "gate_hi": math.radians(330)}
STANDING_PARAMS = {
    "target_height": 0.115, "height_std": 0.015, "upright_std": 0.3,
    **GATES, "sensor_name": "feet_ground_contact",
}


class _Scene(dict):
    def __init__(self, robot):
        super().__init__(robot=robot)
        num_envs = robot.data.joint_pos.shape[0]
        self.terrain = SimpleNamespace(env_origins=torch.zeros(num_envs, 3))
        self.sensors = {
            name: SimpleNamespace(data=SimpleNamespace(found=torch.zeros(num_envs, slots)))
            for name, slots in (("robot_ground_contact", 1), ("head_ground_contact", 1),
                                ("feet_ground_contact", 2))
        }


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
            joint_vel=torch.zeros(num_envs, len(self.joint_names)),
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.115]]).repeat(num_envs, 1),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(num_envs, 1),
            root_link_lin_vel_w=torch.zeros(num_envs, 3),
            root_link_ang_vel_b=torch.zeros(num_envs, 3),
            root_link_ang_vel_w=torch.zeros(num_envs, 3),
            body_link_ang_vel_w=torch.zeros(num_envs, 1, 3),
            body_link_pos_w=torch.tensor([[[0., 0., 0.2]]]).repeat(num_envs, 1, 1),
            body_link_quat_w=torch.tensor([[[2**-0.5, 0, 2**-0.5, 0]]]).repeat(num_envs, 1, 1),
        )

    def find_joints(self, pattern):
        ids = [i for i, name in enumerate(self.joint_names) if re.fullmatch(pattern, name)]
        return ids, [self.joint_names[i] for i in ids]

    def find_bodies(self, pattern):
        assert pattern == "jaw_soft"
        return [0], ["jaw_soft"]


def _reward_env(angles, head_latches):
    num_envs = len(angles)
    return SimpleNamespace(
        scene=_Scene(_HeadAsset(num_envs)),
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

    cost = duck_env.roulade_neck_return_cost(env, **GATES, height_low=0.09, height_high=0.11)
    torch.testing.assert_close(cost, torch.tensor([0, 0, 0, 0.125, 0.25, 0.25, 0]))

    # 累计最大转角仍然记录已完成翻滚，即使当前姿态又向后倒。
    env._roulade_accum[5] = math.radians(180)
    after_backfall = duck_env.roulade_neck_return_cost(
        env, **GATES, height_low=0.09, height_high=0.11,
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

    cost = duck_env.roulade_neck_return_cost(env, **GATES, height_low=0.09, height_high=0.11)
    torch.testing.assert_close(cost, torch.tensor([0, 0.25, 0.25, 0.25, 2 * 0.3491**2]))


def _motion_env(num_envs=1, spawn_angle=0):
    env = _reward_env([spawn_angle] * num_envs, [spawn_angle != 0] * num_envs)
    env.num_envs = num_envs
    env.device = "cpu"
    env.step_dt = 0.02
    env.action_manager = SimpleNamespace(action=torch.zeros(num_envs, 14))
    env.sim = SimpleNamespace(data=SimpleNamespace(qpos=torch.zeros(num_envs, 7)))
    env.sim.data.qpos[:, 3] = math.cos(math.radians(spawn_angle) / 2)
    env.sim.data.qpos[:, 5] = math.sin(math.radians(spawn_angle) / 2)
    env.scene["robot"].data.root_link_quat_w.copy_(env.sim.data.qpos[:, 3:7])
    env.scene.sensors["robot_ground_contact"].data.found.fill_(1)
    env.scene.sensors["feet_ground_contact"].data.found.fill_(1)
    duck_env.reset_roulade_tracking(env, torch.arange(num_envs))
    return env


def _pitch_step(env, degrees, supported=True):
    env.common_step_counter += 1
    angles = torch.deg2rad(torch.as_tensor(degrees, dtype=torch.float).expand(env.num_envs))
    quat = env.scene["robot"].data.root_link_quat_w
    quat.zero_()
    quat[:, 0] = torch.cos(angles / 2)
    quat[:, 2] = torch.sin(angles / 2)
    env.scene.sensors["robot_ground_contact"].data.found[:] = float(supported)
    return duck_env.roulade_geometric_progress(env, **PROGRESS_PARAMS)


def test_small_steps_with_angular_velocity_bias_cannot_buy_rotation():
    """身体姿态不变时，即便角速度报正数，也不得累计到翻转或领取奖励。"""
    env = _motion_env()
    env.scene["robot"].data.root_link_ang_vel_b[:, 1] = 3.0
    for _ in range(400):
        reward = _pitch_step(env, 0)
        assert reward.item() == 0
    assert env._roulade_max.item() == 0
    assert not env._roulade_head_latch.any()


def test_small_rocking_with_airborne_return_cannot_ratchet_progress():
    """第一次前倾已有反馈，但重复 200 次只支付最初 15°，不能刷圈数或分数。"""
    env = _motion_env()
    total = 0.0
    for i in range(200):
        # 使用真实的渐进姿态，避免单步超出每秒支付上限。
        for degrees in (5, 10, 15):
            reward = _pitch_step(env, degrees, supported=True).item()
            assert (reward > 0) == (i == 0)
            total += reward * env.step_dt
        assert _pitch_step(env, 0, supported=False).item() == 0
    assert total == pytest.approx(15 / 360, abs=1e-5)
    assert torch.rad2deg(env._roulade_max).item() == pytest.approx(15, abs=1e-3)
    assert env._roulade_accum.item() == pytest.approx(0, abs=1e-4)


def test_tuck_progress_pays_for_improvement_but_not_holding_or_revisiting():
    env = _motion_env()
    assert duck_env.roulade_tuck_progress(env).item() == 0
    home = env.scene["robot"].data.joint_pos.clone()
    env.scene["robot"].data.joint_pos[:, [0, 2]] = torch.tensor([-1., 1.])
    first = duck_env.roulade_tuck_progress(env).item() * env.step_dt
    assert 0 < first <= 1
    assert duck_env.roulade_tuck_progress(env).item() == 0
    env.scene["robot"].data.joint_pos.copy_(home)
    assert duck_env.roulade_tuck_progress(env).item() == 0
    env.scene["robot"].data.joint_pos[:, [0, 2]] = torch.tensor([-1., 1.])
    assert duck_env.roulade_tuck_progress(env).item() == 0


def test_head_approach_requires_forward_lean_and_only_pays_new_quality():
    env = _motion_env()
    head = env.scene["robot"].data
    assert duck_env.roulade_head_approach(env).item() == 0
    head.body_link_pos_w[:, 0, 2] = 0.02
    # 仅低头、没有实际前倾，不买翻滚进度。
    assert duck_env.roulade_head_approach(env).item() == 0
    _pitch_step(env, 30)
    paid = duck_env.roulade_head_approach(env).item() * env.step_dt
    assert 0 < paid <= 1
    for degrees in (10, 30, 10, 30):
        _pitch_step(env, degrees)
        assert duck_env.roulade_head_approach(env).item() == pytest.approx(0, abs=1e-5)
    _pitch_step(env, 180)
    assert duck_env.roulade_head_approach(env).item() == 0


def test_head_and_inversion_milestones_are_paid_once():
    env = _motion_env()
    env.scene.sensors["head_ground_contact"].data.found.fill_(1)
    _pitch_step(env, 60)
    assert duck_env.roulade_milestone_bonus(env).item() * env.step_dt == pytest.approx(2.)
    assert duck_env.roulade_milestone_bonus(env).item() == 0
    _pitch_step(env, 180)
    assert duck_env.roulade_milestone_bonus(env).item() * env.step_dt == pytest.approx(1.)
    assert duck_env.roulade_milestone_bonus(env).item() == 0


@pytest.mark.parametrize("angle", [60, 180, 300])
def test_curriculum_spawns_do_not_buy_milestones_and_early_spawns_need_real_head_contact(angle):
    env = _motion_env(spawn_angle=angle)
    assert not env._roulade_from_standing.any()
    assert env._roulade_head_latch.item() == (angle >= 170)
    assert duck_env.roulade_milestone_bonus(env).item() == 0
    assert duck_env.roulade_tuck_progress(env).item() == 0
    assert duck_env.roulade_head_approach(env).item() == 0


def test_bounded_cost_contains_finite_spikes_and_records_clipping():
    env = _motion_env(6)
    values = torch.tensor([0., 7., 1e12, torch.inf, torch.nan, -torch.inf])
    result = duck_env.roulade_bounded_cost(
        env, bounded_func=lambda _env: values, max_abs_value=100.,
    )
    torch.testing.assert_close(result, torch.tensor([0., 7., 100., 100., 0., -100.]))
    assert env._roulade_reward_clipped.tolist() == [False, False, True, True, True, True]
    env._roulade_shaping_best.fill_(1.)
    duck_env.reset_roulade_tracking(env, torch.tensor([2]))
    assert not env._roulade_reward_clipped[2]
    assert env._roulade_reward_clipped[3:].all()
    assert env._roulade_shaping_best[2].isnan().all()
    assert (env._roulade_shaping_best[3:] == 1.).all()


def test_smoothing_cost_is_light_before_roll_and_stronger_only_after_actual_progress():
    env = _motion_env(5)
    env._roulade_accum[:] = torch.deg2rad(torch.tensor([0., 180., 295., 360., 360.]))
    env._roulade_max.copy_(env._roulade_accum)
    env._roulade_head_latch[:] = torch.tensor([False, True, True, True, False])
    cost = duck_env.roulade_post_roll_cost(
        env, cost_func=lambda _env: torch.full((5,), 10.), initial_fraction=0.2, **GATES,
    )
    torch.testing.assert_close(cost, torch.tensor([2., 2., 6., 10., 2.]))


def test_finite_but_nonphysical_states_reset_before_nan():
    env = _motion_env(6)
    data = env.scene["robot"].data
    data.root_link_ang_vel_b[0, 1] = 5.5  # 正常过顶角速度不能被当作异常。
    data.root_link_lin_vel_w[1, 0] = 11.
    data.root_link_ang_vel_b[2, 1] = 61.
    data.joint_vel[3, 0] = 101.
    env.action_manager.action[4, 0] = 11.
    data.root_link_pos_w[5, 2] = 1.1
    assert duck_env.roulade_invalid_state(env).tolist() == [False, True, True, True, True, True]


def test_invalid_state_cannot_buy_progress_or_milestones_by_resetting_early():
    env = _motion_env()
    env.action_manager.action.fill_(11.)
    assert duck_env.roulade_invalid_state(env).item()
    env.scene.sensors["head_ground_contact"].data.found.fill_(1)
    assert _pitch_step(env, 60).item() == 0
    assert not env._roulade_head_latch.any()
    assert duck_env.roulade_milestone_bonus(env).item() == 0
    assert duck_env.roulade_head_approach(env).item() == 0
    assert duck_env.roulade_invalid_cost(env).item() * env.step_dt == pytest.approx(1.)


def test_discovery_config_has_no_timed_penalty_ramp_and_is_idempotent():
    cfg = load_env_cfg(ROULADE_TASK)
    for _ in range(2):
        duck_env.configure_roulade_rewards(cfg, ROULADE_TASK)
        assert cfg.rewards["roulade_progress"].params["min_angle"] == 0.
        assert len(cfg.curriculum["roulade_spawn_mix"].params["param_stages"]) == 1
        assert not {"action_rate_weight", "arrival_damping_weight", "torque_rate_weight",
                    "gentle_landing_weight", "com_range", "head_com_range"} & cfg.curriculum.keys()
        action = cfg.rewards["action_rate_l2"]
        assert action.func is duck_env.roulade_bounded_cost
        assert action.params["bounded_func"] is duck_env.roulade_post_roll_cost
        assert action.params["initial_fraction"] == pytest.approx(0.2)
        damping = cfg.rewards["arrival_damping"]
        assert "asset_cfg" in damping.params
        assert damping.params["asset_cfg"].body_names == ("trunk_base",)
        assert cfg.events["randomize_com"].params["ranges"] == (-0.003, 0.003)
        assert cfg.terminations["nan_state"].func is duck_env.roulade_invalid_state


def test_revisiting_head_pivot_frontier_pays_nothing():
    """即使头顶触地并有向前角速度，重访旧角度也不能重复领取支撑奖励。"""
    env = _motion_env()
    env.scene.sensors["head_ground_contact"].data.found.fill_(1)
    env.scene["robot"].data.root_link_ang_vel_b[:, 1] = 3
    params = {"sensor_name": "head_ground_contact", "angle_lo": math.radians(30),
              "angle_hi": math.radians(240), "rate_norm": 2.0}
    _pitch_step(env, 60)
    assert duck_env.roulade_frontier_head_pivot(env, **params).item() > 0
    for angle in (40, 60, 40, 60):
        assert _pitch_step(env, angle).item() == pytest.approx(0, abs=1e-5)
        assert duck_env.roulade_frontier_head_pivot(env, **params).item() == pytest.approx(0, abs=1e-5)


def test_complete_roll_unwraps_pi_once_and_keeps_upstream_rewards_in_sync():
    """每步 4°，跨 ±π 完成 360°；总进度只付一圈，同一步上游不得再次积分。"""
    env = _motion_env(2)
    env.scene.sensors["head_ground_contact"].data.found.fill_(1)
    total = torch.zeros(2)
    for angle in range(4, 361, 4):
        # 第二个环境保持站立。
        total += _pitch_step(env, [angle, 0]) * env.step_dt
        before = env._roulade_accum.clone()
        microduck_mdp._update_roulade_accum(env, env.scene["robot"])
        torch.testing.assert_close(env._roulade_accum, before)
    torch.testing.assert_close(total, torch.tensor([1.0, 0.0]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(env._roulade_max, torch.tensor([2 * math.pi, 0.0]))
    assert env._roulade_head_latch.tolist() == [True, False]
    assert env._roulade_inverted.tolist() == [True, False]
    assert _pitch_step(env, [360, 0]).sum().item() == 0


def test_airborne_and_sideways_motion_cannot_unlock_landing():
    env = _motion_env(2)
    env.scene.sensors["head_ground_contact"].data.found.fill_(1)
    quat = env.scene["robot"].data.root_link_quat_w
    for degrees in range(4, 361, 4):
        angle = math.radians(degrees)
        # 第二只先侧倒 90° 再绕身体 y 轴转：横轴不再水平，不能记为前滚翻。
        quat[0] = torch.tensor([math.cos(angle / 2), 0, math.sin(angle / 2), 0])
        quat[1] = torch.tensor([math.cos(angle / 2), math.cos(angle / 2),
                                math.sin(angle / 2), math.sin(angle / 2)]) * 2**-0.5
        env.scene.sensors["robot_ground_contact"].data.found[:, 0] = torch.tensor([0, 1])
        env.common_step_counter += 1
        duck_env.roulade_geometric_progress(env, **PROGRESS_PARAMS)
    gate = microduck_mdp._roulade_completion_gate(env, **GATES, require_head=True)
    torch.testing.assert_close(gate, torch.zeros(2))


def test_exit_bobbing_cannot_repeat_rise_reward():
    env = _motion_env(spawn_angle=300)
    params = {"max_height": 0.125, "gate_lo": math.pi, "gate_hi": math.radians(260)}
    heights = (0.06, 0.08, 0.06, 0.08, 0.10)
    rewards = []
    for height in heights:
        env.scene["robot"].data.root_link_pos_w[:, 2] = height
        _pitch_step(env, 300)
        rewards.append(duck_env.roulade_frontier_rise(env, **params).item())
    assert rewards == pytest.approx([0, 1, 0, 0, 1])


def test_arrival_damping_leaves_takeoff_free_and_damps_only_after_roll():
    """同样高处直立并有俯仰角速度：起手不扣，落地按完成门限渐变扣分。"""
    env = _motion_env(5)
    env._roulade_accum[:] = torch.deg2rad(torch.tensor([0., 180., 295., 360., 360.]))
    env._roulade_max.copy_(env._roulade_accum)
    env._roulade_head_latch[:] = torch.tensor([False, True, True, True, False])
    env.scene["robot"].data.body_link_ang_vel_w[:, 0, 1] = 2
    params = {
        "height_low": 0.09, "height_high": 0.11,
        "tilt_full_deg": 20., "tilt_zero_deg": 45.,
        "asset_cfg": SimpleNamespace(name="robot", body_ids=[0]),
    }
    assert microduck_mdp.body_ang_vel_at_height(env, **params).tolist() == [4.] * 5
    cost = duck_env.roulade_arrival_damping(env, **GATES, **params)
    torch.testing.assert_close(cost, torch.tensor([0., 0., 2., 4., 0.]))


def test_success_requires_real_roll_and_continuous_stable_landing():
    env = _motion_env(4)
    env.scene.sensors["head_ground_contact"].data.found.fill_(1)
    # 0 完整翻滚；1 无头顶支撑；2 不曾倒立；3 课程出生（仅算恢复）。
    env._roulade_from_standing[3] = False
    for degrees in range(4, 361, 4):
        _pitch_step(env, degrees)
    env._roulade_head_latch[1] = False
    env._roulade_inverted[2:] = False
    for _ in range(14):
        _pitch_step(env, 360)
        duck_env.roulade_stable_standing(env, **STANDING_PARAMS)
    assert not env._roulade_success.any()
    # 踱动打断稳定计时，而不是把零碎的稳定帧凑够 0.3 秒。
    env.scene["robot"].data.root_link_lin_vel_w[:, 0] = 0.3
    _pitch_step(env, 360)
    duck_env.roulade_stable_standing(env, **STANDING_PARAMS)
    env.scene["robot"].data.root_link_lin_vel_w.zero_()
    for _ in range(15):
        _pitch_step(env, 360)
        duck_env.roulade_stable_standing(env, **STANDING_PARAMS)
    assert env._roulade_step_outcome["success"].tolist() == [True, False, False, False]
    assert env._roulade_step_outcome["recovery_success"].tolist() == [True, False, False, True]
    torch.testing.assert_close(duck_env.roulade_completion_bonus(env) * env.step_dt,
                               torch.tensor([1.0, 0, 0, 1]))
    _pitch_step(env, 360)
    duck_env.roulade_stable_standing(env, **STANDING_PARAMS)
    assert not duck_env.roulade_completion_bonus(env).any()


def test_reversing_to_start_cannot_collect_landing_or_count_as_success():
    env = _motion_env()
    env.scene.sensors["head_ground_contact"].data.found.fill_(1)
    for angle in (*range(4, 333, 4), *range(328, -1, -4)):
        _pitch_step(env, angle)
    assert torch.rad2deg(env._roulade_max).item() > 330
    assert env._roulade_head_latch.all()
    # 仅靠最大历史转角会把这次倒回站立的失败也当成落地，新的正奖励必须为零。
    assert microduck_mdp.roulade_upright_after_roll(env, **GATES).item() == 1
    cfg = load_env_cfg(ROULADE_TASK)
    duck_env.configure_roulade_rewards(cfg, ROULADE_TASK)
    term = cfg.rewards["roulade_upright_after_roll"]
    assert term.func(env, **term.params).item() == 0
    for _ in range(20):
        _pitch_step(env, 0)
        assert duck_env.roulade_stable_standing(env, **STANDING_PARAMS).item() == 0
    assert not env._roulade_success.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo Warp 需要 CUDA")
def test_roulade_env_runs_with_neck_reward_and_resets_completion_gate():
    """真实环境必须注册负权重奖励，能前进一步，并在 reset 后关闭门限。"""
    env = duck_env.DuckEnv(num_envs=2, device="cuda:0", seed=0, task=ROULADE_TASK)
    try:
        base = env.unwrapped
        reward = base.reward_manager.get_term_cfg("roulade_neck_return")
        assert reward.weight == pytest.approx(-1.0)
        assert reward.params["bounded_func"] is duck_env.roulade_neck_return_cost
        reward_params = reward.params
        landing = base.reward_manager.get_term_cfg("roulade_landing_composite")
        assert {k: reward_params[k] for k in GATES} == {k: landing.params[k] for k in GATES}
        assert reward_params["height_low"] == pytest.approx(0.09)
        assert reward_params["height_high"] == pytest.approx(0.11)
        damping = base.reward_manager.get_term_cfg("arrival_damping")
        assert damping.params["bounded_func"] is duck_env.roulade_arrival_damping
        assert {k: damping.params[k] for k in GATES} == GATES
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
        assert base.reward_manager.active_terms[0] == "roulade_progress"
        assert not base._roulade_step_outcome["success"].any()
        assert not damping.func(base, **damping.params).any()
        torch.testing.assert_close(reward.func(base, **reward.params), torch.zeros(2, device=env.device))

        # 即便 rollout 的进度奖励已在本步更新，新增项也不应再次积分。
        before = base._roulade_accum.clone()
        reward.func(base, **reward.params)
        torch.testing.assert_close(base._roulade_accum, before)

        base._roulade_max.fill_(2 * math.pi)
        base._roulade_head_latch.fill_(True)
        base._roulade_success.fill_(True)
        env.reset()
        torch.testing.assert_close(reward.func(base, **reward.params), torch.zeros(2, device=env.device))
        assert not base._roulade_success.any()
        assert base._roulade_from_standing.all()

        # 自动重置返回重置前结果；只清理结束回合的那只，不能污染另一只的进度。
        env.step(actions)
        base._roulade_success[0] = True
        base._roulade_max[0] = 2 * math.pi
        base._roulade_head_latch[0] = True
        base._roulade_accum[1] = 1.0
        base._roulade_max[1] = 1.0
        base.episode_length_buf[0] = base.max_episode_length - 1
        _, _, rewards, done, info = env.step(actions)
        assert done.tolist() == [True, False]
        assert info["roulade"]["success"].tolist() == [True, False]
        assert not base._roulade_success[0]
        assert base._roulade_max[0].item() == 0
        assert base._roulade_max[1].item() >= 1.0
        assert torch.isfinite(rewards).all()
    finally:
        env.close()


@pytest.mark.parametrize("task", ["Mjlab-Velocity-Flat-MicroDuck", "Mjlab-StandUp-Flat-MicroDuck"])
def test_head_return_does_not_change_other_tasks(task):
    cfg = load_env_cfg(task)
    before = {name: term.weight for name, term in cfg.rewards.items()}
    duck_env.configure_roulade_rewards(cfg, task)
    assert {name: term.weight for name, term in cfg.rewards.items()} == before

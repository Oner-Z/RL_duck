"""回归测试：头部支撑时不能靠腿部姿势、高度或静止反复得分。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import env
import sitstand
from mjlab.tasks.registry import load_env_cfg


def test_contact_removes_credit_without_erasing_costs_or_affecting_neighbors():
    # 每个环境独立处理，离地后下一步就能重新获得奖励。
    found = torch.tensor([[1], [0], [1]])
    scene = SimpleNamespace(sensors={"head_floor": SimpleNamespace(data=SimpleNamespace(found=found))})
    sim = SimpleNamespace(scene=scene)
    score = torch.tensor([3.0, 2.0, -1.0])
    assert sitstand.head_clear_reward(sim, lambda _: score).tolist() == [0.0, 2.0, -1.0]
    found.zero_()
    assert torch.equal(sitstand.head_clear_reward(sim, lambda _: score), score)


def test_head_support_cannot_collect_positive_posture_terms():
    cfg = load_env_cfg(env.SITSTAND_TASK)
    sitstand.configure_sitstand_v5(cfg)
    found = torch.tensor([[1], [0]])
    sensor = SimpleNamespace(data=SimpleNamespace(found=found))
    sim = SimpleNamespace(scene=SimpleNamespace(sensors={"head_floor": sensor}))
    for name in ("posture_pose_legs", "posture_height", "posture_height_sharp",
                 "posture_stillness", "posture_composite", "upright_linear",
                 "upright_while_tall", "rise_bootstrap", "head_pose_tracking"):
        term = cfg.rewards[name]
        params = dict(term.params, reward_func=lambda _, **kw: torch.ones(2))
        assert term.func(sim, **params).tolist() == [0.0, 1.0], name
    cost = cfg.rewards["head_floor"]
    rates = cost.weight * cost.func(sim)
    assert rates[0] < 0
    assert rates[1] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_neck_target_is_limited_and_excess_is_charged():
    duck = env.DuckEnv(num_envs=2, task=env.SITSTAND_TASK, device="cuda:0",
                       sitstand_reward_version=5, sitstand_training=True)
    try:
        duck.reset()
        sim = duck.unwrapped
        term = sim.action_manager.get_term("joint_pos")
        col = term.target_names.index("neck_pitch")
        action = torch.zeros((2, 14), device=duck.device)
        action[0, col] = -12.0
        sim.action_manager.process_action(action)
        lower = sim.scene["robot"].data.joint_pos_limits[0, term.target_ids[col], 0]
        assert torch.isclose(term._processed_actions[0, col], lower)
        cost = sim.reward_manager.get_term_cfg("joint_target_excess")
        penalty = cost.weight * cost.func(sim)
        assert penalty[0] < 0
        assert penalty[1] == 0
        assert duck.training_metadata["sitstand_reward_version"] == 5
    finally:
        duck.close()


def test_v6_requires_upright_clear_and_supported_rest():
    # 目标站姿、单脚、顶地、躺倒、速度过大、坐姿、错误指令。
    zero = torch.zeros(7)
    score = sitstand.sitstand_endpoint_score(
        sit=torch.tensor([False] * 5 + [True, False]),
        dz=torch.tensor([0.] * 6 + [-0.055]),
        leg_mse=torch.tensor([0.] * 6 + [0.4]),
        knee_mse=torch.tensor([0.] * 6 + [1.82]),
        head_mse=zero,
        cosine=torch.tensor([1., 1., 1., 0., 1., 1., 1.]),
        two_feet=torch.tensor([True, False, True, True, True, False, True]),
        contact=torch.tensor([False, False, True, False, False, False, False]),
        speed_sq=torch.tensor([0., 0., 0., 0., 0.25, 0., 0.]),
        angular_sq=zero,
    )
    assert score[0] == score[5]
    assert score[0] > score[4] > score[1] > score[6]
    assert score[2] <= 0
    assert score[3] < 0


def test_v6_only_ends_falls_and_forces_alternation_during_training():
    for training in (True, False):
        cfg = load_env_cfg(env.SITSTAND_TASK)
        sitstand.configure_sitstand_v6(cfg, training)
        assert ("sustained_fall" in cfg.terminations) == training
        assert ("fall_end" in cfg.rewards) == training
        assert isinstance(cfg.commands["twist"], sitstand.SitStandCyclesCfg) == training
        assert cfg.rewards["head_floor"].weight < 0
        assert cfg.rewards["posture_composite"].func == sitstand.sitstand_endpoint
        assert "posture_pose_legs" not in cfg.rewards
        assert cfg.curriculum["push_magnitude"] == load_env_cfg(env.SITSTAND_TASK).curriculum["push_magnitude"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_v6_gpu_command_and_reward():
    from model import ActorCritic

    duck = env.DuckEnv(num_envs=64, task=env.SITSTAND_TASK, device="cuda:0",
                       sitstand_reward_version=6, sitstand_training=True)
    try:
        obs, _ = duck.reset()
        sim = duck.unwrapped
        actor = ActorCritic(duck.obs_dim, duck.critic_obs_dim, duck.action_dim).to(duck.device)
        sitstand.init_sitstand_keyframes(actor, sim)
        robot = sim.scene["robot"]
        seated = (robot.data.root_link_pos_w[:, 2] - sim.scene.terrain.env_origins[:, 2]) < 0.09
        assert 0 < seated.sum() < len(seated)
        assert torch.equal(obs[:, 48], seated.float())
        cmd = sim.command_manager.get_term("twist")
        assert ((cmd.time_left >= 1.) & (cmd.time_left <= 2.)).all()
        with torch.no_grad():
            action = actor.act_inference(obs)
            assert torch.allclose(action[:, 3], seated.float() * 1.355, atol=0.05)
            assert torch.allclose(action[:, 12], -seated.float() * 1.355, atol=0.05)
            cmd.time_left.fill_(0.001)
            obs, _, rewards, done, _ = duck.step(action)
            assert torch.equal(obs[~done, 48], (~seated[~done]).float())
            assert torch.isfinite(rewards).all()
            assert sim.scene.sensors["feet_ground_contact"].data.found.flatten(1).shape[1] == 2
            for _ in range(75):
                obs, _, rewards, _, _ = duck.step(actor.act_inference(obs))
                assert torch.isfinite(rewards).all()
    finally:
        duck.close()


def test_standing_extension_excludes_failed_cycles_and_transient_errors(monkeypatch):
    import evaluate_sitstand as ev

    # 原循环失败、重置、瞬间顶地、瞬间倾斜、单脚保持、双脚站稳。
    feet = torch.ones((6, 2))
    feet[4, 1] = 0
    head = torch.zeros((6, 1))
    xy = torch.zeros((6, 3))

    class Scene(dict):
        sensors = {key: SimpleNamespace(data=SimpleNamespace(found=found))
                   for key, found in (("feet_ground_contact", feet), ("head_floor", head))}

    sim = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=xy))))

    def step(t):
        xy[:, 0] += 0.001
        head[2] = int(t == 0)
        done = torch.zeros(6, dtype=torch.bool)
        done[1] = t == 0
        return t + 1, None, None, done, None

    def errors(*_):
        tilt = torch.zeros(6)
        tilt[3] = 21 if head[2] else 0
        return torch.full((6,), 0.115), tilt, torch.zeros(6), None

    monkeypatch.setattr(ev, "posture_errors", errors)
    sim.step_dt = 0.02
    result = ev.check_standing(
        SimpleNamespace(unwrapped=sim, step=step), SimpleNamespace(act_inference=lambda x: x),
        0, torch.zeros((6, 14)), {"stand_z": 0.115, "joint_indices": [3, 12]}, 20,
        torch.tensor([False, True, True, True, True, True]),
    )
    assert result["head_contact_any"] == 1
    assert result["clear_cycles_and_still_standing"] == 2
    assert result["clear_cycles_and_standing_with_95pct_double_support"] == 1
    assert result["stable_median_peak_xy_drift_m"] == pytest.approx(0.02)


def test_v7_rise_allows_weight_shift_then_requires_standing(monkeypatch):
    """起身命令相同，刚开始允许屈膝移重心，0.6 秒后只有伸膝站稳能得到高分。"""
    n = 6
    home = torch.zeros(n, 14)
    joints = home.clone()
    # 每组三个状态，分别是双脚支撑的坐姿、站姿、头触地的坐姿。
    seated = torch.tensor([True, False, True] * 2)
    joints[seated, 3], joints[seated, 12] = 1.35, -1.35
    monkeypatch.setattr(sitstand.microduck_mdp, "_servo_default_joint_pos", lambda *_: home)
    monkeypatch.setattr(sitstand.microduck_mdp, "_servo_joint_pos", lambda *_: joints)
    data = SimpleNamespace(
        root_link_pos_w=torch.zeros(n, 3), root_link_lin_vel_w=torch.zeros(n, 3),
        root_link_ang_vel_w=torch.zeros(n, 3), root_link_quat_w=torch.tensor([[1., 0., 0., 0.]] * n),
    )
    data.root_link_pos_w[:, 2] = torch.where(seated, 0.060, 0.115)
    head = torch.tensor([[0], [0], [1]] * 2)

    class Scene(dict):
        terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))
        sensors = {key: SimpleNamespace(data=SimpleNamespace(found=found))
                   for key, found in (("feet_ground_contact", torch.ones(n, 2)), ("head_floor", head))}

    term = SimpleNamespace(age=torch.tensor([5, 5, 5, 30, 30, 30]))
    cmds = SimpleNamespace(get_command=lambda _: torch.zeros(n, 4), get_term=lambda _: term)
    sim = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)), command_manager=cmds)
    score = sitstand.sitstand_endpoint(
        sim, {3: 1.35, 12: -1.35}, [3, 12], 0.060, 0.115, phased=True,
    )
    assert score[0] > score[1] > 0
    assert score[4] > score[3]
    assert score[2] <= 0
    assert score[5] <= 0


def test_v7_reference_is_observable_and_trainable():
    from model import ActorCritic

    policy = ActorCritic(61, 74, 14)
    policy.fixed_actor_tail = 6
    sitstand.init_sitstand_phases(policy, 64)
    refs = torch.cat([sitstand.sitstand_reference(k) for k in (sitstand._RISE, sitstand._DESCEND)])
    assert refs.shape == (62, 6)
    obs = torch.zeros((62, 61))
    obs[:, -6:] = refs - torch.tensor([-.0873, -.4579, -.0049, .453, .3491, .3491])
    policy.update_actor_normalizer(obs)
    action = policy.act_inference(obs)
    assert torch.allclose(action[:, 1:7], obs[:, -6:], atol=0.025)
    assert torch.allclose(action[:, 10:14], -obs[:, -6:-2], atol=0.025)
    action.sum().backward()
    assert policy.actor[0].weight.grad[:, -6:].abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_v7_gpu_switch_and_phase_reset():
    duck = env.DuckEnv(num_envs=32, task=env.SITSTAND_TASK, device="cuda:0",
                       sitstand_reward_version=7, sitstand_training=True)
    try:
        obs, _ = duck.reset()
        cmd = duck.unwrapped.command_manager.get_term("twist")
        assert (cmd.age == 30).all()
        flag = obs[:, 48].bool()
        flag[::2] = ~flag[::2]
        obs = sitstand.override_sitstand_command(obs, cmd, flag)
        assert (cmd.age[::2] == 0).all()
        assert (cmd.age[1::2] == 30).all()
        assert torch.equal(obs[:, -6:], cmd.reference())
        for _ in range(3):
            obs, _, rewards, _, _ = duck.step(torch.zeros((32, 14), device=duck.device))
            obs = sitstand.override_sitstand_command(obs, cmd, flag)
            assert torch.isfinite(rewards).all()
        assert (cmd.age[::2] == 3).all()
        assert torch.equal(obs[:, -6:], cmd.reference())
        duck.reset()
        assert (cmd.age == 30).all()
    finally:
        duck.close()


def test_v8_start_balance_cannot_reward_head_support_or_later_movement():
    # 双脚站稳、后仰加剧、触地、坐姿、一秒后、单脚。
    data = SimpleNamespace(
        root_link_quat_w=torch.tensor([[1., 0., 0., 0.]] * 6),
        projected_gravity_b=torch.zeros(6, 3),
        root_link_ang_vel_b=torch.zeros(6, 3),
    )
    data.root_link_ang_vel_b[1, 1] = -3
    feet = torch.ones(6, 2)
    feet[5, 0] = 0
    contact = torch.tensor([[0], [0], [1], [0], [0], [0]])

    class Scene(dict):
        sensors = {name: SimpleNamespace(data=SimpleNamespace(found=value))
                   for name, value in (("head_floor", contact), ("feet_ground_contact", feet))}

    cmd = torch.zeros(6, 3)
    cmd[3, 0] = 1
    sim = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)), step_dt=0.02,
                          episode_length_buf=torch.tensor([50, 1, 1, 1, 51, 1]),
                          command_manager=SimpleNamespace(get_command=lambda _: cmd))
    values = sitstand.sitstand_start_balance(sim)
    assert values[0] == 4
    assert values[1] < 0
    assert values[2:].tolist() == [0, 0, 0, 0]


def test_v8_uses_original_start_distribution_and_timeout_in_evaluation():
    cfg = load_env_cfg(env.SITSTAND_TASK)
    sitstand.configure_sitstand_v8(cfg, False)
    base = load_env_cfg(env.SITSTAND_TASK)
    assert cfg.events["set_ground_state"] == base.events["set_ground_state"]
    assert cfg.episode_length_s == base.episode_length_s
    assert "start_balance" not in cfg.rewards
    assert "sustained_fall" not in cfg.terminations


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_v8_gpu_oversamples_pitch_for_standing_starts_only():
    duck = env.DuckEnv(num_envs=256, task=env.SITSTAND_TASK, device="cuda:0",
                       sitstand_reward_version=8, sitstand_training=True)
    try:
        obs, _ = duck.reset()
        data = duck.unwrapped.scene["robot"].data
        lean = data.projected_gravity_b[:, 0].asin().rad2deg()
        seated = obs[:, 48].bool()
        assert (lean[~seated] < -5.).float().mean() > 0.45
        assert (lean[seated] < -5.).float().mean() < 0.4
        assert lean.abs().max() < 8.01
        assert duck.episode_steps == 250
        _, _, reward, _, _ = duck.step(torch.zeros((256, 14), device=duck.device))
        assert torch.isfinite(reward).all()
    finally:
        duck.close()

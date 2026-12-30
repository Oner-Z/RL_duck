"""直线评测、轮滑航向辅助和行走训练对照。"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import compare_walking
from evaluate_motion import summarize_brake, summarize_forward
from rollers import TASK, RollerHeadingAssist


def test_forward_projection_excludes_reset_pose_and_later_attempts():
    # 第一只初始朝着世界 +y，第二只沿 +x 前进一米后摔倒，两只均横偏 0.5 米。
    positions = torch.tensor([[[4., 3.], [1., 2.]], [[4., 4.], [2., 2.5]],
                              [[4., 5.], [99., 99.]], [[3.5, 6.], [20., 20.]]])
    headings = torch.tensor([[math.pi / 2, 0.]] * 4)
    headings[-1, 0] += math.pi / 2
    terminated = torch.tensor([[False, False], [False, True], [False, False]])
    timeouts = terminated.clone()
    contacts = torch.tensor([[1, 1], [2, 0], [1, 0]])
    result = summarize_forward(positions, headings, contacts, terminated, timeouts,
                               torch.arange(6.).reshape(3, 2), .02)
    assert result["forward_m"] == pytest.approx(2.0)
    assert result["abs_lateral_m"] == pytest.approx(.5)
    assert result["abs_yaw_deg"] == pytest.approx(45.)
    assert result["first_trial_seconds"] == pytest.approx(.04)
    assert result["single_support_fraction"] == pytest.approx(.75)
    assert result["mean_reward"] == pytest.approx(2.5)
    assert result["completed"] == 1
    assert result["terminated_count"] == 1
    assert result["timeout_count"] == 0


def test_braking_requires_motion_and_no_reset_or_reverse_drift():
    pos = torch.zeros(16, 5, 2)
    pos[5:, :4, 0] = .2
    pos[12:, 1, 0] = .1  # 倒滑
    pos[12:, 2, 1] = .1  # 侧滑
    done = torch.zeros(15, 5, dtype=torch.bool)
    done[8, 3] = True
    brake = summarize_brake(pos, done, steps=5, dt=.1)
    assert brake["moving"] == 4
    assert brake["resets"] == 1
    assert brake["stopped"] == 1
    assert brake["stop_fraction"] == pytest.approx(.25)
    pos.zero_()
    brake = summarize_brake(pos, done, steps=5, dt=.1)
    assert brake["stop_fraction"] is None
    assert brake["mean_excursion_m"] is None


def test_roller_assist_wraps_heading_limits_bias_and_resets_independently():
    names = ["right_hip_pitch", "other", "left_hip_pitch"]
    command = torch.zeros(6, 3)
    command[:, 0] = torch.tensor([.3, .3, .3, -.5, 0., .3])
    command[-1, 2] = .2
    robot = SimpleNamespace(heading_w=torch.tensor([-math.pi + .01, 0., 0., 0., 0., 0.]))
    sim = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=robot)},
        episode_length_buf=torch.ones(6),
        action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(target_names=names)),
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    assist = RollerHeadingAssist(SimpleNamespace(task=TASK, unwrapped=sim))
    robot.heading_w[:] = torch.tensor([math.pi - .01, 1., -1., .5, .5, .5])
    actions = torch.zeros(6, 3)
    corrected = assist(actions)
    assert not actions.any()
    assert not corrected[:, 1].any()
    expected = torch.tensor([.016, -.1, .1, 0., 0., 0.])
    torch.testing.assert_close(corrected[:, 0], expected)
    torch.testing.assert_close(corrected[:, 2], expected)
    sim.episode_length_buf[1] = 0
    expected[1] = 0.
    torch.testing.assert_close(assist(actions)[:, 0], expected)
    with pytest.raises(ValueError, match="仅适用于平地轮滑"):
        RollerHeadingAssist(SimpleNamespace(task=compare_walking.TASK))


def test_walk_training_ignores_inherited_demo_command_and_rejects_mixed_logs(monkeypatch, tmp_path):
    monkeypatch.setenv("RL_DUCK_TASK", TASK)
    monkeypatch.setenv("RL_DUCK_FORCE_CMD", "lin_vel_x=-0.5")
    calls = []
    monkeypatch.setattr(compare_walking.subprocess, "run",
                        lambda cmd, env, check: calls.append((cmd, env.copy())))
    compare_walking.train(tmp_path, iterations=200, num_envs=512, seed=7)
    assert len(calls) == 3
    assert len({cmd[-1] for cmd, _ in calls}) == 3
    for _, env in calls:
        assert "RL_DUCK_FORCE_CMD" not in env
        assert env["RL_DUCK_TASK"] == compare_walking.TASK
        assert env["RL_DUCK_NUM_ENVS"] == "512"
        assert env["RL_DUCK_SEED"] == "7"
        assert env["RL_DUCK_MAX_ITERATIONS"] == "200"
    directory = compare_walking.run_dir(tmp_path, "ppo")
    directory.mkdir(exist_ok=True)
    (directory / "metrics.jsonl").touch()
    with pytest.raises(FileExistsError):
        compare_walking.train(tmp_path, 200, 512, 7)
    assert len(calls) == 3


def test_compare_rejects_different_training_rewards_before_evaluation(tmp_path, monkeypatch):
    for algo in ("reinforce", "a2c"):
        directory = compare_walking.run_dir(tmp_path, algo)
        directory.mkdir()
        settings = dict.fromkeys(compare_walking.COMMON, 1)
        settings.update(task=compare_walking.TASK, algo=algo, lam=.95, value_loss_coef=1.,
                        walking={"reward_weights": {"route_heading": .5 if algo == "a2c" else 0.}})
        torch.save({"training_settings": settings, "iteration": 1,
                    "optimizer": {"state": {0: {"step": 1}}}}, directory / "model_1.pt")
        (directory / "metrics.jsonl").write_text('{"iteration": 1, "reward": 0.5}\n')
    monkeypatch.setattr(compare_walking, "evaluate", lambda *a, **k: pytest.fail("不应评测"))
    with pytest.raises(ValueError, match="walking"):
        compare_walking.compare(tmp_path, iterations=1, eval_envs=2, eval_seed=42)
    assert not (tmp_path / "comparison.json").exists()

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

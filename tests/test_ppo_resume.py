"""用真实 Lightning/Adam 和小型 CPU 环境验证续训，避免依赖 GPU 长训练。"""
from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import train_v3_ppo as ppo
from model import ActorCritic
from rollout import align_curriculum


@pytest.mark.parametrize(("resume_version", "selected"), [
    (None, None), (4, None), (None, 5), (5, None), (None, 6), (6, None),
    (None, 7), (7, None), (7, 8), (8, None), (8, 8),
])
def test_sitstand_ppo_preserves_selected_reward_profile(
    tmp_path, monkeypatch, resume_version, selected,
):
    """比较交给仿真器的实际配置，避免新训练再次覆盖官方奖励与课程表。"""
    import env
    from mjlab.tasks.registry import load_env_cfg

    task = env.SITSTAND_TASK
    monkeypatch.setattr(ppo, "TASK", task)
    monkeypatch.setattr(ppo, "DuckEnv", partial(env.DuckEnv, task=task))
    monkeypatch.delenv("RL_DUCK_FORCE_CMD", raising=False)
    source = None
    if resume_version is not None:
        source = tmp_path / "model_1.pt"
        settings = {
            "task": task, "sitstand_reward_version": resume_version, "env_steps": 24,
            "num_steps_per_env": 24, "num_learning_epochs": 5, "num_mini_batches": 4,
            "gamma": 0.99, "lam": 0.95,
        }
        torch.save({"iteration": 1, "training_settings": settings}, source)

    class ConfigChecked(Exception):
        pass

    def check_config(cfg, **kwargs):
        if (selected or resume_version) in (7, 8):
            import sitstand

            recovery = (selected or resume_version) == 8
            assert ("start_balance" in cfg.rewards) == recovery
            assert isinstance(cfg.commands["twist"], sitstand.SitStandPhasesCfg)
            assert cfg.rewards["posture_composite"].params["phased"]
            for key in ("actor", "critic"):
                assert cfg.observations[key].terms["body_command"].func == sitstand.sitstand_reference_obs
        elif (selected or resume_version) == 6:
            assert "sustained_fall" in cfg.terminations
            assert "fall_end" in cfg.rewards
            assert "posture_height" not in cfg.rewards
            assert cfg.rewards["posture_composite"].func.__name__ == "sitstand_endpoint"
        elif (selected or resume_version) == 5:
            assert "head_floor" in cfg.rewards
            assert "joint_target_excess" in cfg.rewards
            assert "posture_composite" in cfg.rewards
            assert cfg.actions["joint_pos"].clip is not None
            assert cfg.curriculum == load_env_cfg(task).curriculum
        elif resume_version is None:
            official = load_env_cfg(task)
            assert cfg.rewards == official.rewards
            assert cfg.curriculum == official.curriculum
            assert cfg.commands["twist"] == official.commands["twist"]
            assert cfg.terminations == official.terminations
        else:
            assert "command_transition" in cfg.rewards
            assert "fall_end" in cfg.rewards
        raise ConfigChecked

    monkeypatch.setattr(env, "ManagerBasedRlEnv", check_config)
    with pytest.raises(ConfigChecked):
        ppo.run_training(
            run_name="sitstand", num_envs=4, max_iterations=2, num_steps_per_env=24,
            save_interval=1, device="cpu", checkpoint_dir=tmp_path, resume=source,
            sitstand_head_clear=selected == 5, sitstand_balanced=selected == 6,
            sitstand_phased=selected == 7, sitstand_recovery=selected == 8,
        )


@pytest.mark.parametrize("version", [None, 1, 5, 6])
def test_recovery_requires_phased_checkpoint(tmp_path, monkeypatch, version):
    import env

    monkeypatch.setattr(ppo, "TASK", env.SITSTAND_TASK)
    source = None
    if version is not None:
        source = tmp_path / "model_1.pt"
        settings = {
            "task": ppo.TASK, "sitstand_reward_version": version, "env_steps": 24,
            "num_steps_per_env": 24, "num_learning_epochs": 5, "num_mini_batches": 4,
            "gamma": 0.99, "lam": 0.95,
        }
        torch.save({"iteration": 1, "training_settings": settings}, source)
    with pytest.raises(ValueError, match="--resume 指定 v7 或 v8"):
        ppo.run_training(
            run_name="sitstand", num_envs=4, max_iterations=2, num_steps_per_env=24,
            save_interval=1, device="cpu", checkpoint_dir=tmp_path, resume=source,
            sitstand_recovery=True,
        )


class _CountingEnv:
    """记录 reset 时课程表的进度，提供连续观测和奖励。"""

    def __init__(self, num_envs, device, seed):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.task = ppo.TASK
        self.training_metadata = {}
        self.obs_dim, self.critic_obs_dim, self.action_dim = 3, 4, 2
        self.steps = 0
        self.reset_steps = None
        self.closed = False

    def set_curriculum_step(self, step):
        self.steps = step

    @property
    def unwrapped(self):
        return SimpleNamespace(common_step_counter=self.steps)

    def reset(self):
        self.reset_steps = self.steps
        return self.get_observations()

    def get_observations(self):
        obs = torch.arange(self.num_envs * 4, dtype=torch.float32).reshape(self.num_envs, 4)
        obs = obs / 10 + (self.steps % 3) * 0.1
        return obs[:, :3], obs

    def step(self, actions):
        self.steps += 1
        actor, critic = self.get_observations()
        rewards = 1.0 - 0.01 * actions.square().mean(dim=-1)
        return actor, critic, rewards, torch.zeros(self.num_envs, dtype=torch.bool), {}

    def close(self):
        self.closed = True


def test_rollout_logs_completed_rolls_separately_from_curriculum_recoveries():
    """只统计结束的回合，忽略中途成功快照，并把整段统计传到每个 minibatch。"""
    class RouladeEnv(_CountingEnv):
        def step(self, actions):
            actor, critic, rewards, _, _ = super().step(actions)
            done = torch.tensor([self.steps == 1, self.steps == 1, self.steps == 3])
            outcome = {
                "from_standing": torch.tensor([True, False, True]),
                "success": torch.tensor([False, False, True]),
                "recovery_success": torch.tensor([False, True, True]),
                "head_contact": torch.tensor([False, True, True]),
                "max_angle_deg": torch.tensor([45., 360., 360.]),
                "reward_clipped": torch.tensor([True, False, False]),
                "invalid_state": torch.tensor([True, False, False]),
            }
            return actor, critic, rewards, done, {"roulade": outcome}

    env = RouladeEnv(num_envs=3, device="cpu", seed=1)
    policy = ActorCritic(obs_dim=3, critic_obs_dim=4, action_dim=2,
                         actor_hidden_dims=(8,), critic_hidden_dims=(8,))
    dataset = ppo.DuckRolloutDataset(env, policy, 3, 0.99, 0.95, 2, 1)
    rollout = dataset.sample_rollout()
    expected = {
        "roulade/standing_episodes": 2., "roulade/recovery_episodes": 1.,
        "roulade/standing_success_rate": 0.5, "roulade/head_contact_rate": 0.5,
        "roulade/mean_max_angle_deg": 202.5, "roulade/recovery_success_rate": 1.,
        "roulade/reward_clipped_rate": pytest.approx(1 / 3),
        "roulade/invalid_state_rate": pytest.approx(1 / 3),
    }
    assert rollout["episode_metrics"] == expected
    batches = list(dataset.iter_mini_batches(rollout))
    assert len(batches) == 2
    assert all(batch["episode_metrics"] == expected for batch in batches)


def test_rollout_without_completed_episodes_omits_success_rates():
    """没有完整回合时记录样本数为零，不伪造零成功率。"""
    class RouladeEnv(_CountingEnv):
        def step(self, actions):
            actor, critic, rewards, done, _ = super().step(actions)
            outcome = {
                "from_standing": torch.ones(self.num_envs, dtype=torch.bool),
                "success": torch.zeros(self.num_envs, dtype=torch.bool),
                "recovery_success": torch.zeros(self.num_envs, dtype=torch.bool),
                "head_contact": torch.zeros(self.num_envs, dtype=torch.bool),
                "max_angle_deg": torch.zeros(self.num_envs),
            }
            return actor, critic, rewards, done, {"roulade": outcome}

    env = RouladeEnv(num_envs=3, device="cpu", seed=1)
    policy = ActorCritic(obs_dim=3, critic_obs_dim=4, action_dim=2,
                         actor_hidden_dims=(8,), critic_hidden_dims=(8,))
    dataset = ppo.DuckRolloutDataset(env, policy, 3, 0.99, 0.95, 1, 1)
    assert dataset.sample_rollout()["episode_metrics"] == {
        "roulade/standing_episodes": 0., "roulade/recovery_episodes": 0.,
    }


@pytest.mark.parametrize("saved_env_steps", [None, 12345])
def test_resume_restores_training_state_and_counts_only_remaining_iterations(
    tmp_path, monkeypatch, saved_env_steps,
):
    """从 2000 接到 2002：首次更新前状态完整，课程表和日志都连续。"""
    monkeypatch.setattr(ppo, "TASK", "Mjlab-Velocity-Flat-MicroDuck")
    small_model = partial(ActorCritic, actor_hidden_dims=(8,), critic_hidden_dims=(8,))
    torch.manual_seed(7)
    policy = small_model(obs_dim=3, critic_obs_dim=4, action_dim=2)
    policy.update_actor_normalizer(torch.randn(12, 3))
    policy.update_critic_normalizer(torch.randn(12, 4))
    # 模拟旧版在 2000 轮中实际采了 3999 段 rollout，不能按 2000 × 24 回退课程表。
    original_count = 3999 * 24 * 4
    policy.actor_count.fill_(original_count)
    policy.critic_count.fill_(original_count)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.00017)
    sum(param.square().sum() for param in policy.parameters()).backward()
    optimizer.step()
    source = tmp_path / "original" / "model_2000.pt"
    settings = {
        "task": ppo.TASK,
        "num_envs": 4,
        "num_steps_per_env": 24,
        "gamma": 0.99,
        "lam": 0.95,
        "num_learning_epochs": 2,
        "num_mini_batches": 2,
    }
    if saved_env_steps is not None:
        settings["env_steps"] = saved_env_steps
    ppo.save_checkpoint(source, policy, optimizer, 2000, settings)
    saved = torch.load(source, weights_only=False)
    source_bytes = source.read_bytes()
    environments = []
    wandb_steps = []
    inspected = []

    def make_env(**kwargs):
        env = _CountingEnv(**kwargs)
        environments.append(env)
        return env

    def inspect_restored_state(module):
        for name, value in module.model.state_dict().items():
            torch.testing.assert_close(value, saved["actor_critic"][name], rtol=0, atol=0)
        restored_optimizer = module.optimizer.state_dict()
        assert restored_optimizer["param_groups"] == saved["optimizer"]["param_groups"]
        for key, state in saved["optimizer"]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(restored_optimizer["state"][key][name], value, rtol=0, atol=0)
        assert module.latest_lr == pytest.approx(0.00017)
        inspected.append(True)

    monkeypatch.setattr(ppo, "ActorCritic", small_model)
    monkeypatch.setattr(ppo, "DuckEnv", make_env)
    monkeypatch.setattr(ppo, "task_symmetry_cfg", lambda _task: None)
    monkeypatch.setattr(ppo.DuckLightningPPO, "on_fit_start", inspect_restored_state)
    monkeypatch.setattr(ppo.wandb, "init", lambda **_kwargs: SimpleNamespace(finish=lambda: None))
    monkeypatch.setattr(ppo.wandb, "log", lambda _metrics, step: wandb_steps.append(step))
    output = tmp_path / "continued"
    final_path = ppo.run_training(
        run_name="resume-test", num_envs=4, max_iterations=2002,
        num_steps_per_env=24, save_interval=200, device="cpu",
        checkpoint_dir=output, resume=source,
    )

    assert inspected == [True]
    assert final_path == output / "model_2002.pt"
    assert sorted(p.name for p in output.glob("*.pt")) == ["model_2002.pt"]
    assert source.read_bytes() == source_bytes
    assert wandb_steps == [2001, 2002]
    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [record["iteration"] for record in records] == [2001, 2002]
    env = environments[0]
    initial_steps = saved_env_steps if saved_env_steps is not None else 3999 * 24
    assert env.reset_steps == initial_steps
    assert env.steps == initial_steps + 48
    assert env.closed
    final = torch.load(final_path, weights_only=False)
    assert final["iteration"] == 2002
    assert final["training_settings"]["resume_from"] == str(source)
    assert final["training_settings"]["max_iterations"] == 2002
    assert final["training_settings"]["env_steps"] == initial_steps + 48
    evaluation_env = _CountingEnv(num_envs=4, device="cpu", seed=1)
    assert align_curriculum(evaluation_env, 2002, final["training_settings"]) == initial_steps + 48
    assert evaluation_env.steps == initial_steps + 48
    assert final["training_settings"]["num_learning_epochs"] == 2
    assert final["training_settings"]["num_mini_batches"] == 2
    assert final["actor_critic"]["actor_count"].item() == original_count + 2 * 24 * 4
    # checkpoint 中 Adam 原本做过 1 步；本次 2 轮 × 2 epoch × 2 minibatch。
    assert {state["step"].item() for state in final["optimizer"]["state"].values()} == {9}
    assert any(
        not torch.equal(value, final["actor_critic"][name])
        for name, value in saved["actor_critic"].items() if name.startswith("actor.")
    )


@pytest.mark.parametrize(
    ("iteration", "overrides", "message"),
    [
        (2000, {}, "目标总迭代数"),
        (0, {}, "正迭代数"),
        (1000, {"task": "Mjlab-Spin-Flat-MicroDuck"}, "续训任务不匹配"),
        (1000, {"num_steps_per_env": 48}, "num_steps_per_env"),
        (1000, {"num_mini_batches": None}, "仅支持"),
    ],
)
def test_invalid_resume_is_rejected_before_creating_environment(
    tmp_path, monkeypatch, iteration, overrides, message,
):
    monkeypatch.setattr(ppo, "TASK", "Mjlab-Velocity-Flat-MicroDuck")
    settings = {
        "task": ppo.TASK, "num_steps_per_env": 24,
        "num_learning_epochs": 5, "num_mini_batches": 4,
    }
    settings.update(overrides)
    settings = {key: value for key, value in settings.items() if value is not None}
    source = tmp_path / "model.pt"
    torch.save({"iteration": iteration, "training_settings": settings}, source)

    def unexpected_env(**_kwargs):
        pytest.fail("无效的续训参数应当在创建仿真环境前报错")

    monkeypatch.setattr(ppo, "DuckEnv", unexpected_env)
    with pytest.raises(ValueError, match=message):
        ppo.run_training(
            run_name="invalid", num_envs=4, max_iterations=2000,
            num_steps_per_env=24, save_interval=200, device="cpu",
            checkpoint_dir=tmp_path / "continued", resume=source,
        )


@pytest.mark.parametrize("algo", ["reinforce", "a2c", "ppo"])
def test_walking_budget_and_post_update_checkpoint(tmp_path, monkeypatch, algo):
    """相同环境交互数，整批算法每轮一步，PPO 每轮 5×4 步。"""
    import importlib

    import compare_walking as comparison

    trainer = importlib.import_module(comparison.TRAINERS[algo].removesuffix(".py"))
    env = _CountingEnv(num_envs=4, device="cpu", seed=1)
    env.task = comparison.TASK
    monkeypatch.setattr(trainer, "DuckEnv", lambda **kwargs: env)
    monkeypatch.setattr(trainer, "ActorCritic",
                        partial(ActorCritic, actor_hidden_dims=(8,), critic_hidden_dims=(8,)))
    monkeypatch.setattr(trainer.wandb, "init", lambda **kwargs: SimpleNamespace(finish=lambda: None))
    monkeypatch.setattr(trainer.wandb, "log", lambda *args, **kwargs: None)
    output = trainer.run_training(
        run_name=algo, num_envs=4, max_iterations=3, num_steps_per_env=4,
        save_interval=2, device="cpu", checkpoint_dir=tmp_path,
    )
    assert env.closed
    assert env.steps == 12
    assert output == tmp_path / "model_3.pt"
    for iteration in (2, 3):
        data = torch.load(tmp_path / f"model_{iteration}.pt", weights_only=True)
        common, updates = comparison.check_budget(data, algo, iteration)
        assert updates == iteration * (20 if algo == "ppo" else 1)
        assert common["env_steps"] == iteration * 4
        assert data["actor_critic"]["actor_count"].item() == iteration * 16
        assert common["gamma"] == pytest.approx(.99)
        assert common["entropy_coef"] == pytest.approx(.01)
        assert common["learning_rate"] == pytest.approx(.001)
        data["training_settings"]["env_steps"] += 4
        with pytest.raises(ValueError, match="采样步数"):
            comparison.check_budget(data, algo, iteration)

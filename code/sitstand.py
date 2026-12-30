"""坐站任务。v1 为官方配置，v5 在官方姿态目标上约束头部触地和动作越界。"""
from __future__ import annotations

import math

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab_microduck.tasks import mdp as microduck_mdp

SITSTAND_TASK = "Mjlab-SitStand-Flat-MicroDuck"


def sitstand_head_contact(env):
    found = env.scene.sensors["head_floor"].data.found
    return (found.flatten(1) > 0).any(1)


def sitstand_excess(env):
    # 坐站任务使用单位缩放和默认关节角偏置。对截断前的越界量保留惩罚。
    term = env.action_manager.get_term("joint_pos")
    requested = env.action_manager.action + term.offset
    return (requested - term._processed_actions).abs().sum(-1)


def sitstand_balanced(env):
    robot = env.scene["robot"].data
    z = robot.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    upright = 1 - 2 * robot.root_link_quat_w[:, 1:3].square().sum(1)
    feet = env.scene.sensors["feet_ground_contact"].data.found.flatten(1)
    standing = env.command_manager.get_command("twist")[:, 0] < 0.5
    supported = (feet[:, :2] > 0).all(1) & ~sitstand_head_contact(env)
    ready = standing & supported & (upright > math.cos(math.radians(20)))
    return ready.float() * torch.exp(-((z - 0.115) / 0.015).square())


def add_head_sensor(cfg):
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    cfg.scene.sensors += (ContactSensorCfg(
        name="head_floor",
        primary=ContactMatch(mode="body", pattern="jaw_soft", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="none", num_slots=1,
    ),)


def _configure_contact_and_limits(cfg):
    add_head_sensor(cfg)
    # 初始化 clip 缓冲区，模型建好后按实际执行器顺序写入关节限位。
    cfg.actions["joint_pos"].clip = {".*": (-math.pi, math.pi)}
    cfg.rewards["head_floor"] = RewardTermCfg(func=sitstand_head_contact, weight=-5.0)
    cfg.rewards["joint_target_excess"] = RewardTermCfg(func=sitstand_excess, weight=-1.5)


def head_clear_reward(env, reward_func, **params):
    """触地的每一帧撤掉正分，保留负分。离地后立刻恢复正常计分。"""
    score = reward_func(env, **params)
    return torch.where(sitstand_head_contact(env), score.clamp_max(0), score)


def configure_sitstand_v5(cfg):
    """保留官方双向指令、两秒渐变、速度惩罚和课程表，不靠重置掩盖顶地。"""
    _configure_contact_and_limits(cfg)
    cfg.rewards["head_pose_tracking"].weight = 1.5
    # 官方若干正权重项本身返回负代价，不用权重符号判断是否为奖励。
    for name in ("posture_pose_legs", "head_pose_tracking", "posture_height",
                 "posture_height_sharp", "rise_bootstrap", "posture_stillness",
                 "posture_composite", "upright_linear", "upright_while_tall"):
        term = cfg.rewards[name]
        term.params = {**term.params, "reward_func": term.func}
        term.func = head_clear_reward


def configure_sitstand(cfg):
    _configure_contact_and_limits(cfg)
    cfg.rewards["balanced_stand"] = RewardTermCfg(func=sitstand_balanced, weight=3.0)
    cfg.rewards["head_pose_tracking"].weight = 1.5
    cfg.rewards["upright_linear"].weight = 4.0


def sitstand_cos_tilt(env):
    return 1 - 2 * env.scene["robot"].data.root_link_quat_w[:, 1:3].square().sum(1)


def sitstand_gated_reward(env, reward_func, **params):
    # 30° 以内完整计分，60° 以外不再奖励躺着伸腿或跟踪头部指令。
    score = reward_func(env, **params)
    gate = ((sitstand_cos_tilt(env) - 0.5) / (math.cos(math.pi / 6) - 0.5)).clamp(0, 1)
    return score.minimum(torch.zeros_like(score)) + score.relu() * gate


def sitstand_fallen(env):
    return sitstand_cos_tilt(env) < 0.5


def sitstand_persistent_fall(env):
    if not hasattr(env, "_tilted_steps"):
        env._tilted_steps = torch.zeros_like(env.episode_length_buf)
    count = env._tilted_steps
    count.masked_fill_(env.episode_length_buf <= 1, 0)
    count.add_(1).masked_fill_(~sitstand_fallen(env), 0)
    return count >= 10


class SitStandPractice(microduck_mdp.SitStandCommand):
    def compute(self, dt):
        super().compute(dt)
        env = self._env_ref
        if env.common_step_counter < 250 * 24:
            # 只在出生时采集姿势，跌倒不能改变目标。
            fresh = env.episode_length_buf == 0
            self.vel_command_b[:, 0] = torch.where(
                fresh, (self._alpha_from_height() > 0.5).float(), self.vel_command_b[:, 0])
            self.time_left.fill_(0.5)


class SitStandPracticeCfg(microduck_mdp.SitStandCommandCfg):
    def build(self, env):
        return SitStandPractice(self, env)


def configure_sitstand_v3(cfg, training):
    for name in ("posture_pose_legs", "head_pose_tracking", "posture_height",
                 "posture_height_sharp", "rise_bootstrap", "posture_stillness",
                 "posture_composite", "upright_linear", "upright_while_tall"):
        term = cfg.rewards[name]
        term.params = {**term.params, "reward_func": term.func}
        term.func = sitstand_gated_reward
    cfg.rewards["fallen"] = RewardTermCfg(func=sitstand_fallen, weight=-10.0)
    if training:
        cfg.terminations["sustained_fall"] = TerminationTermCfg(
            func=sitstand_persistent_fall, time_out=False)
        cfg.commands["twist"] = SitStandPracticeCfg(**vars(cfg.commands["twist"]))
        # 先学转换，再逐步恢复横向推力。
        for stage in cfg.curriculum["push_magnitude"].params["push_stages"][1:]:
            stage["step"] += 250 * 24


class SitStandTransitions(microduck_mdp.SitStandCommand):
    """每回合从反向目标开始，第二阶段起每四秒切换一次。"""

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids, 0] = 1 - self.vel_command_b[env_ids, 0]

    def compute(self, dt):
        super().compute(dt)
        # reset 后经过 sim.forward 才能读到真实出生高度。
        fresh = self._env_ref.episode_length_buf == 0
        self.vel_command_b[:, 0] = torch.where(
            fresh, (self._alpha_from_height() < 0.5).float(), self.vel_command_b[:, 0])


class SitStandTransitionsCfg(microduck_mdp.SitStandCommandCfg):
    def build(self, env):
        return SitStandTransitions(self, env)


def sitstand_single_transition_timeout(env):
    return (env.common_step_counter < 500 * 24) & (env.episode_length_buf >= 200)


def sitstand_fall_end(env):
    # 提前跌倒不能成为逃避后续指令误差的低成本选择。
    return env.termination_manager.get_term("sustained_fall").float() / env.step_dt


def sitstand_transition_reward(env, sit_overrides, joint_indices, sit_z, stand_z):
    """直接比较实际姿势与指令终点。切换指令或重置时不跨目标计算进度。"""
    robot = env.scene["robot"]
    sit = env.command_manager.get_command("twist")[:, 0] > 0.5
    z = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    height_error = (z - torch.where(sit, sit_z, stand_z)).abs()
    home = microduck_mdp._servo_default_joint_pos(env, robot)
    seated = home.clone()
    for idx, value in sit_overrides.items():
        seated[:, idx] = value
    target = torch.where(sit[:, None], seated, home)
    joints = microduck_mdp._servo_joint_pos(env, robot)
    leg_error = (joints - target)[:, joint_indices].square().mean(1).sqrt()
    # 高度以完整行程归一化，腿部以两套关键姿势之间的关节 RMS 归一化。
    span = (seated - home)[:, joint_indices].square().mean(1).sqrt().clamp_min(1e-6)
    dz = height_error / (stand_z - sit_z)
    pose_error = leg_error / span
    cosine = sitstand_cos_tilt(env)
    distance = (0.6 * dz + 0.4 * pose_error + 0.8 * (1 - cosine)).clamp(0, 2)
    if not hasattr(env, "_sitstand_previous"):
        env._sitstand_previous = (sit, distance, torch.zeros_like(env.episode_length_buf))
    prev_sit, prev_dist, age = env._sitstand_previous
    fresh = (env.episode_length_buf <= 1) | (prev_sit != sit)
    age = torch.where(fresh, 0, age + 1)
    progress = torch.where(fresh, 0., prev_dist - distance)
    env._sitstand_previous = (sit, distance.detach(), age)

    feet = env.scene.sensors["feet_ground_contact"].data.found.flatten(1)
    supported = sit | (feet[:, :2] > 0).all(1)
    reached = ((height_error <= 0.015) & (leg_error <= 0.35)
               & (cosine >= math.cos(math.radians(20))) & supported & ~sitstand_head_contact(env))
    speed = robot.data.root_link_lin_vel_w.norm(dim=1)
    hold = reached.float() * torch.exp(-(speed / 0.06).square())
    # 两秒过渡期后，仍偏离指令的程度决定额外扣分。
    late = (age * env.step_dt >= 2.) & ~reached
    gate = ((cosine - 0.5) / 0.366).clamp(0, 1)
    match = 3.0 * torch.exp(-2 * pose_error.square()) + 3.0 * torch.exp(-3 * dz.square())
    score = gate * match + 5.0 * hold - 3.0 * dz - 2.0 * late.float() * distance
    # mjlab 将每步奖励乘以 dt，进度项按单位时间的距离变化计算。
    return score + 2.0 * torch.where(cosine < 0.5, progress.clamp_max(0), progress) / env.step_dt


def configure_sitstand_v4(cfg, training):
    params = cfg.rewards["posture_composite"].params
    for name in ("posture_pose_legs", "posture_pose_l1", "posture_height",
                 "posture_height_sharp", "posture_height_l1", "rise_bootstrap",
                 "posture_stillness", "posture_composite", "balanced_stand"):
        del cfg.rewards[name]
    cfg.rewards["command_transition"] = RewardTermCfg(
        func=sitstand_transition_reward, weight=1.0,
        params={k: params[k] for k in ("sit_overrides", "joint_indices", "sit_z", "stand_z")})
    cfg.rewards["upright_linear"].weight = 1.0
    cfg.rewards["head_pose_tracking"].weight = 0.5
    tall = cfg.rewards["upright_while_tall"]
    tall.weight = 0.5
    tall.func = sitstand_tall_on_stand
    # 探索初期保留轻微平滑约束，随后再收紧。
    for name, stages in {
        "action_rate_weight": [(0, -0.025), (750, -0.1), (1500, -0.3), (2250, -0.6)],
        "descent_speed_weight": [(0, 1.), (750, 4.), (1500, 10.), (2250, 16.)],
        "torque_rate_weight": [(0, 0.), (1500, -0.0005), (2250, -0.001)],
    }.items():
        term = cfg.curriculum[name].params
        cfg.rewards[term["reward_name"]].weight = stages[0][1]
        term["weight_stages"] = [{"step": i * 24, "weight": w} for i, w in stages]
    if training:
        cfg.commands["twist"] = SitStandTransitionsCfg(**vars(cfg.commands["twist"]))
        cfg.commands["twist"].resampling_time_range = (4., 4.)
        cfg.rewards["fall_end"] = RewardTermCfg(func=sitstand_fall_end, weight=-5.0)
        cfg.terminations["single_transition"] = TerminationTermCfg(
            func=sitstand_single_transition_timeout, time_out=True)


def sitstand_tall_on_stand(env, **params):
    stand = env.command_manager.get_command("twist")[:, 0] < 0.5
    return stand.float() * sitstand_gated_reward(env, **params)

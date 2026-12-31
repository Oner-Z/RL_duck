"""坐站任务。v5 约束触地，v6 强调终点支撑，v7 分阶段过渡，v8 加强后仰回正。"""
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


class SitStandCycles(microduck_mdp.SitStandCommand):
    """先保持出生姿态，再交替练习两种转换。只在训练时使用。"""

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids, 0] = 1.0 - self.vel_command_b[env_ids, 0]

    def compute(self, dt):
        super().compute(dt)
        # reset 事件发生后才能读到实际高度。只对本次重置的环境设置首条指令。
        fresh = self._env_ref.episode_length_buf == 0
        flag = self.vel_command_b[:, 0]
        flag.copy_(torch.where(fresh, (self._alpha_from_height() > 0.5).float(), flag))
        # 首段 1–2 秒，以后 2.5–5 秒。不同副本错峰切换，避免整批只采到静止。
        self.time_left.copy_(torch.where(fresh, 0.4 * self.time_left, self.time_left))


class SitStandCyclesCfg(microduck_mdp.SitStandCommandCfg):
    def build(self, env):
        return SitStandCycles(self, env)


def sitstand_endpoint_score(sit, dz, leg_mse, knee_mse, head_mse, cosine,
                            two_feet, contact, speed_sq, angular_sq):
    """v6 每秒姿态分。所有正项都要求头离地，倾斜 20°–60° 逐步撤分。"""
    tilt = (1.0 - cosine).clamp_min(0.0)
    upright = ((cosine - 0.5) / (math.cos(math.radians(20)) - 0.5)).clamp(0, 1)
    gate = upright * (~contact).float()
    # 比较真实指令终点，防止切换后沿用旧目标。单独衡量膝盖，避免折叠不足。
    height = torch.exp(-(dz / 0.027).square())
    legs = torch.exp(-leg_mse / 0.30**2)
    knee = torch.exp(-knee_mse / 0.60**2)
    head = torch.exp(-head_mse / 0.40**2)
    vertical = torch.exp(-tilt / 0.055)
    tracking = 2.5 * height + 2.0 * legs + 1.5 * knee + 1.5 * vertical + head
    # 坐姿可由躯干支撑。站姿只有双脚接地、到位且稳定才能拿到保持分。
    supported = sit | two_feet
    reached = supported & (dz.abs() <= 0.015) & (leg_mse <= 0.35**2) & (
        cosine >= math.cos(math.radians(20)))
    quiet = torch.exp(-speed_sq / 0.075**2 - angular_sq / 1.2**2)
    quality = height * legs * vertical * (0.65 + 0.35 * head)
    hold = reached.float() * (2.0 + 3.0 * quiet) * quality
    # 未到达时仍有稠密反馈。水平躺倒时，即使腿部和高度恰好匹配也只扣分。
    cost = 2.5 * dz.abs() / 0.055 + 1.5 * leg_mse.sqrt() + 4.0 * tilt
    return gate * (tracking + hold) - cost


def sitstand_endpoint(env, sit_overrides, joint_indices, sit_z, stand_z, phased=False):
    robot = env.scene["robot"]
    data = robot.data
    sit = env.command_manager.get_command("twist")[:, 0] > 0.5
    z = data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    dz = z - torch.where(sit, sit_z, stand_z)
    home = microduck_mdp._servo_default_joint_pos(env, robot)
    seated = home.clone()
    for i, angle in sit_overrides.items():
        seated[:, i] = angle
    joints = microduck_mdp._servo_joint_pos(env, robot)
    err = (joints - torch.where(sit[:, None], seated, home)).square()
    head = joints[:, 5:9] - home[:, 5:9] - env.command_manager.get_command("head_pose")
    feet = env.scene.sensors["feet_ground_contact"].data.found.flatten(1)
    score = sitstand_endpoint_score(
        sit, dz, err[:, joint_indices].mean(1), err[:, [3, 12]].mean(1),
        head.square().mean(1), sitstand_cos_tilt(env), (feet[:, :2] > 0).all(1),
        sitstand_head_contact(env), data.root_link_lin_vel_w.square().sum(1),
        data.root_link_ang_vel_w.square().sum(1),
    )
    if not phased:
        return score
    # 先屈髋移重心，再伸膝。坐下时先屈膝后降低躯干。只比较实际运动。
    age = env.command_manager.get_term("twist").age
    progress = torch.where(sit, (age - 5) / 25, (age - 12) / 18).clamp(0, 1)
    blend = torch.where(sit, progress, 1 - progress)
    desired_z = stand_z + blend * (sit_z - stand_z)
    knee = (joints[:, 3] - joints[:, 12]) * 0.5
    knee_goal = seated[:, 3] * blend + home[:, 3] * (1 - blend)
    tilt = (1 - sitstand_cos_tilt(env)).clamp_min(0)
    balance = torch.exp(-tilt / 0.045)
    tracking = torch.exp(-((z - desired_z) / 0.025).square() - ((knee - knee_goal) / 0.55).square())
    moving = balance * (4 + 5 * tracking) * (~sitstand_head_contact(env)).float() - 5 * tilt
    return torch.where(age < 30, moving, score)


def configure_sitstand_v6(cfg, training):
    """用单一的指令终点分替代可独立累加的姿态奖励，保留物理代价。"""
    _configure_contact_and_limits(cfg)
    params = cfg.rewards["posture_composite"].params
    for name in ("posture_pose_legs", "posture_pose_l1", "head_pose_tracking",
                 "posture_height", "posture_height_sharp", "posture_height_l1",
                 "rise_bootstrap", "posture_stillness", "upright_linear", "upright_while_tall"):
        del cfg.rewards[name]
    cfg.rewards["posture_composite"] = RewardTermCfg(
        func=sitstand_endpoint, weight=1.0,
        params={k: params[k] for k in ("sit_overrides", "joint_indices", "sit_z", "stand_z")})
    # 过渡初期允许重心转移，后期再抑制上下冲击。
    for name, stages in {
        "descent_speed_weight": [(0, 2.), (750, 6.), (1500, 12.), (2250, 18.)],
        "rise_speed_weight": [(0, 0.), (1500, 3.), (2250, 6.)],
    }.items():
        term = cfg.curriculum[name].params
        cfg.rewards[term["reward_name"]].weight = stages[0][1]
        term["weight_stages"] = [{"step": i * 24, "weight": w} for i, w in stages]
    if training:
        cfg.commands["twist"] = SitStandCyclesCfg(**vars(cfg.commands["twist"]))
        cfg.commands["twist"].resampling_time_range = (2.5, 5.0)
        cfg.terminations["sustained_fall"] = TerminationTermCfg(
            func=sitstand_persistent_fall, time_out=False)
        cfg.rewards["fall_end"] = RewardTermCfg(func=sitstand_fall_end, weight=-3.0)


@torch.no_grad()
def init_sitstand_keyframes(policy, env):
    """用两个关节目标初始化一条可训练通道。推理仍然只调用原来的 MLP。"""
    robot = env.scene["robot"]
    home = microduck_mdp._servo_default_joint_pos(env, robot)[0]
    params = env.reward_manager.get_term_cfg("posture_composite").params
    delta = torch.zeros_like(home)
    for idx, value in params["sit_overrides"].items():
        delta[idx] = value - home[idx]
    # 第 49 维是原始坐姿标志。按均衡命令分布初始化，随后仍更新归一化。
    policy.actor_mean[48] = 0.5
    policy.actor_var[48] = 0.25
    policy.actor_count.fill_(env.num_envs * 24)
    first, second, third, output = policy.actor[::2]
    for layer in (first, second, third):
        layer.weight[0].zero_()
        layer.bias[0].zero_()
    first.weight[0, 48] = 0.5 + policy.normalizer_epsilon
    first.bias[0] = 0.5
    second.weight[0, 0] = third.weight[0, 0] = 1.0
    output.weight.mul_(0.05)
    output.bias.zero_()
    output.weight[:, 0].copy_(delta)


# 以 50 Hz 计的控制步、左髋俯仰、膝、踝、颈和头俯仰目标（rad）。
# MuJoCo 平地姿态搜索的初值，仅作网络输入与初始化，动作仍由网络输出。
_RISE = (
    (0, -0.62, 0.76, 0.06, 0.15, 0.50),
    (5, -1.29, 1.49, 0.18, 0.08, 0.35),
    (10, 0.38, 1.04, 0.75, 0.52, 0.25),
    (15, -0.30, 0.18, 0.25, 0.55, 0.23),
    (20, -0.47, -0.09, 0.36, 0.40, 0.35),
    (30, -0.42, -0.10, 0.38, 0.37, 0.33),
)
_DESCEND = (
    (0, -0.435, -0.096, 0.364, 0.362, 0.271),
    (5, -0.246, 0.144, 0.764, 0.423, 0.366),
    (10, -0.38, 0.46, 1.03, 0.36, 0.572),
    (15, -0.30, 1.22, 0.90, 0.158, 0.452),
    (22, -0.36, 1.27, -0.10, 0.303, 0.312),
    (30, -0.40, 1.30, 0.02, 0.33, 0.33),
)


def sitstand_reference(knots):
    """插值为 31 个采样点，髋侧摆随屈膝逐步收回。"""
    rows = []
    for left, right in zip(knots[:-1], knots[1:], strict=True):
        for t in range(left[0], right[0]):
            ratio = (t - left[0]) / (right[0] - left[0])
            rows.append([a + ratio * (b - a) for a, b in zip(left[1:], right[1:], strict=True)])
    rows.append(knots[-1][1:])
    values = torch.tensor(rows)
    roll = -0.087 + 0.055 * (values[:, 1:2] / 1.35).clamp(0, 1)
    return torch.cat([roll, values], dim=1)


class SitStandPhases(SitStandCycles):
    """只依赖已知指令、切换时刻和初始姿态。每个环境独立记录相位。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.age = torch.full((env.num_envs,), 30, device=env.device, dtype=torch.long)
        self.last_sit = torch.zeros_like(self.age, dtype=torch.bool)
        home = microduck_mdp._servo_default_joint_pos(env, env.scene["robot"])[0, 1:7]
        refs = torch.stack([sitstand_reference(_RISE), sitstand_reference(_DESCEND)])
        self.references = refs.to(env.device) - home

    def compute(self, dt):
        super().compute(dt)
        fresh = self._env_ref.episode_length_buf == 0
        sit = self.vel_command_b[:, 0] > 0.5
        self.age.add_(1).clamp_max_(30)
        self.age.masked_fill_(self.last_sit != sit, 0)
        self.age.masked_fill_(fresh, 30)
        self.last_sit.copy_(sit)

    def reference(self):
        return self.references[self.last_sit.long(), self.age]

    def override(self, flag):
        # 手动切换发生在物理步之间，不能额外推进仿真或传感器延迟。
        self.age.masked_fill_(self.last_sit != flag, 0)
        self.last_sit.copy_(flag)
        self.vel_command_b[:, 0].copy_(flag)


class SitStandPhasesCfg(microduck_mdp.SitStandCommandCfg):
    def build(self, env):
        return SitStandPhases(self, env)


def sitstand_reference_obs(env):
    return env.command_manager.get_term("twist").reference()


def override_sitstand_command(obs, cmd, flag):
    obs = obs.clone()
    if isinstance(cmd, SitStandPhases):
        cmd.override(flag)
        obs[:, -6:] = cmd.reference()
    else:
        cmd.vel_command_b[:, 0].copy_(flag)
    obs[:, 48:51] = cmd.command
    return obs


def configure_sitstand_v7(cfg, training):
    configure_sitstand_v6(cfg, training)
    cfg.commands["twist"] = SitStandPhasesCfg(**vars(cfg.commands["twist"]))
    for group in ("actor", "critic"):
        term = cfg.observations[group].terms["body_command"]
        term.func = sitstand_reference_obs
        term.params = {}
    cfg.rewards["posture_composite"].params["phased"] = True


@torch.no_grad()
def init_sitstand_phases(policy, num_envs):
    """六个原来补零的观测槽传入参考关节角，训练后所有层都可偏离参考。"""
    first, second, third, output = policy.actor[::2]
    eye = torch.eye(6, device=first.weight.device)
    for layer in (first, second, third):
        layer.weight[:6].zero_()
        layer.bias[:6].zero_()
    # 正偏移使 ELU 在这些参考点上保持线性。最后一层抵消偏移。
    first.weight[:6, -6:] = eye * (1 + policy.normalizer_epsilon)
    first.bias[:6].fill_(1.0)
    second.weight[:6, :6] = third.weight[:6, :6] = eye
    output.weight.mul_(0.03)
    output.weight[:, :6].zero_()
    output.weight[1:7, :6] = eye
    output.weight[10:14, :4] = -eye[:4, :4]
    output.bias.copy_(-output.weight[:, :6].sum(1))
    policy.actor_count.fill_(24 * num_envs)


def sitstand_practice_starts(env, env_ids, **params):
    """只在训练时多采样原始 ±8° 范围内的后仰站姿，不改坐姿和其他环境。"""
    from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_from_euler_xyz

    microduck_mdp.set_random_ground_state(env, env_ids, **params)
    if env_ids is None or len(env_ids) == 0:
        return
    qpos = env.sim.data.qpos
    # 与 set_random_ground_state 的站姿高度范围相同。
    standing = qpos[env_ids, 2] >= params["standing_z_min"]
    chosen = env_ids[standing & (torch.rand(len(env_ids), device=env.device) < 0.5)]
    roll, pitch, yaw = euler_xyz_from_quat(qpos[chosen, 3:7])
    pitch.uniform_(-math.radians(8), -math.radians(5))
    qpos[chosen, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)


def sitstand_start_balance(env):
    """第一秒站姿回正。提前抑制继续向后翻转，只在双脚支撑时奖励稳定。"""
    data = env.scene["robot"].data
    standing = env.command_manager.get_command("twist")[:, 0] < 0.5
    active = standing & (env.episode_length_buf <= round(1.0 / env.step_dt))
    pitch_sine = data.projected_gravity_b[:, 0]
    pitch_rate = data.root_link_ang_vel_b[:, 1]
    # 向后倾斜和负俯仰速度叠加时，当前倾角尚小也要提前纠正。
    falling_back = (-pitch_sine - 0.12 * pitch_rate - 0.03).clamp(0, 1)
    feet = env.scene.sensors["feet_ground_contact"].data.found.flatten(1)
    supported = (feet > 0).all(1) & ~sitstand_head_contact(env)
    tilt = (1 - sitstand_cos_tilt(env)).clamp_min(0)
    balance = torch.exp(-tilt / 0.009 - (pitch_rate / 1.5).square())
    return active.float() * (4.0 * supported.float() * balance - 12.0 * falling_back)


def configure_sitstand_v8(cfg, training):
    """沿用 v7 观测与过渡，只在续训时提高初始平衡练习的比重。"""
    configure_sitstand_v7(cfg, training)
    if training:
        cfg.episode_length_s = 5.0
        start = cfg.events["set_ground_state"]
        start.func = sitstand_practice_starts
        start.params.update(sitting_prob=0.3, standing_prob=0.7)
        cfg.rewards["start_balance"] = RewardTermCfg(func=sitstand_start_balance, weight=1.0)

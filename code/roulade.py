"""平地前滚翻的进度跟踪、奖励、终止条件和成功判定。"""
from __future__ import annotations

import math
from typing import Any

import torch
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab_microduck.tasks import mdp as microduck_mdp

ROULADE_REWARD_VERSION = 2


def _roulade_pitch(quat: torch.Tensor) -> torch.Tensor:
    """由真实姿态取绕身体横轴的相位；纯前滚翻时跨 ±π，且不受世界航向影响。"""
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2 * (w * y - x * z), 1 - 2 * (x.square() + y.square()))


def reset_roulade_tracking(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    """上游设置出生姿态之后，只重置这些环境的几何进度与成功状态。"""
    if not hasattr(env, "_roulade_pitch_prev"):
        env._roulade_pitch_prev = torch.zeros(env.num_envs, device=env.device)
        env._roulade_frontier_delta = torch.zeros_like(env._roulade_pitch_prev)
        env._roulade_rise_max = torch.full_like(env._roulade_pitch_prev, -torch.inf)
        env._roulade_rise_reward = torch.zeros_like(env._roulade_pitch_prev)
        env._roulade_stable_time = torch.zeros_like(env._roulade_pitch_prev)
        env._roulade_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._roulade_from_standing = env._roulade_success.clone()
        env._roulade_inverted = env._roulade_success.clone()
        env._roulade_new_success = env._roulade_success.clone()
        env._roulade_shaping_best = torch.full((env.num_envs, 2), torch.nan, device=env.device)
        env._roulade_milestone_paid = torch.zeros(
            (env.num_envs, 2), dtype=torch.bool, device=env.device,
        )
        env._roulade_reward_clipped = env._roulade_success.clone()
        env._roulade_invalid = env._roulade_success.clone()
        env._roulade_tracking_step = -1
        env._roulade_rise_step = -1
        env._roulade_success_step = -1
    # reset 事件中 derived pose 尚未刷新，要读上游刚写入的 qpos。
    env._roulade_pitch_prev[env_ids] = _roulade_pitch(env.sim.data.qpos[env_ids, 3:7])
    env._roulade_frontier_delta[env_ids] = 0
    env._roulade_rise_max[env_ids] = -torch.inf
    env._roulade_rise_reward[env_ids] = 0
    env._roulade_stable_time[env_ids] = 0
    env._roulade_success[env_ids] = False
    env._roulade_new_success[env_ids] = False
    # 先记录出生桶。早段课程出生仍须真实取得头顶支撑，避免只教起身、不教收头。
    env._roulade_from_standing[env_ids] = ~env._roulade_head_latch[env_ids]
    env._roulade_head_latch[env_ids] &= env._roulade_accum[env_ids] >= math.radians(170)
    env._roulade_inverted[env_ids] = False
    env._roulade_shaping_best[env_ids] = torch.nan
    env._roulade_milestone_paid[env_ids, 0] = env._roulade_head_latch[env_ids]
    # 中途出生不领倒立里程碑；完整动作仍只统计站立起点。
    env._roulade_milestone_paid[env_ids, 1] = ~env._roulade_from_standing[env_ids]
    env._roulade_reward_clipped[env_ids] = False
    env._roulade_invalid[env_ids] = False


def _roulade_support_gate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """真实接地并保持翻滚平面，才给正向进展和起手反馈。"""
    supported = microduck_mdp._sensor_any_contact(env, "robot_ground_contact")
    if supported is None:
        raise ValueError("前滚翻几何进度需要 robot_ground_contact")
    lateral = microduck_mdp._lateral_axis_z(env.scene["robot"].data.root_link_quat_w).abs()
    t = ((0.866 - lateral) / (0.866 - 0.5)).clamp(0, 1)
    return torch.nan_to_num(supported * t * t * (3 - 2 * t), nan=0.0) * ~env._roulade_invalid


def _update_roulade_tracking(env: ManagerBasedRlEnv) -> None:
    """用姿态差更新净转角；正向需支撑与平面门限，负向始终扣回，防止门限棘轮。"""
    step = int(env.common_step_counter)
    if step == env._roulade_tracking_step:
        return
    robot = env.scene["robot"]
    quat = robot.data.root_link_quat_w
    pitch = _roulade_pitch(quat)
    diff = pitch - env._roulade_pitch_prev
    delta = torch.atan2(torch.sin(diff), torch.cos(diff))
    delta = torch.nan_to_num(delta, nan=0.0)
    env._roulade_pitch_prev.copy_(pitch)

    support_gate = _roulade_support_gate(env)
    # 不能把负向运动也乘接地/平面门限：离地回摆、歪身回摆仍必须抵消前倾。
    credited = torch.where(delta > 0, delta * support_gate, delta)
    env._roulade_accum += credited
    frontier = torch.maximum(env._roulade_max, env._roulade_accum)
    env._roulade_frontier_delta = frontier - env._roulade_max
    env._roulade_max = frontier
    upright = 1 - 2 * (quat[:, 1].square() + quat[:, 2].square())
    env._roulade_inverted |= (upright < -0.7) & (support_gate > 0.5)
    head = microduck_mdp._sensor_any_contact(env, "head_ground_contact")
    if head is None:
        raise ValueError("前滚翻完成判定需要 head_ground_contact")
    env._roulade_head_latch |= (
        head & microduck_mdp._head_top_down(env, robot)
        & (env._roulade_accum > math.radians(20))
        & (env._roulade_accum < math.radians(170))
        & (support_gate > 0.5)
    )
    # 后续上游落地奖励复用同一份状态；关闭其角速度积分，不能再积分第二遍。
    env._roulade_last_update_step = step
    env._roulade_tracking_step = step


def roulade_geometric_progress(
    env: ManagerBasedRlEnv, target_angle: float, max_paid_rate: float,
    min_angle: float,
) -> torch.Tensor:
    """只付历史最大几何转角增量；从起手就付分，回摆不能重复收分。"""
    _update_roulade_tracking(env)
    frontier = env._roulade_max.clamp(min=min_angle, max=target_angle)
    paid = env._roulade_paid.clamp(min=min_angle, max=target_angle)
    delta = (frontier - paid).clamp(min=0, max=max_paid_rate * env.step_dt)
    env._roulade_paid = torch.maximum(env._roulade_paid, frontier)
    return delta / (env.step_dt * (target_angle - min_angle))


def _roulade_shaping_increment(
    env: ManagerBasedRlEnv, column: int, score: torch.Tensor,
) -> torch.Tensor:
    """只奖励新达到的姿态质量；出生姿态作为基线，保持或重访姿态不重复给分。"""
    score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
    best = env._roulade_shaping_best[:, column]
    previous = torch.where(torch.isfinite(best), best, score)
    delta = (score - previous).clamp(min=0)
    env._roulade_shaping_best[:, column] = torch.maximum(previous, score)
    return delta / env.step_dt


def roulade_tuck_progress(env: ManagerBasedRlEnv, std: float = 0.7) -> torch.Tensor:
    """起手阶段朝收头姿态靠近就给反馈，每回合总支付不超过一份。"""
    _update_roulade_tracking(env)
    robot = env.scene["robot"]
    if not hasattr(env, "_roulade_tuck_joints"):
        joint_ids, names = robot.find_joints("^(neck_pitch|head_pitch)$")
        targets = {"neck_pitch": -1.0, "head_pitch": 1.0}
        env._roulade_tuck_joints = joint_ids
        env._roulade_tuck_target = torch.tensor([targets[name] for name in names], device=env.device)
    joint_ids, target = env._roulade_tuck_joints, env._roulade_tuck_target
    error = (robot.data.joint_pos[:, joint_ids] - target).square().mean(dim=-1)
    window = (env._roulade_accum >= 0) & (env._roulade_accum < math.radians(120))
    score = torch.exp(-error / (2 * std**2)) * window * _roulade_support_gate(env)
    return _roulade_shaping_increment(env, 0, score)


def roulade_head_approach(env: ManagerBasedRlEnv, height_scale: float = 0.06) -> torch.Tensor:
    """前倾、降低头部并使头顶朝地的连续反馈；不为悬停或反复低头付年金。"""
    _update_roulade_tracking(env)
    robot = env.scene["robot"]
    body_id = env._roulade_head_body_id
    quat = robot.data.body_link_quat_w[:, body_id]
    w, x, y, z = quat.unbind(dim=-1)
    a, b, c = microduck_mdp._HEAD_TOP_AXIS
    top_z = 2 * (x * z - w * y) * a + 2 * (y * z + w * x) * b + (1 - 2 * (x.square() + y.square())) * c
    alignment = ((-top_z + 0.2) / 1.2).clamp(0, 1)
    height = robot.data.body_link_pos_w[:, body_id, 2] - env.scene.terrain.env_origins[:, 2]
    lean = (env._roulade_accum / math.radians(90)).clamp(0, 1)
    window = env._roulade_accum < math.radians(170)
    score = lean * (0.25 + 0.75 * alignment) * torch.exp(-height.clamp(min=0) / height_scale)
    return _roulade_shaping_increment(env, 1, score * window * _roulade_support_gate(env))


def roulade_milestone_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    """真实头顶支撑给一份奖金、站立起点经过倒立再给一份，各支付一次。"""
    _update_roulade_tracking(env)
    reached = torch.stack((env._roulade_head_latch, env._roulade_inverted), dim=-1)
    new = reached & ~env._roulade_milestone_paid & ~env._roulade_invalid[:, None]
    env._roulade_milestone_paid |= reached
    return (2.0 * new[:, 0] + new[:, 1]) / env.step_dt


def roulade_post_roll_cost(
    env: ManagerBasedRlEnv, cost_func: Any, gate_lo: float, gate_hi: float,
    initial_fraction: float = 0.0, **params: Any,
) -> torch.Tensor:
    """按实际翻滚进度加强平滑代价，未学会时不会仅因轮数到点而受重罚。"""
    _update_roulade_tracking(env)
    gate = microduck_mdp._roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)
    return (initial_fraction + (1 - initial_fraction) * gate) * cost_func(env, **params)


def roulade_bounded_cost(
    env: ManagerBasedRlEnv, bounded_func: Any, max_abs_value: float, **params: Any,
) -> torch.Tensor:
    """约束单个异常惩罚的幅度，并保留本回合发生过裁剪的诊断标记。"""
    value = bounded_func(env, **params)
    clipped = ~torch.isfinite(value) | (value.abs() > max_abs_value)
    env._roulade_reward_clipped |= clipped
    return torch.nan_to_num(value, nan=0.0, posinf=max_abs_value, neginf=-max_abs_value).clamp(
        -max_abs_value, max_abs_value,
    )


def roulade_invalid_state(env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
    """在有限数值已经远离物理范围时重置，而非等到 NaN 才重置。"""
    bad = microduck_mdp.robot_state_is_nan(env, **params)
    data = env.scene["robot"].data
    height = data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    bad = (
        bad | (data.root_link_lin_vel_w.norm(dim=-1) > 10)
        | (data.root_link_ang_vel_b.norm(dim=-1) > 60)
        | (data.joint_vel.abs().amax(dim=-1) > 100)
        | (env.action_manager.action.abs().amax(dim=-1) > 10)
        | (height < -0.1) | (height > 1.0)
    )
    env._roulade_invalid.copy_(bad)
    return bad


def roulade_invalid_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
    """异常回合不领正奖励，并付一次终止代价，避免用快速重置反复购买起手奖励。"""
    return env._roulade_invalid.float() / env.step_dt


def roulade_frontier_head_pivot(
    env: ManagerBasedRlEnv, sensor_name: str, angle_lo: float, angle_hi: float,
    rate_norm: float,
) -> torch.Tensor:
    """头部支撑只随新的转角前沿付分，头触地来回摇不能反复领取。"""
    _update_roulade_tracking(env)
    robot = env.scene["robot"]
    contact = microduck_mdp._sensor_any_contact(env, sensor_name)
    if contact is None:
        raise ValueError(f"前滚翻缺少接触传感器 {sensor_name!r}")
    window = (env._roulade_accum > angle_lo) & (env._roulade_accum < angle_hi)
    rate = (env._roulade_frontier_delta / (env.step_dt * rate_norm)).clamp(0, 1)
    top = 0.3 + 0.7 * microduck_mdp._head_top_down(env, robot)
    return contact * window * rate * top


def roulade_frontier_rise(
    env: ManagerBasedRlEnv, max_height: float, gate_lo: float, gate_hi: float,
) -> torch.Tensor:
    """末段只奖励首次达到的新高度；上下踱动不能重复领取上升速度奖励。"""
    _update_roulade_tracking(env)
    if env._roulade_rise_step != int(env.common_step_counter):
        robot = env.scene["robot"]
        height = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
        gate = microduck_mdp._roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)
        gate = gate * ~env._roulade_invalid
        capped = height.clamp(max=max_height)
        previous = torch.where(torch.isfinite(env._roulade_rise_max),
                               env._roulade_rise_max, capped)
        delta = (capped - previous).clamp(min=0)
        env._roulade_rise_reward = delta / env.step_dt * gate
        env._roulade_rise_max = torch.where(
            gate > 0, torch.maximum(previous, capped), env._roulade_rise_max,
        )
        env._roulade_rise_step = int(env.common_step_counter)
    return env._roulade_rise_reward


def roulade_current_landing(
    env: ManagerBasedRlEnv, reward_func: Any, **params: Any,
) -> torch.Tensor:
    """保留原来的落地梯度，但倒回起点时不再领取落地正奖励。"""
    _update_roulade_tracking(env)
    score = reward_func(env, **params)
    return score * (env._roulade_accum >= params["gate_lo"]) * ~env._roulade_invalid


def _roulade_height_blend(
    env: ManagerBasedRlEnv, height_low: float, height_high: float,
) -> torch.Tensor:
    """按躯干相对地面的高度平滑启用约束，不依赖环境在世界中的高度。"""
    robot = env.scene["robot"]
    height = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    t = ((height - height_low) / (height_high - height_low)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def roulade_upright_at_height(
    env: ManagerBasedRlEnv, gate_lo: float, gate_hi: float,
    height_low: float, height_high: float,
) -> torch.Tensor:
    """翻滚末段的直立奖励随站立高度启用，避免低坐姿持续收分。"""
    upright = microduck_mdp.roulade_upright_after_roll(env, gate_lo, gate_hi)
    return upright * _roulade_height_blend(env, height_low, height_high)


def roulade_height_shortfall(
    env: ManagerBasedRlEnv, target_height: float, height_scale: float,
    gate_lo: float, gate_hi: float,
) -> torch.Tensor:
    """返回负的归一化高度缺口；正权重扣分，满门限时缺口 6 cm 扣满一档。

    先截断高度缺口，再乘完成门限，使门限内的惩罚按同一比例渐变。
    达到站立高度后为零；继续翻倒不会关掉累计转角已开启的门限。
    """
    robot = env.scene["robot"]
    microduck_mdp._update_roulade_accum(env, robot)
    gate = microduck_mdp._roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)
    height = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    shortfall = ((target_height - height) / height_scale).clamp(0.0, 1.0)
    return -shortfall * gate


def roulade_neck_return_cost(
    env: ManagerBasedRlEnv, gate_lo: float, gate_hi: float,
    height_low: float, height_high: float,
) -> torch.Tensor:
    """翻滚后接近站立时，返回头颈偏离默认站立姿态的平方误差。

    翻滚时允许收头，低处起身时允许用头部配合重心；接近站立再回正。
    复用已锁定依赖中的内部接口，累计转角在同一控制步只更新一次。
    代价为非负数，注册时使用负权重。
    """
    robot = env.scene["robot"]
    microduck_mdp._update_roulade_accum(env, robot)
    gate = microduck_mdp._roulade_completion_gate(
        env, gate_lo, gate_hi, require_head=True,
    )
    # default_joint_pos 中的头颈俯仰角约为 0.3491 rad，不能把目标写成全零。
    return gate * _roulade_height_blend(env, height_low, height_high) * microduck_mdp.neck_joint_pos_l2(env)


def roulade_arrival_damping(
    env: ManagerBasedRlEnv, gate_lo: float, gate_hi: float, **params: Any,
) -> torch.Tensor:
    """落地阻尼只在翻滚末段启用，避免站立起手时就惩罚前倾角速度。"""
    _update_roulade_tracking(env)
    gate = microduck_mdp._roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)
    return gate * microduck_mdp.body_ang_vel_at_height(env, **params)


def roulade_stable_standing(
    env: ManagerBasedRlEnv, target_height: float, height_std: float, upright_std: float,
    gate_lo: float, gate_hi: float, sensor_name: str,
    lin_vel_std: float = 0.15, ang_vel_std: float = 1.0, neck_std: float = 0.5,
) -> torch.Tensor:
    """翻完后站稳给分；连续稳定 0.3 秒才锁存成功，课程出生单列为恢复成功。"""
    _update_roulade_tracking(env)
    standing = microduck_mdp.roulade_landing_sharp(
        env, target_height, height_std, upright_std, gate_lo, gate_hi,
    )
    standing = standing * (env._roulade_accum >= gate_lo) * ~env._roulade_invalid
    robot = env.scene["robot"]
    found = env.scene.sensors[sensor_name].data.found
    both_feet = (found.reshape(env.num_envs, -1) > 0).all(dim=-1)
    speed_cost = (
        robot.data.root_link_lin_vel_w.square().sum(dim=-1) / lin_vel_std**2
        + robot.data.root_link_ang_vel_b.square().sum(dim=-1) / ang_vel_std**2
    )
    neck_cost = microduck_mdp.neck_joint_pos_l2(env) / neck_std**2
    if env._roulade_success_step != int(env.common_step_counter):
        height = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
        quat = robot.data.root_link_quat_w
        upright = 1 - 2 * (quat[:, 1].square() + quat[:, 2].square())
        stable = (
            env._roulade_head_latch & (env._roulade_accum >= gate_hi)
            & (env._roulade_inverted | ~env._roulade_from_standing)
            & both_feet & (height >= target_height - 0.01)
            & (upright >= math.cos(math.radians(15)))
            & (robot.data.root_link_lin_vel_w.norm(dim=-1) <= lin_vel_std)
            & (robot.data.root_link_ang_vel_b.norm(dim=-1) <= ang_vel_std)
            & (neck_cost <= 1)
            & ~env._roulade_invalid
        )
        env._roulade_stable_time = torch.where(
            stable, env._roulade_stable_time + env.step_dt, 0.0,
        )
        success = env._roulade_stable_time >= 0.3 - 1e-6
        env._roulade_new_success = success & ~env._roulade_success
        env._roulade_success |= success
        # 这些是重置前的快照，reset 事件保留它们，让 DuckEnv.step 能返回终态结果。
        env._roulade_step_outcome = {
            "from_standing": env._roulade_from_standing.clone(),
            "success": (env._roulade_success & env._roulade_from_standing).clone(),
            "recovery_success": env._roulade_success.clone(),
            "max_angle_deg": torch.rad2deg(env._roulade_max).clone(),
            "head_contact": env._roulade_head_latch.clone(),
            "reward_clipped": env._roulade_reward_clipped.clone(),
            "invalid_state": env._roulade_invalid.clone(),
        }
        env._roulade_success_step = int(env.common_step_counter)
    return standing * both_feet * torch.exp(-speed_cost - neck_cost)


def roulade_completion_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    """每回合只支付一次完成奖金；奖励管理器还会乘 dt，此处先抵消。"""
    return env._roulade_new_success.float() / env.step_dt


def roulade_unfinished_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
    """未完成的每秒固定代价，鼓励尽快完成动作。"""
    return (~env._roulade_success).float()


def roulade_episode_metric(env: ManagerBasedRlEnv, field: str) -> torch.Tensor:
    """返回终态快照，供 MetricsManager 按 last 记录，避免成功率按帧平均。"""
    return env._roulade_step_outcome[field].float()


def configure_roulade_rewards(cfg: ManagerBasedRlEnvCfg, task: str) -> None:
    """防止踱步刷分，并补全前滚翻的起身、头颈回正、站稳及完成判定。"""
    if task != "Mjlab-Roulade-Flat-MicroDuck":
        return
    # 重复配置时先展开幅度保护层，避免包装层参数混入原奖励参数。
    for term in cfg.rewards.values():
        if term.func is roulade_bounded_cost:
            term.params = dict(term.params)
            term.func = term.params.pop("bounded_func")
            term.params.pop("max_abs_value")
    cfg.events["track_roulade_state"] = EventTermCfg(func=reset_roulade_tracking, mode="reset")
    cfg.rewards["roulade_progress"] = RewardTermCfg(
        func=roulade_geometric_progress, weight=8.0,
        params={"target_angle": 2 * math.pi, "max_paid_rate": 5.0,
                "min_angle": 0.0},
    )
    # 必须先更新几何进度并置上游 step guard，再让其他翻滚项读取同一份状态。
    cfg.rewards = {"roulade_progress": cfg.rewards["roulade_progress"],
                   **{name: term for name, term in cfg.rewards.items() if name != "roulade_progress"}}
    cfg.rewards["roulade_head_pivot"].func = roulade_frontier_head_pivot
    cfg.rewards["roulade_rise_velocity"].func = roulade_frontier_rise
    cfg.rewards["roulade_tuck"] = RewardTermCfg(func=roulade_tuck_progress, weight=0.5)
    cfg.rewards["roulade_head_approach"] = RewardTermCfg(func=roulade_head_approach, weight=1.0)
    cfg.rewards["roulade_milestones"] = RewardTermCfg(func=roulade_milestone_bonus, weight=1.0)
    landing = cfg.rewards["roulade_landing_composite"].params
    gates = {"gate_lo": landing["gate_lo"], "gate_hi": landing["gate_hi"]}
    target_height = landing["target_height"]
    # 上游只按高度/倾角开阻尼，站立起手也满足门限；后期课程会因此压制前倾。
    # 额外要求已滚过头顶并进入末段；探索训练的权重在下方固定，不再按轮数抬高。
    damping = cfg.rewards["arrival_damping"]
    damping.func = roulade_arrival_damping
    damping.params = {**damping.params, **gates}
    cfg.rewards["roulade_upright_after_roll"] = RewardTermCfg(
        func=roulade_upright_at_height,
        weight=1.5,
        params={**gates, "height_low": 0.06, "height_high": target_height - 0.005},
    )
    cfg.rewards["roulade_stand_tax"] = RewardTermCfg(
        func=roulade_height_shortfall,
        weight=2.0,  # 函数返回负值；缺口达 6 cm 时满门限扣 2，而不是原来的 0.3。
        params={**gates, "target_height": target_height, "height_scale": 0.06},
    )
    cfg.rewards["roulade_rise_velocity"].weight = 1.5
    cfg.rewards["roulade_neck_return"] = RewardTermCfg(
        func=roulade_neck_return_cost,
        weight=-1.0,
        params={**gates, "height_low": 0.09, "height_high": target_height - 0.005},
    )
    # 严格落地层已有高度与姿态尺度；新增项在此基础上要求接触和低速。
    sharp = {key: value for key, value in cfg.rewards["roulade_landing_sharp"].params.items()
             if key != "reward_func"}
    cfg.rewards["roulade_stable_standing"] = RewardTermCfg(
        func=roulade_stable_standing,
        weight=2.0,
        params={**sharp, "sensor_name": "feet_ground_contact"},
    )
    for name in ("roulade_landing_composite", "roulade_upright_after_roll",
                 "roulade_height_after_roll", "roulade_landing_sharp"):
        term = cfg.rewards[name]
        if term.func is roulade_current_landing:
            continue
        term.params = {**term.params, "reward_func": term.func}
        term.func = roulade_current_landing
    # stable_standing 在前面更新成功状态，这两项只读取它；完成后不能重复领奖金。
    cfg.rewards["roulade_completion_bonus"] = RewardTermCfg(
        func=roulade_completion_bonus, weight=3.0,
    )
    cfg.rewards["roulade_unfinished"] = RewardTermCfg(
        func=roulade_unfinished_cost, weight=-0.5,
    )
    cfg.rewards["roulade_invalid"] = RewardTermCfg(func=roulade_invalid_cost, weight=-2.0)
    # 先学动作：移除按轮数自动加难的课程。随机化保持探索档，平滑约束按真实末段进度启用。
    for name in ("action_rate_weight", "arrival_damping_weight", "torque_rate_weight",
                 "gentle_landing_weight", "com_range", "head_com_range"):
        cfg.curriculum.pop(name, None)
    for event_name in ("randomize_com", "randomize_head_com"):
        if event_name in cfg.events:
            cfg.events[event_name].params["ranges"] = (-0.003, 0.003)
    mix = cfg.curriculum["roulade_spawn_mix"].params
    mix["param_stages"] = [mix["param_stages"][0]]
    for name, weight, initial_fraction in (
        ("action_rate_l2", -0.1, 0.2), ("joint_torque_rate_l2", -0.0005, 0.0),
    ):
        term = cfg.rewards[name]
        if term.func is not roulade_post_roll_cost:
            term.params = {**term.params, **gates, "initial_fraction": initial_fraction,
                           "cost_func": term.func}
            term.func = roulade_post_roll_cost
        term.weight = weight
    cfg.rewards["arrival_damping"].weight = -0.025
    cfg.rewards["gentle_landing"].weight = 0.002
    for name, term in cfg.rewards.items():
        if name in ("roulade_stand_tax", "roulade_unfinished", "roulade_invalid") or (term.weight >= 0 and name != "gentle_landing"):
            continue
        # 保持 asset_cfg 位于顶层，mjlab 才会解析其中的 body_ids/joint_ids。
        if term.func is not roulade_bounded_cost:
            term.params = {**term.params, "bounded_func": term.func,
                           "max_abs_value": 1000.0 if name == "gentle_landing" else 100.0}
            term.func = roulade_bounded_cost
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=roulade_invalid_state, params={"sensor_names": ("feet_ground_contact",)},
    )
    for field in ("success", "recovery_success", "from_standing", "max_angle_deg", "head_contact", "reward_clipped", "invalid_state"):
        cfg.metrics[f"roulade_{field}"] = MetricsTermCfg(
            func=roulade_episode_metric, params={"field": field}, reduce="last",
        )

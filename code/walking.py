"""World-referenced walking goals with a velocity interface compatible with old actors."""
from dataclasses import asdict, dataclass, fields

import torch
from mjlab.managers import RewardTermCfg
from mjlab_microduck.tasks import mdp

TASK = "Mjlab-Velocity-Flat-MicroDuck"


def walking_settings(cfg, forced_command):
    """在 mjlab 开始更改实时权重前保存初始设置，便于排查跨实验差异。"""
    return {
        "forced_command": forced_command or None,
        "twist": asdict(cfg.commands["twist"]),
        "head_ranges": cfg.commands["head_pose"].ranges,
        "reward_weights": {name: term.weight for name, term in cfg.rewards.items()},
        "curriculum": {name: term.params for name, term in cfg.curriculum.items()},
    }


def wrap(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class RouteVelocityCommand(mdp.VelocityCommandCommandOnly):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.nominal = torch.zeros_like(self.vel_command_b)
        self.route_yaw = torch.zeros(self.num_envs, device=self.device)
        self.route_pos = torch.zeros(self.num_envs, 2, device=self.device)
        self.route_ready = torch.zeros_like(self.is_standing_env)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.nominal[env_ids] = self.vel_command_b[env_ids]
        self.nominal[self.is_standing_env] = 0
        # Derived poses are stale during reset; capture after the next forward().

    def reset(self, env_ids):
        self.route_ready[env_ids] = False
        return super().reset(env_ids)

    def errors(self):
        yaw_error = wrap(self.route_yaw - self.robot.data.heading_w)
        delta = self.robot.data.root_link_pos_w[:, :2] - self.route_pos
        cross = -torch.sin(self.route_yaw) * delta[:, 0] + torch.cos(self.route_yaw) * delta[:, 1]
        return yaw_error, cross

    def _update_command(self):
        # Never integrate the corrected command back into the desired route.
        fresh = ~self.route_ready
        self.route_yaw[fresh] = self.robot.data.heading_w[fresh]
        self.route_pos[fresh] = self.robot.data.root_link_pos_w[fresh, :2]
        self.route_ready[fresh] = True
        yaw_error, cross = self.errors()
        self.vel_command_b[:] = self.nominal
        self.vel_command_b[:, 2] += (1.5 * yaw_error).clamp(-0.6, 0.6)
        straight = self.nominal[:, 2].abs() < 0.1
        self.vel_command_b[:, 1] -= torch.where(straight, (0.3 * cross).clamp(-0.06, 0.06), 0.0)
        self.vel_command_b[self.is_standing_env] = 0
        dt = self._env.step_dt
        c, s = torch.cos(self.route_yaw), torch.sin(self.route_yaw)
        self.route_pos[:, 0] += dt * (c * self.nominal[:, 0] - s * self.nominal[:, 1])
        self.route_pos[:, 1] += dt * (s * self.nominal[:, 0] + c * self.nominal[:, 1])
        self.route_yaw[:] = wrap(self.route_yaw + dt * self.nominal[:, 2])


@dataclass(kw_only=True)
class RouteVelocityCommandCfg(mdp.VelocityCommandCommandOnlyCfg):
    def build(self, env):
        return RouteVelocityCommand(self, env)


def route_tracking(env, component):
    cmd = env.command_manager.get_term("twist")
    yaw, cross = cmd.errors()
    error, scale = (yaw, 0.35) if component == "heading" else (cross, 0.2)
    active = (cmd.nominal.norm(dim=-1) > 0.05) & cmd.route_ready
    if component == "cross":
        active &= cmd.nominal[:, 2].abs() < 0.1
    return torch.exp(-(error / scale).square()) * active


def configure_stable_walking_head(cfg, task):
    if task != TASK:
        return
    cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
    cfg.curriculum.pop("head_pose_range", None)
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(func=mdp.neck_action_rate_l2, weight=-0.25)
    cfg.rewards["neck_joint_vel_l2"] = RewardTermCfg(func=mdp.neck_joint_vel_l2, weight=-0.01)


def configure_walking_route(cfg, task):
    if task != TASK:
        return
    old = cfg.commands["twist"]
    cfg.commands["twist"] = RouteVelocityCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old) if f.init})
    # This task uses body velocity goals. The route controller owns world references.
    cfg.commands["twist"].rel_heading_envs = 0.0
    cfg.commands["twist"].rel_world_envs = 0.0
    cfg.rewards["route_heading"] = RewardTermCfg(func=route_tracking, weight=0.5, params={"component": "heading"})
    cfg.rewards["route_cross_track"] = RewardTermCfg(func=route_tracking, weight=0.5, params={"component": "cross"})

"""平地轮滑的可选仿真航向辅助。只用于推理，策略权重和训练奖励不变。"""
import torch
from walking import wrap

TASK = "Mjlab-Velocity-Flat-MicroDuck-Rollers"


class RollerHeadingAssist:
    """以每只鸭子出生时的朝向为参考，蹬滑时小幅调整两腿的前后摆。"""

    def __init__(self, env):
        if env.task != TASK:
            raise ValueError("--roller-assist 仅适用于平地轮滑权重")
        self.sim = env.unwrapped
        names = self.sim.action_manager.get_term("joint_pos").target_names
        self.hips = [names.index(f"{side}_hip_pitch") for side in ("left", "right")]
        self.reference = self.sim.scene["robot"].data.heading_w.clone()

    def __call__(self, actions):
        heading = self.sim.scene["robot"].data.heading_w
        # mjlab 自动重置后才返回观测。只更新刚重置的环境，指令重采样不改参考。
        self.reference = torch.where(self.sim.episode_length_buf == 0, heading, self.reference)
        command = self.sim.command_manager.get_command("twist")
        straight = (command[:, 0] > 0) & (command[:, 1:] == 0).all(dim=-1)
        bias = (0.8 * wrap(self.reference - heading)).clamp(-0.1, 0.1)
        result = actions.clone()
        # 左右髋俯仰轴互为镜像，同号关节偏置产生相反的物理前后摆。
        result[:, self.hips] += torch.where(straight, bias, 0.0).unsqueeze(-1)
        return result

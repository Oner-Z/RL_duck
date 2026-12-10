"""在 MuJoCo 原生窗口里实时看一份训练好的权重（不录像）。

`rollout_one.py` 是离屏录成 mp4；这个脚本开一个交互窗口，仿真实时跑，
可以拖动视角、切换并行环境、暂停、调速。

用法（需要图形界面）：

    ./play.sh /path/to/model_600.pt

不用 mjlab 自带的 `mjlab play`：它按 rsl_rl 的格式读权重（键名 `model_state_dict`），
而本仓的 checkpoint 存的是 `actor_critic`，直接用会加载失败。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from env import TASK, DuckEnv
from mjlab.viewer import NativeMujocoViewer
from rollout import align_curriculum, check_task_match, load_policy


class _ActorOnlyViewerEnv:
    """把 DuckEnv 包成原生 viewer 需要的接口。

    viewer 每一步调用 `get_observations()` 取一份观测交给策略。DuckEnv 返回的是
    (actor, critic) 两份，这里只留 actor 那份，与部署时策略看到的一致。
    """

    def __init__(self, duck: DuckEnv):
        self._duck = duck
        self.num_envs = duck.num_envs
        self.device = duck.device

    @property
    def unwrapped(self):
        return self._duck.unwrapped

    @property
    def cfg(self):
        # viewer 初始化时读 env.cfg.viewer 取相机与渲染设置。
        return self._duck.unwrapped.cfg

    def get_observations(self):
        actor_obs, _critic_obs = self._duck.get_observations()
        return actor_obs

    def step(self, actions):
        return self._duck.step(actions)

    def reset(self):
        return self._duck.reset()


def main() -> None:
    """加载权重，在原生窗口里跑策略。

    Raises:
        SystemExit: 未指定权重路径，或文件不存在。
    """
    parser = argparse.ArgumentParser(description="在交互窗口中播放小鸭子权重")
    parser.add_argument("checkpoint", nargs="?", default=os.environ.get("RL_DUCK_CHECKPOINT"),
                        help="权重文件路径（model_*.pt）")
    args = parser.parse_args()
    if not args.checkpoint:
        parser.error("请提供权重路径：./play.sh /path/to/model_600.pt")
    ckpt = Path(args.checkpoint).expanduser().resolve()
    if not ckpt.is_file():
        parser.error(f"权重文件不存在：{ckpt}")
    model, iteration, settings = load_policy(ckpt, "cuda:0")
    task = settings.get("task") or TASK
    # 速度任务默认演示向鸭嘴方向直走。随机任务指令同时包含后退/侧移/转向，
    # 仅看随机的一次回合，不能判断是否“只会倒着走”。显式给空串可恢复随机。
    if task.startswith(("Mjlab-Velocity-", "Mjlab-VelStand-")):
        os.environ.setdefault("RL_DUCK_FORCE_CMD", "lin_vel_x=0.3,lin_vel_y=0,ang_vel_z=0")

    # 只开一只：窗口里看的是第 0 只，多只挤在一起看不清。
    # 相机取景与 rollout 的录像一致：拉近、略往下看、跟着机器人走。
    env = DuckEnv(
        task=task,
        num_envs=1,
        device="cuda:0",
        seed=1,
        render_mode=None,
        camera_distance=0.9,
        camera_elevation=-15.0,
        camera_origin="asset_root",
        debug_vis=False,
    )
    check_task_match(env, settings, ckpt)
    # 顺序与 rollout 一致：先对齐课程表，再 reset。
    align_curriculum(env, iteration, settings)
    env.reset()

    def policy(obs):
        with torch.no_grad():
            return model.act_inference(obs)

    print(f"加载 {ckpt}（迭代 {iteration}），任务 {env.task}")
    if os.environ.get("RL_DUCK_FORCE_CMD"):
        print(f"固定机体速度指令：{os.environ['RL_DUCK_FORCE_CMD']}（+x 为鸭嘴方向）")
    else:
        print("使用任务随机指令，可能要求前进、后退、侧移或转向。")
    try:
        NativeMujocoViewer(_ActorOnlyViewerEnv(env), policy).run()
    finally:
        env.close()


if __name__ == "__main__":
    main()

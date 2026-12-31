# RL_duck · MicroDuck 策略训练与评测

在 MuJoCo 中训练和评测 MicroDuck 的行走、坐站、轮滑与前滚翻策略。默认训练入口使用 PPO，支持断点续训、交互播放和离屏录像。

[训练与使用](docs/训练与使用.md) · [坐站](docs/坐站训练与评测.md) · [行走与轮滑](docs/行走与轮滑实测.md) · [前滚翻](docs/前滚翻奖励与训练.md)

## 快速开始

在仓库根目录使用 Python 3.12 和 uv。训练与 mjlab 仿真需要 CUDA。下面的安装命令将环境放到启动脚本使用的 `.venv/`。

```bash
UV_PROJECT_ENVIRONMENT=.venv uv sync --locked
./run.sh python code/env.py          # 列出可用任务
./run.sh python -m pytest tests/ -q  # 运行测试
```

### 训练坐站策略

```bash
RL_DUCK_TASK=Mjlab-SitStand-Flat-MicroDuck RL_DUCK_NUM_ENVS=4096 \
  RL_DUCK_MAX_ITERATIONS=3000 RL_DUCK_SAVE_INTERVAL=200 \
  ./run.sh train dataset/experiments/sitstand-v7 --sitstand-phased
./play.sh dataset/experiments/sitstand-v7/model_3000.pt --sitstand-demo
```

v7 将起身过渡和双脚站稳分开计分。头部触地时撤掉姿态正分并扣分。可从 v7 权重[续训后仰回正](docs/坐站训练与评测.md#后仰回正续训v8)，再用[坐站循环评测](docs/坐站训练与评测.md#测试和录制)检查头部触地和起身后能否持续站立。去掉 `--sitstand-phased` 并更换训练目录可复现官方奖励基线。单独运行 `./play.sh --sitstand-demo` 会读取官方 ONNX，播放自训模型时请传入对应的 `.pt` 文件。

### 训练一个行走策略

```bash
run=dataset/experiments/walk-001
RL_DUCK_NUM_ENVS=512 RL_DUCK_MAX_ITERATIONS=600 ./run.sh train "$run"
./play.sh "$run/model_600.pt"
./record.sh "$run/model_600.pt" result/walk.mp4 --seconds 10
```

训练完成后可以用 `./continue.sh "$run/model_600.pt" 400` 再训练 400 轮。每次从头训练请换一个目录。更多示例见[训练与使用](docs/训练与使用.md)。

## 按任务查找

| 任务 | 设置与实测 | 相关代码 |
| --- | --- | --- |
| 坐下与站立 | [官方奖励、两种训练入口、循环评测](docs/坐站训练与评测.md) | [坐站配置](code/sitstand.py) · [模型加载](code/official_sitstand.py) · [评测](code/evaluate_sitstand.py) |
| 平地行走 | [路线跟踪与 200 轮对照](docs/行走与轮滑实测.md) · [3000 轮对照](docs/行走长训练对照.md) | [奖励与指令](code/walking.py) · [算法对照](code/compare_walking.py) |
| 轮滑 | [直行辅助与刹停评测](docs/行走与轮滑实测.md#轮滑演示与评测) | [航向辅助](code/rollers.py) · [运动评测](code/evaluate_motion.py) |
| 前滚翻 | [奖励、完成判定与训练](docs/前滚翻奖励与训练.md) | [进度与奖励](code/roulade.py) · [测试](tests/test_roulade_rewards.py) |

比较实验分数时请先核对奖励版本、课程进度和评测指令。

## 代码与数据

- **环境与模型**　[env.py](code/env.py) 选择任务并拆分策略和价值网络的观测。[model.py](code/model.py) 提供 ActorCritic、观测归一化和 GAE。
- **训练器**　[PPO](code/train_v3_ppo.py)、[A2C](code/train_v2_a2c.py) 和 [REINFORCE](code/train_v1_reinforce.py) 共用环境和网络。
- **评测与曲线**　[rollout.py](code/rollout.py) 负责评测和录像，[plot_reward_curves.py](code/plot_reward_curves.py) 读取训练日志并绘制奖励曲线。
- **实验文件**　建议将训练权重和日志放在 `dataset/experiments/`，评测结果放在 `result/`。原生坐站训练写入 `logs/rsl_rl/`。这些本地产物由 Git 忽略。

机器人模型、执行器与基础任务来自 [Pollen Robotics MicroDuck](https://github.com/pollen-robotics/microduck_rl)（Apache-2.0）。[pyproject.toml](pyproject.toml) 固定了依赖版本，`uv.lock` 记录完整环境。

# RL_duck · 小鸭子强化学习入门

一只 800 克、25 厘米高的双足小鸭子，14 个舵机、50 赫兹控制环。这个仓用它讲一条完整的
入门链：**REINFORCE → A2C → PPO**，三个算法在同一个任务上跑给你看；然后同一套 PPO
一行不改，换几个奖励，让它学会滑轮滑、原地旋转、用嘴尖取物、向前翻一个跟头。

讲义与它的图都在 `docs/`（PDF 在 `docs/pdf/`、图在 `docs/assets/figures/`），
代码在 `code/`，视频与权重在 `交付/`。
出图与录像的过程产物落在 `RL_DUCK_RESULT_ROOT` 指的目录（默认仓内 `result/`）。

## 安装、训练、播放与录像

```bash
uv sync                                  # 装环境（独立于其他项目）
./run.sh python -m pytest tests/ -q        # 冒烟测试

# PPO 训练，直接把权重和日志写到指定目录
RL_DUCK_NUM_ENVS=512 RL_DUCK_MAX_ITERATIONS=600 \
  ./run.sh train ./dataset/experiments/walk-001

# 交互播放指定权重
./play.sh ./dataset/experiments/walk-001/model_600.pt

# 录像：默认 8 秒，保存到权重旁的 videos/，文件名含时间戳
./record.sh ./dataset/experiments/walk-001/model_600.pt

# 指定视频保存位置、录制 10 秒；同时生成同名 JSON 评测摘要
./record.sh ./dataset/experiments/walk-001/model_600.pt ./result/walk.mp4 --seconds 10
```

训练也可以保留原来的完整命令形式，三个算法都支持 `--save-dir`：

```bash
./run.sh python code/train_v3_ppo.py --save-dir ./dataset/experiments/walk-002
```

指定目录下直接生成 `model_200.pt`、`model_400.pt`、`model_600.pt`、`metrics.jsonl` 和
`wandb/`，不再追加任务名子目录。每次训练用不同目录即可区分权重。相对路径均按运行命令时
所在目录解析，路径有空格时加引号。`./run.sh --help`、`./play.sh --help`、`./record.sh --help`
可查看用法。

PPO 可以用 `continue.sh 权重文件 额外训练轮次` 续训，并将权重和日志保存回原文件夹：

```bash
# 从 2000 次继续训练 4000 次，最终在 test2/ 下保存 model_6000.pt
./continue.sh ./dataset/models/trained/test2/model_2000.pt 4000
```

脚本从权重里读取起始迭代数和任务，默认沿用原并行环境数、种子与存盘间隔；
`metrics.jsonl` 继续追加。用 `./continue.sh --help` 查看用法。

也可以手动指定目标总迭代数和保存位置，例如从第 2000 次训练到第 6000 次：

```bash
RL_DUCK_TASK=Mjlab-Velocity-Flat-MicroDuck RL_DUCK_MAX_ITERATIONS=6000 \
  ./run.sh train ./dataset/experiments/walk-resume \
  --resume ./dataset/models/trained/test2/model_2000.pt
```

`6000` 是目标总迭代数，因此这次再跑 4000 次，日志从 2001 开始，最终保存
`model_6000.pt`。续训恢复网络、观测归一化统计量、Adam 状态（含学习率）和课程表进度；
任务必须与原训练相同。示例用新目录保存，方便保留原实验。
新权重保存实际环境步数；旧权重从归一化累计样本数恢复课程表。
PPO 数据集显式声明每轮 batch 数，避免 Lightning 额外采样后丢弃 rollout。
仿真状态和随机数状态没有存进旧 checkpoint，续训会重置环境，不能逐步重现不中断的训练。
目前 `--resume` 仅用于 `train_v3_ppo.py`。

前滚翻任务额外启用 `roulade_neck_return` 惩罚：累计翻滚角度在 260°～330° 之间
逐渐启用，并要求本回合曾出现头顶触地；约束头颈回到默认站立姿态，减少翻完后持续后仰。
权重在 `code/env.py` 的 `configure_roulade_head_return()` 中设置，初始为 `-1.0`。
修改后需要重新训练或续训，已有权重的动作不会因播放时换了奖励而改变。例如：

```bash
# 在原前滚翻权重上额外训练 1000 次，新奖励自动生效
./continue.sh ./dataset/models/trained/qiangunfan/model_5000.pt 1000

# 或从头训练，保存到新目录
RL_DUCK_TASK=Mjlab-Roulade-Flat-MicroDuck RL_DUCK_NUM_ENVS=512 \
  ./run.sh train ./dataset/models/trained/qiangunfan-head-return
```

播放和录像会从 checkpoint 读取任务类型。速度任务默认给 `+0.3 m/s` 的固定前进指令，
`+x` 为鸭嘴方向。训练同时学习前进、后退、侧移与转向；设置 `RL_DUCK_FORCE_CMD=''`
可恢复随机指令。例如 `RL_DUCK_FORCE_CMD='' ./play.sh 权重路径`；也可用
`RL_DUCK_FORCE_CMD='lin_vel_x=-0.3,lin_vel_y=0,ang_vel_z=0'` 检查后退。
旧 checkpoint 的 `face_forward` 字段无需修改，这些策略输入仍然是机体坐标下的速度。

## 换任务只改一行

`code/env.py` 顶部：

```python
_DEFAULT_TASK = "Mjlab-Velocity-Flat-MicroDuck"   # 换成下面任意一个 task id
_DEFAULT_NUM_ENVS = 4096                          # 并行环境数；实测甜点是 8192
```

批量跑（一台机器多个任务）时用环境变量按进程覆盖，不必改文件：
`RL_DUCK_TASK` / `RL_DUCK_NUM_ENVS` / `RL_DUCK_MAX_ITERATIONS` / `RL_DUCK_CHECKPOINT`。

可选任务用 `uv run python code/env.py` 打印（上游注册了 33 个：13 个平地主任务，
外加碎石地与带齿隙的孪生版）。
结果目录与权重目录都从 `TASK` 派生，所以换任务不会覆盖上一个任务的产物。
**同一个任务的多次训练要靠文件名区分** —— 三个算法都训 velocity-flat，
所以关键帧、并行图、候选定格的文件名里都带训练名与取样密度（见 `run_label()`）。

## 目录

| 路径 | 里面是什么 |
|---|---|
| `code/env.py` | **唯一与机器人有关的文件**：按 `TASK` 取环境配置，补充前滚翻头颈回正奖励，拆 actor / critic 观测 |
| `code/model.py` | `ActorCritic`（高斯 actor + critic + 在线观测归一化）与 GAE 工具，三个版本共用 |
| `code/train_v1_reinforce.py` | REINFORCE：策略梯度 + 常数基线 |
| `code/train_v2_a2c.py` | A2C：加 critic 基线 + GAE |
| `code/train_v3_ppo.py` | PPO：加 clip + 多轮 minibatch 复用 + 按 KL 自适应学习率 |
| `run.sh` / `play.sh` / `record.sh` | 训练并指定保存目录、播放权重、录制视频 |
| `continue.sh` | 输入权重和额外轮次，继续训练并保存到原文件夹 |
| `code/rollout.py` | 统一口径评测（确定性动作、16 环境 × 400 步）+ 录像 |
| `code/render_gallery.py` | 并行仿真图、单动作关键帧序列、开篇拼图 |
| `code/plot_reward_curves.py` | 三级阶梯的对照曲线 |
| `<RL_DUCK_RESULT_ROOT>/<task-slug>/` | 每个任务的 json / 曲线 / 关键帧 |
| `code/render_delivery.py` | 交付件的重出入口：一个动作一行，写清权重与机位 |
| `code/collect_delivery.py` | 交付清单：声明交付件是什么，按声明收件 |

三份训练脚本都是同一个 Lightning 结构：在线采样的 `IterableDataset` →
`LightningDataModule` → 算 loss 的 `LightningModule` → `trainer.fit(model, data)`。
**版本之间的差异就是知识点**，横向对照着读。算法超参数写在第一次用到它的地方；
保存目录通过 `--save-dir` 指定。

## 环境与外部依赖

环境是这个仓自己的一套（`~/.venv/rl_duck`），刻意与其他项目分开：这里钉
mjlab 1.3.0 + torch 2.9.1，装不进别处那套 mjlab 1.4 + torch 2.8.0 的环境。

机器人模型、任务配置、BAM 执行器模型、域随机化都来自
[`pollen-robotics/microduck_rl`](https://github.com/pollen-robotics/microduck_rl)（Apache-2.0），
在 `pyproject.toml` 里**钉了具体 commit**装进来。**训练器是我们自己写的** ——
不走上游那套 rsl_rl，因为三份脚本的 diff 才是这份讲义要讲的东西。

训练时 `--save-dir` 指定目录优先；未指定时权重落 `RL_DUCK_CKPT_ROOT` 下的训练名子目录
（默认 `$DATASETS_ROOT/models/trained/rl_duck/<训练名>/`），不进 git。
训练记录走 W&B 离线模式，事后 `wandb sync`。
出图字体从 `XBOTICS_FIG_FONT` 取，取不到就报错停下 —— 回落系统字体会让图看着渲出来了
但字体不对，而且不报错。

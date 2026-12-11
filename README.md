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

前滚翻的奖励在 `code/env.py` 的 `configure_roulade_rewards()` 中配置，防止用踱步、
回摆或起伏替代完整动作：

- **起手连续反馈**：从 0° 开始支付新的最大前倾角，去掉原来的 30° 奖励空窗。
  `roulade_tuck` 奖励头颈向收头姿态靠近，`roulade_head_approach` 奖励前倾时头部降低且
  头顶朝地；两项只为超过本回合历史最佳质量的改善付分，出生姿态作为基线，保持、
  往返或悬停不反复得分。按权重计，两项每回合分别最多支付 0.5 和 1。
- **几何转角与里程碑**：向前需要接地且保持翻滚平面，回摆始终扣回，不能利用离地或
  侧倾关掉回摆计数。已领取的角度不能再次领取，整圈进度奖励仍封顶为 8。
  真实头顶支撑再支付一次 2 分，从站立经过倒立支付一次 1 分；课程出生不领已有里程碑。
  170° 之前的课程出生也必须真实取得头顶支撑，170° 及之后才保留恢复课程的预置支撑。
- **支撑与起身**：头部支撑奖励只随新的转角前沿支付；末段上升奖励只随新高度支付。
  翻到末段后又倒回起点，不能继续领取落地正奖励。
- **完成判定**：从站立出发、头顶支撑、经过倒立、净前滚转角至少 330°，再在站立高度
  附近双脚触地，躯干倾斜不超过 15°、线速度不超过 0.06 m/s、角速度不超过 1 rad/s、
  头颈回到默认姿态附近，并连续稳定 0.3 秒，才算成功。每回合完成奖金为 3，
  未完成每秒扣 0.5。课程中途出生只计恢复成功，不计从站立完成前滚翻。
- **起身与回正**：保留 260°～330° 的落地渐变门限，以及按高度启用的头颈回正惩罚
  `roulade_neck_return`（权重 `-1.0`）。落地阻尼 `arrival_damping` 也必须经过头顶支撑、
  进入末段才启用，避免后期课程在站立起手时惩罚前倾。
- **先学动作再约束质量**：移除按 1500/2500/3000 轮自动加强的平滑惩罚和质心随机化课程。
  动作变化代价在起手阶段等效权重为 `-0.02`，随末段门限增加到 `-0.1`；扭矩变化代价
  只在末段启用。躯干与头部质心随机化固定为 ±3 mm，站立/中途出生保持 50%/50%。
  当前配置用于动作探索，后续仿真到实物部署仍需另行验证随机化与动作质量。
- **数值保护**：惩罚原始值通常限制在 ±100，垂直加速度项限制在 ±1000，并记录裁剪事件。
  超出宽松物理范围的速度、动作或高度会终止回合，异常步不领正奖励，并支付一次 2 分
  终止代价；这些保护用于抑制异常样本，不能替代追查仿真失稳的根因。

PPO 的 `metrics.jsonl` 和 W&B 同时记录 `roulade/standing_success_rate`、
`roulade/head_contact_rate`、`roulade/mean_max_angle_deg`，以及两类出生的回合数和
`roulade/recovery_success_rate`。统计范围是本轮采样中结束的回合；某类没有结束回合时
只记录该类样本数为零，省略对应的比率。判断是否学会完整动作应看站立起点成功率。
新增 `roulade/reward_clipped_rate`（发生过惩罚裁剪的回合占比）与
`roulade/invalid_state_rate`（异常状态终止回合占比），排查数值尖峰时应同时观察。
新前滚翻 checkpoint 的 `training_settings.roulade_reward_version` 为 `2`，便于区分奖励版本。

修改奖励需要重新训练或续训，已有权重的动作不会因播放时换了奖励而改变。
`qian/model_3000.pt` 所属旧实验未学会完整动作，并出现过严重数值尖峰，这次建议从头训练。
同步到服务器后，先验证奖励计算与环境，再开始训练；通过测试不等于已经验证训练收敛：

```bash
./run.sh python -m pytest tests/test_roulade_rewards.py tests/test_ppo_resume.py -q
```

可使用新目录保留对照；如果继续使用 `qian/`，先结束旧进程、另存要保留的实验产物，
清空旧 `metrics.jsonl`，避免混合两版奖励的训练曲线：

```bash
RL_DUCK_TASK=Mjlab-Roulade-Flat-MicroDuck RL_DUCK_NUM_ENVS=8192 RL_DUCK_MAX_ITERATIONS=3000 \
  ./run.sh train ./dataset/models/trained/qian

# 新奖励同版的 checkpoint 可续训，例如从 1000 次继续到 3000 次
./continue.sh ./dataset/models/trained/qian/model_1000.pt 2000
```

前滚翻录像评测固定从站立开始，避免混入已经翻了半圈的课程出生。
同名 JSON 中的 `roulade_evaluation` 记录完整回合的成功率、头顶支撑率、平均最大转角；
至少录完一个 5 秒回合才有结果，未完成任何回合时这些统计为 `null`。
成功率用于判断是否完成动作，奖励分项用于定位问题；仍需结合视频检查动作质量。
新奖励下的分数不能直接与旧训练曲线比较。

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
| `code/env.py` | **唯一与机器人有关的文件**：按 `TASK` 取环境配置，配置前滚翻几何进度、防刷分与站稳判定，拆 actor / critic 观测 |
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

### 行走的航向与路线跟踪

`Mjlab-Velocity-Flat-MicroDuck` 现在在原有速度跟踪外，增加相对参考路线的航向、横向跟踪奖励（各 0.5）。参考朝向按原始转弯速度积分，参考位置按原始平移速度积分；回合重置时重新建立参考，指令重采样时保持连续。控制器把航向误差和横向误差转换成速度纠偏，观测仍为 61 维，旧行走权重可以直接评测。纠偏上限为 0.6 rad/s 和 0.06 m/s，转弯时关闭横向纠偏与横向奖励。速度跟踪奖励对应纠偏后的速度指令，路线奖励对应原始参考。

行走头部目标固定为零，禁用头部随机目标课程，增加颈部动作变化和关节速度惩罚。设置 `RL_DUCK_FORCE_CMD` 时关闭随机站立、前进专用、原地转向等指令覆盖及站立概率课程。训练随机行走时请取消该变量：`unset RL_DUCK_FORCE_CMD`。这些改动只对标准平地行走启用（固定指令覆盖修复适用于使用这些采样分支的任务）。

训练命令仍可使用：

```bash
unset RL_DUCK_FORCE_CMD
RL_DUCK_TASK=Mjlab-Velocity-Flat-MicroDuck RL_DUCK_NUM_ENVS=8192 RL_DUCK_MAX_ITERATIONS=3000 ./run.sh train ./dataset/models/trained/walk-route
```

建议用新目录保留旧实验；新奖励下的回报与旧训练不直接可比。旧权重可评测不代表已经学会新目标，效果需要长时间行走和转弯评测确认。

# Wheel-Legged VMC RL in Isaac Lab (6-DoF WL + DreamWaQ / HIMLoco + MuJoCo Sim2Sim)

> 本仓库基于 [SCUTRobotLab/wheeled-legged_RL](https://github.com/scutrobotlab/wheeled-legged_RL) 与 [clearlab-sustech/Wheel-Legged-Gym](https://github.com/clearlab-sustech/Wheel-Legged-Gym) 扩展，保留全部原版 V14 任务不变，完整构建了 **6-DoF 轮足机器人 (`wl`) 的 VMC 强化学习训练、算法根因排障与跨引擎 MuJoCo Sim2Sim 验证闭环**。
> 配套独立 MuJoCo + ONNX Runtime 验证套件见 [CountryRat/wheelbipe_ros2_sim2sim (`wl_sim2sim/`)](https://github.com/CountryRat/wheelbipe_ros2_sim2sim)。

---

## 核心工程与算法成果

1. **6-DoF 轮足 VMC 迁移与雅可比符号纠偏 (`wheelbipe_wl/vmc.py`)**
   - 定位并修正上游 `Wheel-Legged-Gym` VMC 解析雅可比中 `-t12` 首连杆符号错误（默认左腿位姿下原式给 `0.40529`，真实导数为 `1.00210`），经 4096 组姿态中心差分校验最大误差 `1.24e-9`，满足虚功守恒。
   - 完成 **VMC vs Joint-PD** 同地形对照，通过回放定位 `JointPD` 高度误差 `+14.4 cm` 源自膝关节打满限幅的“踩高跷”过伸及 `2.8×` 更高力矩抖动。
2. **DreamWaQ PPO 潜变量重采样 Bug 定位与最小修复 (`ppo_dreamwaq.py` / `rollout_storage.py`)**
   - 原版 `PPODreamWaq.update()` 调用 `ActorCriticDreamWaq.act()` 时重新对 CENet VAE 潜变量采样，导致**冻结权重零更新下**仍有 `max|Δμ| = 0.204`、`ratio_std = 0.113`、`6.25%` 样本触发 PPO clip、策略 KL 高达 `6.12e-3`（高于自适应 LR 回升阈值 `5e-3`），使学习率在 `85.1%` 的迭代中被锁死于 `1e-5`，策略退化为原地画圈（`+275°`）且 `+50 N` 侧推 `0/3` 倒地。
   - 实施最小修复（缓存并复用 rollout `actor_code`，`reuse_rollout_latent=True`）后，冻结权重重算 `ratio ≡ 1.000000`、`kl_mean = 6.01e-5`；在**同 `seed=42`、同 800 轮、同 `kl_weight=1.0`、零 DR** 严格对照下，训练回报提升 **`+86.2%`**，MuJoCo 12 组共享粗糙地形直行净位移由 `-0.15 m` 跃升至 **`+5.02 m`**（`max|dy| = 0.10 m`、航向误差 `1.7°`），`±50 / ±80 / +100 / +120 N` 侧推全由 `0/3` 升至 **`3/3`**。
3. **单变量低摩擦 DR 精准补强 (`Robotics-Wheelbipe-WL-VMC-Rough-FrictionDR-DreamWaQ-v0`)**
   - 通过跨引擎极端压测锁定修复版唯一可控短板：`μ = 0.20 / 0.25` 冰面 `0/3` 在 `0.5 s` 打滑摔倒。
   - 基于 4A 权重仅叠加单变量轮地摩擦随机化（`μ ∈ [0.22, 1.40]`）热启微调 500 轮（4.5 分钟），将 `μ = 0.20 / 0.25 / 0.30` 冰面全部救活至 **`3/3`**（稳跑 `5.23–5.32 m`），平地站立高度误差压至 **`2.5 mm`**，同时 `+120 N` 侧推与 `30 ms` 延迟保持 **`3/3`**。
4. **跨引擎高精度 Sim2Sim 验证（Isaac Lab ↔ MuJoCo 3.5.0 + ONNX Runtime）**
   - 160 帧离线对齐验证：整机质量误差 `2.69e-7 kg`、轮心位姿 `1.01e-6 m`、共享 Warp hfield `mj_ray` 误差 `3.92e-7 m`、观测/历史 `5.96e-7`、ONNX 输出 `1.55e-6`、200 Hz VMC 力矩 `1.91e-5 Nm`。

---

## 定量对比结果（MuJoCo 3.5.0 + ONNX Runtime，200 Hz 物理 / 100 Hz 策略）

### 1. DreamWaQ 潜变量重采样最小修复单变量对照（同 `seed=42`、800 轮、`kl_weight=1.0`、零 DR）

| 指标 | `DreamWaQ_old`（修复前） | **`DreamWaQ_4A`（仅修重采样）** | `HIM+VMC`（Step 2 参考） |
| --- | --- | --- | --- |
| 冻结权重零更新 `ratio_std` / `clip%` / `kl_mean` | `0.113` / `6.25%` / `6.12e-3` | **`0.000` / `0.00%` / `6.01e-5`** | — |
| 训练 LR 锁死 `@1e-5` 占比 / 最终 `Train/mean_reward` | `85.1%` / `82.19` | **`16.6%` / `153.04 (+86.2%)`** | `57.4%` / `124.75` |
| 12 组共享粗糙地形直行净位移 `dx`（目标 `5.0 m`） | `-0.15 m`（原地画圈 `+274.8°`） | **`+5.02 m`** | `+3.11 m` |
| 全程最大横向偏离 `max\|dy\|` / 终点航向误差 `\|yaw\|` | `0.51 m` / `85.1°` | **`0.10 m` / `1.7°`** | `1.44 m` / `47.8°` |
| 速度 `vx_RMSE` / 偏航 `wz_RMSE` | `0.383 m/s` / `0.875 rad/s` | **`0.059 m/s` / `0.018 rad/s`** | `0.162 m/s` / `0.126 rad/s` |
| `+50 N` / `-50 N` / `+70 N` 侧推存活（零推扰训练） | `0/3` / `0/3` / `0/3` | **`3/3` / `3/3` / `3/3`**（恢复 `0.02–0.26 s`） | `3/3` / `3/3` / `3/3` |

![Step 4A DreamWaQ Ablation](docs/assets/step4a_dreamwaq_ablation.png)

### 2. 单变量低摩擦 DR 补强与全项回归（`DreamWaQ_4A` vs `DreamWaQ_FricDR`）

| 测试场景 | `DreamWaQ_4A`（零 DR） | **`DreamWaQ_FricDR`（单加 `μ∈[0.22,1.40]` +500 轮）** |
| --- | --- | --- |
| 未见极限冰面 `μ = 0.20` / 冰面 `μ = 0.25` / 湿滑 `μ = 0.30` | `0/3 (0.50 s)` / `0/3 (0.57 s)` / `2/3 (4.70 s)` | **`3/3 (+5.23 m)` / `3/3 (+5.30 m)` / `3/3 (+5.32 m)`** |
| 平地站立高度误差 `h_RMSE` / 12 组缓坡 `h_RMSE` | `6.9 mm` / `12.2 mm` | **`2.5 mm` / `9.2 mm`**（`dx=+5.28 m`, `max\|dy\|=0.36 m`） |
| 极端侧推 `±80 N / +100 N / +120 N` | 全部 `3/3`（恢复 `0.13–0.28 s`） | **全部 `3/3`**（恢复 `0.00–0.43 s`） |
| 极端延迟 `20 ms / 30 ms` | `3/3` / `3/3`（`30 ms` `vx=0.202`） | **`3/3` / `3/3`**（`30 ms` **`vx=0.120`**） |
| 未见高难地形（下台阶 / `±6.5 cm` 离散方块 / `20%` 陡坡 / `11 cm` 碎石） | 全过（`dx = +3.45..+3.84 m`） | **全过**（`dx = +3.59..+3.96 m`） |

![Step 4D Friction DR Summary](docs/assets/step4d_friction_dr_summary.png)

### 3. MuJoCo 双视角（Side + Top）综合对比分镜预览

![Step 4 Showcase Storyboard](docs/assets/step4_final_showcase_preview.jpg)

> **已知边界与说明**：上述消融基于 `seed=42` 单训练 seed（含冻结权重确定性复现）；当前任务面向贴地巡航与抗扰，未设计主动起跳指令/腾空奖励，因此高于 `~0.6 × 轮半径 (6.75 cm)` 的垂直高台阶不可直接纯滚动爬越。

---

## WL 任务列表与快速复现

| Gym Task ID | 说明 |
| --- | --- |
| `Robotics-Wheelbipe-WL-VMC-Flat-v0` | Step 1：平地 VMC + 标准 PPO |
| `Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0` | Step 2：RM 粗糙地形 + VMC + HIMLoco |
| `Robotics-Wheelbipe-WL-VMC-Rough-DreamWaQ-v0` | Step 2/4A：RM 粗糙地形 + VMC + DreamWaQ（已内置 `reuse_rollout_latent=True` 修复） |
| `Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0` | Step 2：同地形 Joint-PD 消融对照（`use_vmc=False`） |
| `Robotics-Wheelbipe-WL-VMC-Rough-FrictionDR-DreamWaQ-v0` | Step 4D：单变量轮地摩擦 DR（`μ∈[0.22,1.40]`）热启微调任务 |
| `Robotics-Wheelbipe-WL-VMC-Hard-DreamWaQ-v0` | Step 4C：高难课程地形（台阶/离散障碍/陡坡/碎石）+ 全套 DR 框架 |

```bash
# 1. 运行算法与冻结权重 PPO ratio=1 单元测试
python scripts/utils/check_wl_step2.py --mode check_alg --headless

# 2. 训练修复版 DreamWaQ+VMC（Step 4A，800 轮）
python scripts/rsl_rl/train.py \
  --task Robotics-Wheelbipe-WL-VMC-Rough-DreamWaQ-v0 \
  --num_envs 1024 --max_iterations 800 --seed 42 --headless

# 3. 热启单变量低摩擦 DR 微调（Step 4D，500 轮）
python scripts/rsl_rl/train.py \
  --task Robotics-Wheelbipe-WL-VMC-Rough-FrictionDR-DreamWaQ-v0 \
  --num_envs 1024 --max_iterations 500 --seed 42 --headless \
  --checkpoint <path_to_step4a_model_799.pt>
```

---

## 原版上游说明（SCUTRobotLab / wheeled-legged_RL）

# wheeled-legged_RL

26 赛季轮腿步兵强化学习训练仓库。基于 **Isaac Sim + Isaac Lab + RSL-RL** 的轮腿（wheelbipe）机器人强化学习训练代码。

包含：

- **任务**：Wheelbipe V14 系列平地 / 粗糙地形任务（含 Play 配置）
- **算法**：普通 PPO、[DreamWaQ](https://github.com/Manaro-Alpha/DreamWaQ)、HIMLoco（HIM）、NP3O（BarlowTwins）
- **状态机**：腾空-落地状态机（airborne / jump_takeoff / step_up / stair）、小陀螺平移模式
- **脚本**：训练、play（键盘控制 / 实时可视化 / 速度轨迹录制）、环境列表
- **预训练模型**：`pretrained/` 下的示例权重

## Features

本软件面向轮腿（wheelbipe）机器人的强化学习训练与部署，主要功能：

- **多任务训练**：Wheelbipe V14 系列平地 / 粗糙地形训练与 Play 任务（见 [Available Tasks](#available-tasks)）。
- **多种 RL 算法**：内置 PPO、DreamWaQ（隐式地形想象）、HIMLoco（历史轨迹估计）、NP3O（BarlowTwins + 安全约束）。
- **状态机**：腾空-落地状态机（airborne / jump_takeoff / step_up / stair）与小陀螺平移模式。
- **训练 / 推理脚本**：一键训练（`train.py`）、键盘控制 play（`play.py --keyboard`）、实时可视化（`--plot`）。
- **效果分析**：速度 / reward 轨迹录制，导出 CSV 与交互式 HTML。
- **部署导出**：策略导出为 TorchScript（`.pt`）/ ONNX，便于实机部署。
- **预训练模型**：`pretrained/` 下提供示例权重。

## Environment & Dependencies

### 软件环境

| 环境 | 版本 |
| --- | --- |
| Ubuntu 22.04 | Isaac Sim 4.5 / Isaac Lab 2.1.0 |
| Ubuntu 24.04 | Isaac Sim 5.1 / Isaac Lab 2.3.x |
| Python | 3.11 |
| PyTorch | 2.7.0+cu128 |
| CUDA | 12.8 |

### 硬件环境（实测）

| 硬件 | 规格 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti（16 GB 显存） |
| CPU | AMD Ryzen 5 9600X |

> 最低要求：支持 CUDA 的 NVIDIA GPU（≥ 8 GB 显存）。

### 依赖仓库

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- 本仓库 `source/agent_world`、`source/agent_tasks`、`source/agent_rl`（可编辑安装）

## Installations

### 1. Isaac Sim

- [Workstation Installation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html)（推荐）

### 2. Isaac Lab

- [Installation using Isaac Sim Pre-built Binaries](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/binaries_installation.html)

建议先浏览 Isaac Lab 官方教程。

### 3. Repo Installation

建议在 conda 环境中安装，运行仓库脚本 / 导入模块 / 排查依赖前先 `conda activate <env>`。

```bash
python -m pip install -e source/agent_world -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install -e source/agent_tasks -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install -e source/agent_rl -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **注意**：`env.py` 内部会 `import scripts.utils.velocity_trace_html`，因此请在**仓库根目录**下运行脚本（或把仓库根目录加入 `PYTHONPATH`），否则会报 `ModuleNotFoundError: No module named 'scripts'`。

## Usage

### List RL tasks

```bash
python scripts/list_envs.py
```

### Environment visualisation

```bash
python scripts/view_robot.py --task=<task_name> --num_envs=1 --device=cpu

# V14 rough play 可视化
python scripts/view_robot.py --task=Robotics-Wheelbipe-V14-Rough-Play-v0 --num_envs=1
```

### Train

```bash
python scripts/rsl_rl/train.py --task=<task_name> --num_envs=4096 --max_iterations=20000 --device=cuda:0 --headless
```

### Play

```bash
# 基础模式
python scripts/rsl_rl/play.py --task=<task_name> --num_envs=16 --checkpoint=<model_path>

# 键盘控制（W/S/A/D 控制，Z/X 调高度，Q 触发跳跃）
python scripts/rsl_rl/play.py --task=<task_name> --num_envs=1 --checkpoint=<model_path> --keyboard

# 实时数据可视化（需要 matplotlib）
python scripts/rsl_rl/play.py --task=<task_name> --num_envs=1 --checkpoint=<model_path> --keyboard --plot

# V14 rough play 推荐查看命令
python scripts/rsl_rl/play.py --task=Robotics-Wheelbipe-V14-Rough-Play-v0 --num_envs=1 --checkpoint=<model_path> --keyboard
```

### Record V14 rough speed/reward curves

`WheelbipeV14RoughEnvCfg_v1_Play` 中已启用 `velocity_trace_cfg`，会在 play 时自动选择指定地形中的一个 agent，记录速度、高度和当前配置下的 reward contribution，并导出 CSV 与交互式 HTML。

```bash
# 录制 10s 速度轨迹；环境步长为 0.02s，因此 10s 对应 --max_steps=500
python scripts/rsl_rl/play.py \
  --task=Robotics-Wheelbipe-V14-Rough-Play-v1 \
  --num_envs=64 \
  --checkpoint=<model_path> \
  --device=cuda:0 \
  --headless \
  --max_steps=500
```

输出文件默认在 `logs/debug/` 下，文件名自动带时间戳和 pid：

```text
logs/debug/rough_v1_play_velocity_trace_<timestamp>_pid<pid>.csv
logs/debug/rough_v1_play_velocity_trace_<timestamp>_pid<pid>.html
```

记录列包括：

- 基础信息：`sim_time_s`、`episode_time_s`、`env_id`、`terrain`、`airborne`
- 速度：`cmd_x/cmd_y/cmd_yaw`、`vel_x_b/vel_y_b/yaw_rate_b`
- 高度：`height_cmd`、`height_obs`、`height_relative`、`height_reward_ref`
- reward：`reward_total` 和所有 `reward_<term>` 列

HTML 会把速度/角速度、高度和 reward heatmap 分成三块展示；鼠标 hover 联动所有图表。也可以从 CSV 离线重新导出：

```bash
python scripts/utils/export_velocity_trace_html.py \
  logs/debug/rough_v1_play_velocity_trace_<timestamp>_pid<pid>.csv
```

高度观测可选裁剪，默认关闭，配置项为 `height_obs_clip_enabled` 和 `height_obs_clip_range`。更多实现说明见 `scripts/utils/velocity_trace_html.py` 与 `WheelbipeV14RoughEnvCfg_v1_Play.velocity_trace_cfg`。

## Available Tasks

| 任务 | 说明 |
| --- | --- |
| `Robotics-Wheelbipe-V14-Flat-v0` | 平地 PPO |
| `Robotics-Wheelbipe-V14-Flat-v1` | 平地 PPO + 落地预训练 |
| `Robotics-Wheelbipe-V14-Flat-v2` | 平地 PPO + 小陀螺平移 |
| `Robotics-Wheelbipe-V14-Flat-Play-v0` | 平地 PPO Play |
| `Robotics-Wheelbipe-V14-Flat-Play-v2` | 平地 PPO + 小陀螺平移 Play |
| `Robotics-Wheelbipe-V14-Rough-v0` | 粗糙地形 PPO + 小陀螺 |
| `Robotics-Wheelbipe-V14-Rough-v1` | 粗糙地形 PPO + 跑场 |
| `Robotics-Wheelbipe-V14-Rough-Play-v0` | 粗糙地形 PPO + 小陀螺 Play |
| `Robotics-Wheelbipe-V14-Rough-Play-v1` | 粗糙地形 PPO + 跑场 Play |
| `Robotics-Wheelbipe-V14-Flat-DreamWaQ-v0` | 平地 DreamWaQ |
| `Robotics-Wheelbipe-V14-Flat-DreamWaQ-Play-v0` | 平地 DreamWaQ Play |
| `Robotics-Wheelbipe-V14-Flat-HIM-v0` | 平地 HIMLoco（HIM） |
| `Robotics-Wheelbipe-V14-Flat-HIM-Play-v0` | 平地 HIMLoco Play |
| `Robotics-Wheelbipe-V14-Flat-NP3OBarlow-v0` | 平地 NP3O（BarlowTwins） |
| `Robotics-Wheelbipe-V14-Flat-NP3OBarlow-Play-v0` | 平地 NP3O Play |

## Algorithms

- **PPO**（common）：`source/agent_rl/agent_rl/rsl_rl/`
- **DreamWaQ**：`algorithms/ppo_dreamwaq.py` + `modules/actor_critic_dreamwaq.py` + `runners/on_policy_runner_dreamwaq.py`
- **HIMLoco（HIM）**：`algorithms/ppo_him.py` + `modules/actor_critic_him.py` + `modules/him_estimator.py`
- **NP3O（BarlowTwins）**：`algorithms/np3o.py` + `modules/actor_critic_balowtwins.py`

## State Machines

位于 `source/agent_tasks/agent_tasks/direct/wheelbipe/state_machines/`，由 `manager/mdp/state_machine/` 驱动：

- **腾空-落地状态机**：`airborne.py` / `jump_takeoff.py` / `step_up.py` / `stair.py`
- **小陀螺平移模式**：平移状态下保持自旋、移动稳定

## Pretrained Examples

`pretrained/` 下提供示例权重（模型文件为 `.pt`，用 `torch.load` 可查看结构）。26 赛季机器人的预训练模型位于 `pretrained/26_infantry/`：

```bash
# 平地示例
python scripts/rsl_rl/play.py --task=Robotics-Wheelbipe-V14-Flat-Play-v0 --num_envs=1 --checkpoint=./pretrained/26_infantry/flat_and_rotation/<model>.pt --keyboard

# V14 rough play 查看
python scripts/view_robot.py --task=Robotics-Wheelbipe-V14-Rough-Play-v0 --num_envs=1
```

## Project Structure

```
wheeled-legged_RL/
├── source/
│   ├── agent_world/                 # 机器人资产、地形、执行器
│   │   └── agent_world/
│   │       ├── actuators/           # 执行器（M3508、差速、学习速度）
│   │       ├── assets/              # 机器人描述（wheelbipe V13 / V14 / 25_v3）
│   │       └── terrains/            # 地形生成（高度场）
│   ├── agent_tasks/                 # 环境与任务定义
│   │   └── agent_tasks/
│   │       ├── direct/wheelbipe/    # wheelbipe 任务
│   │       │   ├── agents/          # RSL-RL PPO 配置
│   │       │   ├── state_machines/  # 状态机（airborne / jump / step_up / stair）
│   │       │   └── wheelbipe_V14/   # V14 任务（env / env_cfg / cfg_utils）
│   │       └── manager/mdp/         # 观测 / 奖励 / 事件 + 状态机 + 地形管理器
│   └── agent_rl/                    # RL 算法与 runner
│       └── agent_rl/rsl_rl/
│           ├── algorithms/          # PPO / DreamWaQ / HIM / NP3O
│           ├── modules/             # actor-critic、估计器、VQ-VAE、policy
│           ├── runners/             # on-policy runner（含各算法变体）
│           ├── storage/             # rollout 存储
│           └── env/                 # 向量化环境封装
├── scripts/                         # 训练 / play / 可视化脚本
│   ├── rsl_rl/                      # train.py / play.py / cli_args / keyboard_controller
│   └── utils/                       # 速度轨迹可视化、实时绘图
├── pretrained/                      # 预训练模型权重
├── logs/                            # 训练日志、checkpoint、导出模型
├── THIRD_PARTY_NOTICES.md           # 第三方代码许可声明
└── LICENSE                          # MIT 许可证
```

| 目录 / 文件 | 用途 |
| --- | --- |
| `source/agent_world` | 机器人资产、地形生成器、执行器（Isaac Lab 世界层） |
| `source/agent_tasks` | 环境与任务定义、奖励函数、状态机、地形管理器 |
| `source/agent_rl` | RL 算法（PPO / DreamWaQ / HIM / NP3O）、runner、网络模块 |
| `scripts/rsl_rl/` | 训练与 play 入口脚本 |
| `scripts/utils/` | 速度轨迹可视化、实时绘图 |
| `pretrained/` | 预训练模型与参数 |
| `logs/` | 训练日志、checkpoint、导出的策略 |

## System Architecture & Data Flow

### 软硬件系统框图

```mermaid
flowchart TB
    subgraph HW["机器人硬件"]
        ACT["轮 / 腿执行器"]
        SENS["IMU / 编码器"]
        CTRL["控制器 / 上位机"]
    end

    subgraph TRAIN["仿真训练"]
        SIM["Isaac Sim"] --> ENV["Isaac Lab 环境（agent_tasks）"]
        ENV <--> ALG["RL 算法（agent_rl）"]
        ALG --> CKPT["策略权重（.pt）"]
    end

    subgraph DEPLOY["实机部署"]
        CKPT --> INF["推理（.pt / .onnx）"]
        INF --> CTRL
        CTRL --> ACT
        SENS --> CTRL
    end
```

### 训练数据流

```mermaid
flowchart LR
    OBS["观测 obs"] --> POL["策略网络 policy"]
    POL --> A["动作 action"]
    A --> E["环境 / 机器人"]
    E --> R["奖励 reward"]
    R --> BUF["Rollout 存储"]
    BUF --> UPD["PPO 更新"]
    UPD --> POL
```

## Software Architecture

```mermaid
flowchart TB
    subgraph APP["应用层"]
        TRAIN["train.py"]
        PLAY["play.py"]
    end
    subgraph ALG2["算法层"]
        PPO["PPO / DreamWaQ / HIM / NP3O"]
        RUN["OnPolicyRunner"]
        MOD["actor-critic / 估计器"]
    end
    subgraph ENV3["环境层"]
        TASK["agent_tasks：任务 / 状态机"]
        WORLD["agent_world：资产 / 地形 / 执行器"]
    end
    subgraph BASE["基础设施层"]
        ISL["Isaac Lab"]
        ISS["Isaac Sim"]
    end
    TRAIN --> PPO
    PLAY --> RUN
    PPO --> RUN
    RUN --> MOD
    RUN --> TASK
    TASK --> WORLD
    WORLD --> ISL
    ISL --> ISS
```

## RoadMap

- [ ] Sim2Real 实机部署与调参（域随机化、系统辨识）
- [ ] 支持更多地形与任务（斜坡、楼梯、复杂粗糙地形）
- [ ] 更多 RL 算法与基线（PPO 变体、RMA 等）
- [ ] 训练性能优化（多 GPU、混合精度）
- [ ] 自动化评测与报告（定量指标、可视化）
- [ ] 文档与教程完善（原理详解、视频演示）

## Citation

If you find this project useful in your research, please consider citing:

```
@software{wheeled_legged_rl2026,
  author = {Zhang, Zhirui and Cui, Yu},
  title = {wheeled-legged_RL: Reinforcement Learning for Wheeled-legged Robots},
  url = {https://github.com/scutrobotlab/wheeled-legged_RL},
  year = {2026}
}
```

## Acknowledgements

This project uses or derives from the following open-source projects. We are grateful to their authors. License terms of third-party code are listed in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

- [Isaac Sim](https://developer.nvidia.com/isaac-sim)
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- [legged_gym](https://github.com/leggedrobotics/legged_gym)
- [HIMLoco](https://github.com/InternRobotics/HIMLoco)
- [DreamWaQ](https://github.com/Manaro-Alpha/DreamWaQ)
- [ddt_rl_isaacgym](https://github.com/DDTRobot/ddt_rl_isaacgym)

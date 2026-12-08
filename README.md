# Wheel-Legged VMC RL in Isaac Lab

面向 **6-DoF 轮足机器人 (`wl`)** 的强化学习训练与算法验证仓库。基于 **Isaac Sim 5.1 + Isaac Lab 0.47.2 + RSL-RL** 构建 200 Hz 虚拟模型控制（VMC）与 100 Hz 策略闭环，完成上游 VMC 雅可比符号纠偏、DreamWaQ PPO 潜变量重采样 bug 定位与修复、单变量低摩擦域随机化补强，并与独立 MuJoCo + ONNX Runtime Sim2Sim 仓 [wheelbipe_ros2_sim2sim](https://github.com/CountryRat/wheelbipe_ros2_sim2sim) 形成端到端跨引擎验证闭环。

![Step 4 MuJoCo Dual-View Showcase](docs/assets/step4_final_showcase_preview.jpg)

---

## 前置环境与支持范围（实测）

| 项目 | 实测配置 |
| --- | --- |
| 操作系统 | Ubuntu 22.04 x86_64 |
| GPU / 驱动 | NVIDIA RTX 5070 Ti（12 GB），Driver `580.196.07`（595 驱动在 Isaac Sim 5.1 GUI 下存在兼容问题） |
| Python / PyTorch | Python `3.11` / PyTorch `2.7.0+cu128`（CUDA 12.8） |
| 仿真与 RL 框架 | Isaac Sim `5.1.0` / Isaac Lab `0.47.2` / `rsl-rl-lib 3.0.1` |
| 跨引擎验证 | MuJoCo `3.5.0` / ONNX Runtime `1.20.0`（见配套 [Sim2Sim 仓](https://github.com/CountryRat/wheelbipe_ros2_sim2sim)） |
| 策略与控制合同 | 27D 本体观测 / 135D 5 帧历史 / 65D 特权 critic → 6D 动作（100 Hz 策略 + 200 Hz VMC/Joint-PD） |

---

## 核心工程架构

```mermaid
flowchart LR
    A[27D 本体观测 × 5 帧历史<br/>135D policy_hist] --> B[CENet / HIM Estimator<br/>速度 + 16D 隐变量估计]
    B --> C[Actor MLP<br/>100 Hz 6D 虚拟腿/轮目标]
    C --> D[200 Hz 修正解析 VMC<br/>J^T 映射 + 力矩限幅]
    D --> E[Isaac Lab PhysX / MuJoCo]
    E -->|65D 特权状态 + 7×5 高度图| F[Asymmetric Critic<br/>仅训练期使用]
```

### 核心代码模块

| 模块路径 | 核心职责与改动 |
| --- | --- |
| `source/agent_world/.../assets/wheelbipe_wl.py` | 6-DoF WL 机器人资产与连续轮关节 URDF 封装 |
| `source/agent_tasks/.../wheelbipe_wl/vmc.py` | 批处理 200 Hz VMC 运动学与**修正解析雅可比**（修复上游 `-t12` 首连杆符号错误，4096 姿态中心差分误差 `1.24e-9`） |
| `source/agent_tasks/.../wheelbipe_wl/env.py` & `env_cfg.py` | `DirectRLEnv` 闭环、VMC / Joint-PD 切换、5 帧历史、特权高度图、课程地形与单变量 DR 开关 |
| `source/agent_tasks/.../wheelbipe_wl/terrains_cfg.py` | RM 粗糙地形（缓坡/碎石）与高难课程地形（台阶/离散障碍/陡坡）配置 |
| `source/agent_rl/.../algorithms/ppo_dreamwaq.py` | **核心修复**：`reuse_rollout_latent=True` 复用 rollout 缓存潜变量，消除 PPO 概率比畸变与 LR 锁死；跳过全 done minibatch 的 VAE 更新 |
| `source/agent_rl/.../modules/him_estimator.py` | 可配置 `vel_slice` / `next_obs_slice`，修复 WL 观测切片错位且保持原版 V14 兼容 |
| `scripts/utils/check_wl_step2.py` | VMC、HIM 切片、DreamWaQ 全 done 批次及**冻结权重 `ratio ≡ 1` 回归单测** |

---

## 核心技术成果与量化结果

> 下表闭环指标均在独立 **MuJoCo 3.5.0 + ONNX Runtime 1.20.0**（200 Hz 物理 / 100 Hz 策略）下测得；Isaac Lab ↔ MuJoCo 160 帧离线对齐误差：质量 `2.69e-7 kg`、轮位 `1.01e-6 m`、共享 Warp hfield `3.92e-7 m`、200 Hz VMC 力矩 `1.91e-5 Nm`。

### 1. DreamWaQ PPO 潜变量重采样修复（同 `seed=42`、800 轮、`kl_weight=1.0`、零 DR）

原版 `PPODreamWaq.update()` 在更新期对 VAE 潜变量重新采样，导致冻结权重零更新下仍有 `ratio_std = 0.113`、`6.25%` 触发 clip、`kl_mean = 6.12e-3`（高于自适应 LR 回升阈值 `5e-3`），学习率在 `85.1%` 的迭代中被锁死于 `1e-5`。复用 rollout 缓存的 `actor_code` 后：

| 指标 | 修复前 (`DreamWaQ_old`) | **仅修重采样 (`DreamWaQ_4A`)** | `HIM+VMC`（参考） |
| --- | --- | --- | --- |
| 冻结权重零更新 `ratio_std` / `clip%` / `kl_mean` | `0.113` / `6.25%` / `6.12e-3` | **`0.000` / `0.00%` / `6.01e-5`** | — |
| 训练 LR 锁死 `@1e-5` 占比 / 最终 `mean_reward` | `85.1%` / `82.19` | **`16.6%` / `153.04 (+86.2%)`** | `57.4%` / `124.75` |
| 12 组共享粗糙地形直行净位移 `dx`（目标 `5.0 m`） | `-0.15 m`（原地画圈 `+275°`） | **`+5.02 m`** | `+3.11 m` |
| 全程最大横向偏离 `max\|dy\|` / 航向误差 `\|yaw\|` | `0.51 m` / `85.1°` | **`0.10 m` / `1.7°`** | `1.44 m` / `47.8°` |
| `vx_RMSE` / `wz_RMSE` | `0.383 m/s` / `0.875 rad/s` | **`0.059 m/s` / `0.018 rad/s`** | `0.162 m/s` / `0.126 rad/s` |
| `+50 N` / `-50 N` / `+70 N` 侧推存活（零推扰训练） | `0/3` / `0/3` / `0/3` | **`3/3` / `3/3` / `3/3`**（恢复 `0.02–0.26 s`） | `3/3` / `3/3` / `3/3` |

![Step 4A DreamWaQ Ablation](docs/assets/step4a_dreamwaq_ablation.png)

### 2. 单变量轮地摩擦 DR 补强（`μ ∈ [0.22, 1.40]`，热启微调 +500 轮）

极端压测锁定 `DreamWaQ_4A` 的可控失败基线为低摩擦冰面（`μ = 0.20 / 0.25` 在 `0.5 s` 打滑摔倒）。仅叠加单变量轮地摩擦 DR 微调 500 轮（4.5 分钟）后，全项回归结果如下：

| 测试工况（MuJoCo，`10 s` / 高难 `7 s`） | `DreamWaQ_4A`（零 DR） | **`DreamWaQ_FricDR`（单加摩擦 DR）** |
| --- | --- | --- |
| 未见极限冰面 `μ = 0.20` / 冰面 `μ = 0.25` / 湿滑 `μ = 0.30` | `0/3 (0.50 s)` / `0/3 (0.57 s)` / `2/3 (4.70 s)` | **`3/3 (+5.23 m)` / `3/3 (+5.30 m)` / `3/3 (+5.32 m)`** |
| 平地站立 `h_RMSE` / 12 组缓坡 `h_RMSE` | `6.9 mm` / `12.2 mm` | **`2.5 mm` / `9.2 mm`**（`dx=+5.28 m`, `max\|dy\|=0.36 m`） |
| 极端侧推 `±80 N / +100 N / +120 N` | 全部 `3/3`（恢复 `0.13–0.28 s`） | **全部 `3/3`**（恢复 `0.00–0.43 s`） |
| 极端延迟 `20 ms / 30 ms` | `3/3` / `3/3`（`30 ms` `vx=0.202`） | **`3/3` / `3/3`**（`30 ms` **`vx=0.120`**） |
| 未见高难地形（下台阶 / `±6.5 cm` 离散方块 / `20%` 陡坡 / `11 cm` 碎石） | 全过（`dx = +3.45..+3.84 m`） | **全过**（`dx = +3.59..+3.96 m`） |

![Step 4D Friction DR Summary](docs/assets/step4d_friction_dr_summary.png)

> **VMC vs Joint-PD 消融结论**：同地形同预算下，`HIM+JointPD` 因膝关节持续打满限幅呈“踩高跷”过伸（`h_bias = +14.4 cm`，腿部力矩抖动为 VMC 的 `2.8×`，`10 ms` 延迟下偏航误差放大 `+117%`），验证了 VMC 在姿态高度控制与抗延迟上的优势。

---

## 快速开始

### 1. 安装依赖

先安装 [Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html) 与 [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/binaries_installation.html)，在对应的 Python 3.11 Conda 环境下安装本仓库三个本地包：

```bash
conda activate isaaclab
python -m pip install -e source/agent_world
python -m pip install -e source/agent_tasks
python -m pip install -e source/agent_rl
```

### 2. 运行核心单元测试（无需启动图形界面）

```bash
# 验证 VMC 雅可比、HIM 切片、DreamWaQ 全 done 跳过及冻结权重 PPO ratio=1 一致性
python scripts/utils/check_wl_step2.py --mode check_alg --headless
```

### 3. 训练与微调命令

```bash
# Stage 1 (Step 4A): 修复版 DreamWaQ + VMC（RM 粗糙地形，800 轮）
python scripts/rsl_rl/train.py \
  --task Robotics-Wheelbipe-WL-VMC-Rough-DreamWaQ-v0 \
  --num_envs 1024 --max_iterations 800 --seed 42 --headless

# Stage 2 (Step 4D): 从 Stage 1 权重热启单变量轮地摩擦 DR 微调（500 轮）
python scripts/rsl_rl/train.py \
  --task Robotics-Wheelbipe-WL-VMC-Rough-FrictionDR-DreamWaQ-v0 \
  --num_envs 1024 --max_iterations 500 --seed 42 --headless \
  --checkpoint logs/rsl_rl/wheelbipe_wl_vmc_rough_dreamwaq/<run_dir>/model_799.pt

# 其他已注册 WL 任务：
# - Robotics-Wheelbipe-WL-VMC-Flat-v0          (Step 1 平地 VMC + PPO)
# - Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0     (Step 2 RM 粗糙地形 HIMLoco)
# - Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0 (Step 2 Joint-PD 消融对照)
# - Robotics-Wheelbipe-WL-VMC-Hard-DreamWaQ-v0 (Step 4C 高难课程地形 + 全套 DR 框架)
```

---

## 已知边界与致谢

- **已知边界**：当前消融均为单训练 seed（`seed=42`，辅以冻结权重确定性机制复现）；当前任务面向贴地巡航与抗扰，未设计主动起跳指令与腾空奖励，因此高于 `~0.6 × 轮半径 (6.75 cm)` 的垂直立面台阶超出纯轮式滚动几何极限。
- **致谢与开源许可**：本仓库基于 [SCUTRobotLab/wheeled-legged_RL](https://github.com/scutrobotlab/wheeled-legged_RL)（MIT）扩展，机器人模型与 VMC 源自 [clearlab-sustech/Wheel-Legged-Gym](https://github.com/clearlab-sustech/Wheel-Legged-Gym)（BSD-3-Clause），算法参考 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)、[DreamWaQ](https://github.com/Manaro-Alpha/DreamWaQ) 与 [HIMLoco](https://github.com/InternRobotics/HIMLoco)。完整第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

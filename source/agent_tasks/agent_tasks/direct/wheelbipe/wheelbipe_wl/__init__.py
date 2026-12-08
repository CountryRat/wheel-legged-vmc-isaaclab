# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Gym task registrations for the SUSTech WL wheel-legged robot (Step 1 + Step 2)."""

import gymnasium as gym

from agent_tasks.direct.wheelbipe import agents

# Step 1: Flat-ground VMC + standard PPO baseline (preserved unchanged)
gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Flat-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLVmcFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcFlatPPORunnerCfg",
    },
)

# Step 2 (Flat interface validation): VMC + HIMLoco / DreamWaQ
gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Flat-HIM-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLEstimatorFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcFlatHIMPPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Flat-DreamWaQ-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLEstimatorFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcFlatDreamWaqPPORunnerCfg",
    },
)

# Step 2 (RM Rough terrain + paired ablation matrix):
# 1) Rough + HIM + VMC
gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLEstimatorRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcRoughHIMPPORunnerCfg",
    },
)

# 2) Rough + DreamWaQ + VMC
gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Rough-DreamWaQ-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLEstimatorRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcRoughDreamWaqPPORunnerCfg",
    },
)

# 3) Rough + HIM + JointPD (use_vmc=False paired control)
gym.register(
    id="Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLJointPDRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLJointPDRoughHIMPPORunnerCfg",
    },
)

# Step 4C (Flagship): High-difficulty stairs/obstacles/steep-slope curriculum + Sim2Real DR + DreamWaQ + VMC
gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Hard-DreamWaQ-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLVmcHardEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcHardDreamWaqPPORunnerCfg",
    },
)

# Step 4D (Single-variable Friction DR): Identical RM rough env + wheel friction DR (mu in 0.22..1.40)
gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Rough-FrictionDR-DreamWaQ-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLVmcRoughFrictionDREnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcRoughFrictionDRDreamWaqPPORunnerCfg",
    },
)

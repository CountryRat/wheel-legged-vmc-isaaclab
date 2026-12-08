# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Gymnasium task registration for SUSTech WL wheel-legged VMC environments."""

import gymnasium as gym

from agent_tasks.direct.wheelbipe import agents

gym.register(
    id="Robotics-Wheelbipe-WL-VMC-Flat-v0",
    entry_point=f"{__name__}.env:WheelbipeWLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheelbipeWLVmcFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelbipeWLVmcFlatPPORunnerCfg",
    },
)

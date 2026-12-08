# =============================================================================
# Copyright (c) 2026 CountryRat
# Derived from clearlab-sustech/Wheel-Legged-Gym (commit c354431, BSD-3-Clause)
# and SCUTRobotLab/wheeled-legged_RL (MIT)
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Environment configuration for the WL flat-ground VMC + PPO DirectRLEnv."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from agent_world.assets.wheelbipe_wl import (
    WL_CALF_LENGTH,
    WL_HIP_OFFSET_X,
    WL_THIGH_LENGTH,
    Wheelbipe_WL_VMC_CFG,
)
from agent_tasks.direct.wheelbipe.wheelbipe_wl.terrains_cfg import (
    WL_HEIGHT_SCAN_CLIP,
    WL_HEIGHT_SCAN_NUM_POINTS,
    WL_RM_ROUGH_TERRAINS_CFG,
    make_wl_height_scanner_cfg,
)


@configclass
class WheelbipeWLVmcFlatEnvCfg(DirectRLEnvCfg):
    """Flat-ground VMC + PPO environment config for SUSTech CLEAR Lab WL robot."""

    # Timing: 200 Hz physics, 100 Hz policy (matching upstream Wheel-Legged-Gym)
    decimation: int = 2
    episode_length_s: float = 20.0

    # Spaces: 6D VMC action, 27D proprioceptive policy obs, no asymmetric state_space in Step 1
    action_space: int = 6
    observation_space: int = 27
    state_space: int = 0

    # Simulation
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physx=PhysxCfg(
            gpu_max_rigid_patch_count=10 * 2**15,
        ),
    )

    # Flat ground plane terrain
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1024,
        env_spacing=2.5,
        replicate_physics=True,
    )

    # Robot & Contact Sensor
    robot_cfg: ArticulationCfg = Wheelbipe_WL_VMC_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )
    contact_sensor_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=2,
        update_period=0.005,
        track_air_time=False,
    )

    # Kinematics & VMC parameters (upstream values + corrected analytic Jacobian)
    hip_offset_x: float = WL_HIP_OFFSET_X
    l1: float = WL_THIGH_LENGTH
    l2: float = WL_CALF_LENGTH
    min_leg_len: float = 1.0e-4

    l0_offset: float = 0.175
    l0_ref_range: tuple[float, float] = (0.10, 0.30)
    theta_ref_range: tuple[float, float] = (-0.65, 0.65)
    wheel_vel_ref_range: tuple[float, float] = (-25.0, 25.0)

    action_clip: float = 2.0
    action_scale_theta: float = 0.5
    action_scale_l0: float = 0.1
    action_scale_vel: float = 10.0

    feedforward_force: float = 40.0
    kp_l0: float = 900.0
    kd_l0: float = 20.0
    kp_theta: float = 50.0
    kd_theta: float = 3.0
    wheel_kd: float = 0.5

    leg_effort_limit: float = 30.0
    wheel_effort_limit: float = 5.0

    # Observation scaling (matching upstream Wheel-Legged-Gym)
    obs_scale_ang_vel: float = 0.25
    obs_scale_cmd_vx: float = 2.0
    obs_scale_cmd_wz: float = 0.25
    obs_scale_cmd_height: float = 5.0
    obs_scale_theta: float = 1.0
    obs_scale_dtheta: float = 0.05
    obs_scale_l0: float = 5.0
    obs_scale_dl0: float = 0.25
    obs_scale_wheel_pos: float = 1.0
    obs_scale_wheel_vel: float = 0.05
    obs_clip: float = 100.0

    # Command sampling (small-range flat driving + reachable base height)
    # Note: base_link z = y_leg - 0.0635 m (at default L=0.237 m -> z=0.173 m; at L=0.214 m -> z=0.150 m)
    command_resampling_time_s: float = 5.0
    cmd_lin_vel_x_range: tuple[float, float] = (-1.0, 1.0)
    cmd_ang_vel_z_range: tuple[float, float] = (-1.5, 1.5)
    cmd_height_range: tuple[float, float] = (0.15, 0.15)
    cmd_stand_prob: float = 0.15

    # Terminations
    base_contact_force_threshold: float = 1.0
    termination_gravity_z_threshold: float = -0.35  # ~70 deg tilt
    min_base_height_terminate: float = 0.06
    soft_joint_pos_limit_factor: float = 0.92

    # Reward weights (per-second rates multiplied by step_dt inside _get_rewards)
    rew_scale_track_lin_vel_x: float = 3.5
    rew_sigma_track_lin_vel_x: float = 0.25
    rew_scale_lin_vel_x_sq: float = -0.5
    rew_scale_track_ang_vel_z: float = 1.5
    rew_sigma_track_ang_vel_z: float = 0.25
    rew_scale_base_height: float = 2.0
    rew_sigma_base_height: float = 0.0025
    rew_scale_base_height_sq: float = -25.0
    rew_scale_orientation: float = -12.0
    rew_scale_orientation_exp: float = 1.0
    rew_sigma_orientation_exp: float = 0.05
    rew_scale_leg_symmetry_theta: float = -2.0
    rew_scale_leg_symmetry_l0: float = -15.0
    rew_scale_ang_vel_xy: float = -0.05
    rew_scale_lin_vel_z: float = -0.5
    rew_scale_action_rate: float = -0.03
    rew_scale_action_l2: float = -0.01
    rew_scale_torques: float = -1.0e-4
    rew_scale_dof_pos_limits: float = -10.0
    rew_scale_alive: float = 0.5
    rew_scale_termination: float = -50.0

    # Optional fixed evaluation command override (None = normal random sampling)
    fixed_command: tuple[float, float, float] | None = None

    # Step 2 extension switches (defaults keep Step 1 Robotics-Wheelbipe-WL-VMC-Flat-v0 unchanged)
    use_vmc: bool = True
    use_estimator_obs: bool = False
    num_obs_hist: int = 5
    n_state_est: int = 3
    num_single_obs: int = 27
    num_height_scan_points: int = WL_HEIGHT_SCAN_NUM_POINTS
    height_scan_clip: tuple[float, float] = WL_HEIGHT_SCAN_CLIP
    height_scanner: RayCasterCfg | None = None
    spawn_z_clearance: float = 0.0

    # Joint-space PD control parameters (used only when use_vmc=False)
    # Left leg:  q_ref = q_def + scale * a_leg
    # Right leg: q_ref = q_def - scale * a_leg (mirrored so +a yields symmetric motion)
    joint_pd_action_scale_hip: float = 0.6
    joint_pd_action_scale_knee: float = 0.6
    joint_pd_kp: float = 40.0
    joint_pd_kd: float = 1.5


@configclass
class WheelbipeWLEstimatorFlatEnvCfg(WheelbipeWLVmcFlatEnvCfg):
    """Flat-ground VMC environment with 5-frame history and 65D privileged critic for HIM / DreamWaQ."""

    use_vmc: bool = True
    use_estimator_obs: bool = True
    num_obs_hist: int = 5
    n_state_est: int = 3
    num_single_obs: int = 27
    num_height_scan_points: int = WL_HEIGHT_SCAN_NUM_POINTS  # H = 35 -> D = 30 + 35 = 65
    observation_space: dict[str, int] = {
        "policy": 27,
        "policy_hist": 27 * 5,
        "critic": 30 + WL_HEIGHT_SCAN_NUM_POINTS,
        "prev_critic": 30 + WL_HEIGHT_SCAN_NUM_POINTS,
    }
    state_space: int = 30 + WL_HEIGHT_SCAN_NUM_POINTS
    height_scanner: RayCasterCfg | None = make_wl_height_scanner_cfg("/World/ground")


@configclass
class WheelbipeWLEstimatorRoughEnvCfg(WheelbipeWLEstimatorFlatEnvCfg):
    """RM low-difficulty rough terrain VMC environment for HIMLoco / DreamWaQ."""

    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=WL_RM_ROUGH_TERRAINS_CFG,
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    spawn_z_clearance: float = 0.02


@configclass
class WheelbipeWLJointPDRoughEnvCfg(WheelbipeWLEstimatorRoughEnvCfg):
    """Paired joint-space PD control ablation (use_vmc=False) on identical RM rough terrains."""

    use_vmc: bool = False

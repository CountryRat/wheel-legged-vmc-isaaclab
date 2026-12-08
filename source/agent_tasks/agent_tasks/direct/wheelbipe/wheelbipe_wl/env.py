# =============================================================================
# Copyright (c) 2026 CountryRat
# Derived from clearlab-sustech/Wheel-Legged-Gym (commit c354431, BSD-3-Clause)
# and SCUTRobotLab/wheeled-legged_RL (MIT)
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""DirectRLEnv implementation for SUSTech WL 6-DoF wheel-legged robot with VMC."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor

from agent_world.assets.wheelbipe_wl import WL_JOINT_NAMES
from agent_tasks.direct.wheelbipe.wheelbipe_wl.env_cfg import WheelbipeWLVmcFlatEnvCfg
from agent_tasks.direct.wheelbipe.wheelbipe_wl.vmc import (
    compute_virtual_leg_state,
    compute_vmc_control,
    wrap_to_pi,
)


class WheelbipeWLEnv(DirectRLEnv):
    """Flat-ground VMC + PPO DirectRLEnv for the 6-DoF WL wheel-legged biped."""

    cfg: WheelbipeWLVmcFlatEnvCfg

    def __init__(self, cfg: WheelbipeWLVmcFlatEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Build explicit, order-verified joint index mapping matching WL_JOINT_NAMES
        joint_ids, joint_names = self.robot.find_joints(list(WL_JOINT_NAMES), preserve_order=True)
        if tuple(joint_names) != WL_JOINT_NAMES or len(joint_ids) != 6:
            raise RuntimeError(
                f"WL joint mapping mismatch: expected {WL_JOINT_NAMES}, got {tuple(joint_names)} ({joint_ids})"
            )
        self._wl_joint_ids: list[int] = list(joint_ids)
        self._wl_joint_ids_tensor = torch.tensor(self._wl_joint_ids, dtype=torch.long, device=self.device)
        self._leg_local_ids = torch.tensor([0, 1, 3, 4], dtype=torch.long, device=self.device)
        self._wheel_local_ids = torch.tensor([2, 5], dtype=torch.long, device=self.device)

        # Contact sensor body indices
        base_ids, base_names = self.contact_sensor.find_bodies("base_link")
        if len(base_ids) != 1:
            raise RuntimeError(f"Expected 1 base_link in contact sensor, found {base_names}")
        self._base_contact_id: int = int(base_ids[0])

        wheel_body_ids, wheel_body_names = self.contact_sensor.find_bodies(
            ["l_wheel_Link", "r_wheel_Link"], preserve_order=True
        )
        if tuple(wheel_body_names) != ("l_wheel_Link", "r_wheel_Link"):
            raise RuntimeError(f"Unexpected wheel body names in contact sensor: {wheel_body_names}")
        self._wheel_contact_ids: list[int] = list(wheel_body_ids)

        # Articulation body indices for geometry inspection
        robot_wheel_ids, _ = self.robot.find_bodies(["l_wheel_Link", "r_wheel_Link"], preserve_order=True)
        self._robot_wheel_body_ids: list[int] = list(robot_wheel_ids)

        # Soft leg joint limits in ordered local coordinates (4 leg joints)
        all_limits = self.robot.data.soft_joint_pos_limits[:, self._wl_joint_ids_tensor, :]  # (N, 6, 2)
        leg_limits = all_limits[:, self._leg_local_ids, :]
        mid = 0.5 * (leg_limits[..., 0] + leg_limits[..., 1])
        half_span = 0.5 * (leg_limits[..., 1] - leg_limits[..., 0]) * self.cfg.soft_joint_pos_limit_factor
        self._leg_soft_lower = mid - half_span
        self._leg_soft_upper = mid + half_span

        # Policy & VMC state buffers (all on self.device, no CPU sync in hot path)
        self._actions = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self._prev_actions = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self._raw_actions = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)

        # Commands: [v_x, omega_z, height_cmd]
        self.commands = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.commands[:, 2] = 0.5 * (self.cfg.cmd_height_range[0] + self.cfg.cmd_height_range[1])
        self._command_timer = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Aliases for compatibility with play.py keyboard controller
        self.command = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.height_cmd = self.commands[:, 2]

        # VMC reference caches (updated once per policy step in _pre_physics_step)
        self._theta_ref = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self._l0_ref = torch.full((self.num_envs, 2), self.cfg.l0_offset, dtype=torch.float32, device=self.device)
        self._wheel_vel_ref = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)

        # Diagnostics & substep telemetry (GPU tensors)
        self._last_efforts = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self._last_raw_efforts = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self._last_virtual_force = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self._last_virtual_torque = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self._substep_counter = torch.zeros(1, dtype=torch.long, device=self.device)
        self._step_substep_calls = 0

        # Termination reason flags (updated in _get_dones)
        self._term_base_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._term_flipped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._term_non_finite = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Per-episode logging accumulators
        self._episode_sums: dict[str, torch.Tensor] = {
            k: torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            for k in (
                "track_lin_vel_x",
                "lin_vel_x_sq",
                "track_ang_vel_z",
                "base_height",
                "base_height_sq",
                "orientation",
                "orientation_exp",
                "leg_sym_theta",
                "leg_sym_l0",
                "ang_vel_xy",
                "lin_vel_z",
                "action_rate",
                "action_l2",
                "torques",
                "dof_pos_limits",
                "alive",
                "termination",
            )
        }

        # Precompute command obs scale tensor
        self._cmd_obs_scale = torch.tensor(
            [self.cfg.obs_scale_cmd_vx, self.cfg.obs_scale_cmd_wz, self.cfg.obs_scale_cmd_height],
            dtype=torch.float32,
            device=self.device,
        )

    def _setup_scene(self) -> None:
        self.robot = Articulation(self.cfg.robot_cfg)
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor_cfg)

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _get_ordered_joint_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current joint positions and velocities in canonical WL_JOINT_NAMES order."""
        jpos = self.robot.data.joint_pos[:, self._wl_joint_ids_tensor]
        jvel = self.robot.data.joint_vel[:, self._wl_joint_ids_tensor]
        return jpos, jvel

    def _resample_commands(self, env_ids: torch.Tensor) -> None:
        n = env_ids.numel()
        if n == 0:
            return
        if self.cfg.fixed_command is not None:
            self.commands[env_ids, 0] = self.cfg.fixed_command[0]
            self.commands[env_ids, 1] = self.cfg.fixed_command[1]
            self.commands[env_ids, 2] = self.cfg.fixed_command[2]
        else:
            vx_lo, vx_hi = self.cfg.cmd_lin_vel_x_range
            wz_lo, wz_hi = self.cfg.cmd_ang_vel_z_range
            h_lo, h_hi = self.cfg.cmd_height_range
            vx = torch.empty(n, device=self.device).uniform_(vx_lo, vx_hi)
            wz = torch.empty(n, device=self.device).uniform_(wz_lo, wz_hi)
            h = torch.empty(n, device=self.device).uniform_(h_lo, h_hi)

            stand_mask = torch.rand(n, device=self.device) < self.cfg.cmd_stand_prob
            vx = torch.where(stand_mask, torch.zeros_like(vx), vx)
            wz = torch.where(stand_mask, torch.zeros_like(wz), wz)

            self.commands[env_ids, 0] = vx
            self.commands[env_ids, 1] = wz
            self.commands[env_ids, 2] = h

        self._command_timer[env_ids] = 0.0
        self.command[env_ids, 0] = self.commands[env_ids, 0]
        self.command[env_ids, 1] = 0.0
        self.command[env_ids, 2] = self.commands[env_ids, 1]

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._step_substep_calls = 0

        # Periodic command resampling during active episodes (skipped if fixed_command is set)
        if self.cfg.fixed_command is None:
            self._command_timer += self.step_dt
            resample_ids = (self._command_timer >= self.cfg.command_resampling_time_s).nonzero(as_tuple=False).flatten()
            if resample_ids.numel() > 0:
                self._resample_commands(resample_ids)

        # Save previous executed action before overwriting with new clipped action
        self._prev_actions.copy_(self._actions)
        raw = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
        self._raw_actions.copy_(raw)
        clipped = torch.clamp(raw, min=-self.cfg.action_clip, max=self.cfg.action_clip)
        self._actions.copy_(clipped)

        # Action layout: [L_theta, L_l0, L_wheel_vel, R_theta, R_l0, R_wheel_vel]
        theta_ref = torch.stack((clipped[:, 0], clipped[:, 3]), dim=-1) * self.cfg.action_scale_theta
        l0_ref = torch.stack((clipped[:, 1], clipped[:, 4]), dim=-1) * self.cfg.action_scale_l0 + self.cfg.l0_offset
        wheel_vel_ref = torch.stack((clipped[:, 2], clipped[:, 5]), dim=-1) * self.cfg.action_scale_vel

        self._theta_ref.copy_(
            torch.clamp(theta_ref, min=self.cfg.theta_ref_range[0], max=self.cfg.theta_ref_range[1])
        )
        self._l0_ref.copy_(
            torch.clamp(l0_ref, min=self.cfg.l0_ref_range[0], max=self.cfg.l0_ref_range[1])
        )
        self._wheel_vel_ref.copy_(
            torch.clamp(wheel_vel_ref, min=self.cfg.wheel_vel_ref_range[0], max=self.cfg.wheel_vel_ref_range[1])
        )

    def _apply_action(self) -> None:
        """Execute high-frequency (200 Hz) VMC feedback control on every physics substep."""
        jpos, jvel = self._get_ordered_joint_state()
        vmc_out = compute_vmc_control(
            jpos,
            jvel,
            self._theta_ref,
            self._l0_ref,
            self._wheel_vel_ref,
            offset=self.cfg.hip_offset_x,
            l1=self.cfg.l1,
            l2=self.cfg.l2,
            feedforward_force=self.cfg.feedforward_force,
            kp_l0=self.cfg.kp_l0,
            kd_l0=self.cfg.kd_l0,
            kp_theta=self.cfg.kp_theta,
            kd_theta=self.cfg.kd_theta,
            wheel_kd=self.cfg.wheel_kd,
            leg_effort_limit=self.cfg.leg_effort_limit,
            wheel_effort_limit=self.cfg.wheel_effort_limit,
            min_leg_len=self.cfg.min_leg_len,
        )
        self._last_efforts.copy_(vmc_out.efforts)
        self._last_raw_efforts.copy_(vmc_out.raw_efforts)
        self._last_virtual_force.copy_(vmc_out.virtual_force)
        self._last_virtual_torque.copy_(vmc_out.virtual_torque)
        self._substep_counter += 1
        self._step_substep_calls += 1

        self.robot.set_joint_effort_target(vmc_out.efforts, joint_ids=self._wl_joint_ids)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        """Build fresh post-integration 27D proprioceptive observation tensor."""
        jpos, jvel = self._get_ordered_joint_state()
        leg_len, theta, d_leg_len, d_theta, _, _ = compute_virtual_leg_state(
            jpos,
            jvel,
            offset=self.cfg.hip_offset_x,
            l1=self.cfg.l1,
            l2=self.cfg.l2,
            min_leg_len=self.cfg.min_leg_len,
        )

        ang_vel = self.robot.data.root_ang_vel_b * self.cfg.obs_scale_ang_vel
        proj_grav = self.robot.data.projected_gravity_b
        cmds_scaled = self.commands * self._cmd_obs_scale
        wheel_pos_wrapped = wrap_to_pi(jpos[:, self._wheel_local_ids]) * self.cfg.obs_scale_wheel_pos
        wheel_vel_scaled = jvel[:, self._wheel_local_ids] * self.cfg.obs_scale_wheel_vel

        obs = torch.cat(
            (
                ang_vel,  # 3
                proj_grav,  # 3
                cmds_scaled,  # 3
                theta * self.cfg.obs_scale_theta,  # 2
                d_theta * self.cfg.obs_scale_dtheta,  # 2
                leg_len * self.cfg.obs_scale_l0,  # 2
                d_leg_len * self.cfg.obs_scale_dl0,  # 2
                wheel_pos_wrapped,  # 2
                wheel_vel_scaled,  # 2
                self._actions,  # 6 (last executed action a(t-1))
            ),
            dim=-1,
        )
        obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        obs = torch.clamp(obs, min=-self.cfg.obs_clip, max=self.cfg.obs_clip)
        return {"policy": obs}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute separated terminations (contact / flip / non-finite) and timeouts."""
        jpos, jvel = self._get_ordered_joint_state()
        leg_len, theta, d_leg_len, d_theta, _, singular_mask = compute_virtual_leg_state(
            jpos,
            jvel,
            offset=self.cfg.hip_offset_x,
            l1=self.cfg.l1,
            l2=self.cfg.l2,
            min_leg_len=self.cfg.min_leg_len,
        )

        # Base contact termination
        base_forces = self.contact_sensor.data.net_forces_w[:, self._base_contact_id, :]
        base_contact = torch.linalg.norm(base_forces, dim=-1) > self.cfg.base_contact_force_threshold

        # Flip / collapsed height termination
        proj_grav_z = self.robot.data.projected_gravity_b[:, 2]
        base_z = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        flipped = (proj_grav_z > self.cfg.termination_gravity_z_threshold) | (
            base_z < self.cfg.min_base_height_terminate
        )

        # Non-finite or singular leg state termination
        root_ok = (
            torch.isfinite(self.robot.data.root_pos_w).all(dim=-1)
            & torch.isfinite(self.robot.data.root_quat_w).all(dim=-1)
            & torch.isfinite(self.robot.data.root_lin_vel_b).all(dim=-1)
            & torch.isfinite(self.robot.data.root_ang_vel_b).all(dim=-1)
        )
        joints_ok = torch.isfinite(jpos).all(dim=-1) & torch.isfinite(jvel).all(dim=-1)
        vmc_ok = (
            torch.isfinite(leg_len).all(dim=-1)
            & torch.isfinite(theta).all(dim=-1)
            & torch.isfinite(d_leg_len).all(dim=-1)
            & torch.isfinite(d_theta).all(dim=-1)
            & (~singular_mask.any(dim=-1))
        )
        non_finite = ~(root_ok & joints_ok & vmc_ok)

        self._term_base_contact.copy_(base_contact)
        self._term_flipped.copy_(flipped)
        self._term_non_finite.copy_(non_finite)
        self.extras["term_reasons"] = {
            "base_contact": base_contact.clone(),
            "flipped": flipped.clone(),
            "non_finite": non_finite.clone(),
        }

        terminated = base_contact | flipped | non_finite
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _get_rewards(self) -> torch.Tensor:
        """Compute post-integration rewards (per-second terms scaled by step_dt once)."""
        dt = self.step_dt
        jpos, jvel = self._get_ordered_joint_state()
        leg_len, theta, _, _, _, _ = compute_virtual_leg_state(
            jpos,
            jvel,
            offset=self.cfg.hip_offset_x,
            l1=self.cfg.l1,
            l2=self.cfg.l2,
            min_leg_len=self.cfg.min_leg_len,
        )

        lin_vel_b = self.robot.data.root_lin_vel_b
        ang_vel_b = self.robot.data.root_ang_vel_b
        proj_grav = self.robot.data.projected_gravity_b
        base_z = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]

        # Tracking terms
        vx_err_sq = torch.square(self.commands[:, 0] - lin_vel_b[:, 0])
        wz_err_sq = torch.square(self.commands[:, 1] - ang_vel_b[:, 2])
        h_err_sq = torch.square(self.commands[:, 2] - base_z)
        orient_err_sq = torch.sum(torch.square(proj_grav[:, :2]), dim=-1)

        rew_vx = self.cfg.rew_scale_track_lin_vel_x * torch.exp(-vx_err_sq / self.cfg.rew_sigma_track_lin_vel_x) * dt
        rew_vx_sq = self.cfg.rew_scale_lin_vel_x_sq * vx_err_sq * dt
        rew_wz = self.cfg.rew_scale_track_ang_vel_z * torch.exp(-wz_err_sq / self.cfg.rew_sigma_track_ang_vel_z) * dt
        rew_h = self.cfg.rew_scale_base_height * torch.exp(-h_err_sq / self.cfg.rew_sigma_base_height) * dt
        rew_h_sq = self.cfg.rew_scale_base_height_sq * h_err_sq * dt

        rew_orient = self.cfg.rew_scale_orientation * orient_err_sq * dt
        rew_orient_exp = (
            self.cfg.rew_scale_orientation_exp * torch.exp(-orient_err_sq / self.cfg.rew_sigma_orientation_exp) * dt
        )

        # Leg symmetry
        rew_sym_theta = self.cfg.rew_scale_leg_symmetry_theta * torch.square(theta[:, 0] - theta[:, 1]) * dt
        rew_sym_l0 = self.cfg.rew_scale_leg_symmetry_l0 * torch.square(leg_len[:, 0] - leg_len[:, 1]) * dt

        # Stability & smoothness
        rew_ang_xy = self.cfg.rew_scale_ang_vel_xy * torch.sum(torch.square(ang_vel_b[:, :2]), dim=-1) * dt
        rew_vz = self.cfg.rew_scale_lin_vel_z * torch.square(lin_vel_b[:, 2]) * dt
        rew_act_rate = self.cfg.rew_scale_action_rate * torch.sum(torch.square(self._actions - self._prev_actions), dim=-1) * dt
        rew_act_l2 = self.cfg.rew_scale_action_l2 * torch.sum(torch.square(self._raw_actions), dim=-1) * dt
        rew_torques = self.cfg.rew_scale_torques * torch.sum(torch.square(self._last_efforts), dim=-1) * dt

        # Soft leg joint limit penalty
        leg_pos = jpos[:, self._leg_local_ids]
        out_lower = torch.clamp(self._leg_soft_lower - leg_pos, min=0.0)
        out_upper = torch.clamp(leg_pos - self._leg_soft_upper, min=0.0)
        rew_limits = self.cfg.rew_scale_dof_pos_limits * torch.sum(out_lower + out_upper, dim=-1) * dt

        # Alive & one-shot termination penalty
        rew_alive = torch.full((self.num_envs,), self.cfg.rew_scale_alive * dt, device=self.device)
        rew_term = self.cfg.rew_scale_termination * self.reset_terminated.float()

        terms = {
            "track_lin_vel_x": rew_vx,
            "lin_vel_x_sq": rew_vx_sq,
            "track_ang_vel_z": rew_wz,
            "base_height": rew_h,
            "base_height_sq": rew_h_sq,
            "orientation": rew_orient,
            "orientation_exp": rew_orient_exp,
            "leg_sym_theta": rew_sym_theta,
            "leg_sym_l0": rew_sym_l0,
            "ang_vel_xy": rew_ang_xy,
            "lin_vel_z": rew_vz,
            "action_rate": rew_act_rate,
            "action_l2": rew_act_l2,
            "torques": rew_torques,
            "dof_pos_limits": rew_limits,
            "alive": rew_alive,
            "termination": rew_term,
        }
        total = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for key, val in terms.items():
            clean_val = torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
            self._episode_sums[key] += clean_val
            total += clean_val
        return total

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        if not torch.is_tensor(env_ids):
            env_ids = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)

        # Log episode stats for resetting envs before super()._reset_idx clears episode_length_buf
        if env_ids.numel() > 0:
            log: dict[str, float] = {}
            for key, buf in self._episode_sums.items():
                log[f"Episode_Reward/{key}"] = float(torch.mean(buf[env_ids]).item())
                buf[env_ids] = 0.0
            log["Episode_Termination/base_contact"] = float(torch.mean(self._term_base_contact[env_ids].float()).item())
            log["Episode_Termination/flipped"] = float(torch.mean(self._term_flipped[env_ids].float()).item())
            log["Episode_Termination/non_finite"] = float(torch.mean(self._term_non_finite[env_ids].float()).item())
            log["Episode_Termination/time_out"] = float(torch.mean(self.reset_time_outs[env_ids].float()).item())
            # Action & effort saturation rates
            act_sat = (self._raw_actions[env_ids].abs() > self.cfg.action_clip).float().mean().item()
            leg_sat = (
                (self._last_raw_efforts[env_ids][:, self._leg_local_ids].abs() > self.cfg.leg_effort_limit)
                .float()
                .mean()
                .item()
            )
            wheel_sat = (
                (self._last_raw_efforts[env_ids][:, self._wheel_local_ids].abs() > self.cfg.wheel_effort_limit)
                .float()
                .mean()
                .item()
            )
            log["Diagnostics/action_clip_rate"] = float(act_sat)
            log["Diagnostics/leg_effort_sat_rate"] = float(leg_sat)
            log["Diagnostics/wheel_effort_sat_rate"] = float(wheel_sat)
            self.extras["log"] = log

        super()._reset_idx(env_ids)

        if env_ids.numel() == 0:
            return

        # Reset root pose & velocity to fixed flat initial state
        default_root = self.robot.data.default_root_state[env_ids].clone()
        default_root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(default_root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids)

        # Reset joints to default pose & zero velocity
        default_jpos = self.robot.data.default_joint_pos[env_ids].clone()
        default_jvel = self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_jpos, default_jvel, None, env_ids)

        # Reset ONLY resetting environments' action/control/termination buffers
        self._actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        self._raw_actions[env_ids] = 0.0
        self._theta_ref[env_ids] = 0.0
        self._l0_ref[env_ids] = self.cfg.l0_offset
        self._wheel_vel_ref[env_ids] = 0.0
        self._last_efforts[env_ids] = 0.0
        self._last_raw_efforts[env_ids] = 0.0
        self._last_virtual_force[env_ids] = 0.0
        self._last_virtual_torque[env_ids] = 0.0
        self._term_base_contact[env_ids] = False
        self._term_flipped[env_ids] = False
        self._term_non_finite[env_ids] = False

        # Resample commands for resetting envs
        self._resample_commands(env_ids)

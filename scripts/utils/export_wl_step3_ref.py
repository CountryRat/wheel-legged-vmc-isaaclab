# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Export Isaac Lab kinematics reference, shared RM rough terrain hfields, and offline alignment traces for Step 3."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description="Export Step 3 reference data from Isaac Lab.")
parser.add_argument("--out_dir", type=str, default="/mnt/rl_data/wheelbipe_ros2_sim2sim/wl_sim2sim/ref_data")
parser.add_argument("--device", type=str, default="cuda:0")
args_cli, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.warp import raycast_mesh
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

import agent_tasks  # noqa: F401
import agent_world  # noqa: F401
from agent_rl.rsl_rl.env import RslRlVecEnvWrapper as CustomVecEnvWrapper
from agent_rl.rsl_rl.runners import OnPolicyDreamWaqRunner, OnPolicyHIMRunner


def _sample_warp_mesh_hfield(wp_mesh, center_x: float, center_y: float, half_size: float = 6.0, res: float = 0.04, device: str = "cuda:0"):
    """Sample exact surface z(y, x) from Isaac Lab's actual Warp collision mesh."""
    n = int(round((2.0 * half_size) / res)) + 1
    xs = np.linspace(center_x - half_size, center_x + half_size, n, dtype=np.float32)
    ys = np.linspace(center_y - half_size, center_y + half_size, n, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")  # shape (nrow=ny, ncol=nx): row=y ascending, col=x ascending
    starts = np.stack([xx.reshape(-1), yy.reshape(-1), np.full(xx.size, 20.0, dtype=np.float32)], axis=-1)
    dirs = np.zeros_like(starts)
    dirs[:, 2] = -1.0

    starts_t = torch.from_numpy(starts).to(device)
    dirs_t = torch.from_numpy(dirs).to(device)
    hits_t, _, _, _ = raycast_mesh(starts_t, dirs_t, max_dist=100.0, mesh=wp_mesh)
    z_vals = hits_t[:, 2].detach().cpu().numpy().reshape(n, n)
    invalid = ~np.isfinite(z_vals)
    if np.any(invalid):
        fill_v = float(np.nanmedian(z_vals)) if np.any(~invalid) else 0.0
        z_vals = np.where(invalid, fill_v, z_vals)
    return z_vals.astype(np.float32), xs, ys, float(np.mean(invalid))


def main() -> None:
    out_root = Path(args_cli.out_dir)
    terrain_dir = out_root / "shared_terrains"
    terrain_dir.mkdir(parents=True, exist_ok=True)

    # Create Rough-HIM env (has both WL robot and the exact WL_RM_ROUGH_TERRAINS_CFG Warp mesh!)
    task_him = "Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0"
    ckpt_him = "logs/rsl_rl/wheelbipe_wl_vmc_rough_him/2026-12-08_13-42-47_wl_rough_him_vmc_800/model_799.pt"
    ckpt_dw = "logs/rsl_rl/wheelbipe_wl_vmc_rough_dreamwaq/2026-12-08_13-49-44_wl_rough_dreamwaq_vmc_800/model_799.pt"
    ckpt_jpd = "logs/rsl_rl/wheelbipe_wl_jointpd_rough_him/2026-12-08_13-57-16_wl_rough_him_jointpd_800/model_799.pt"

    env_cfg = parse_env_cfg(task_him, device=args_cli.device, num_envs=1)
    env_cfg.episode_length_s = 30.0
    env_cfg.fixed_command = (0.3, 0.8, 0.15)  # opposite L/R wheel & leg turning command!
    raw_env = gym.make(task_him, cfg=env_cfg)
    try:
        u = raw_env.unwrapped
        raw_env.reset()

        # 1. Export Isaac Lab kinematics & mass reference at default pose
        base_bid = u.robot.find_bodies("base_link")[0][0]
        lw_bid, rw_bid = u._robot_wheel_body_ids
        base_pos = u.robot.data.body_pos_w[0, base_bid].detach().cpu().numpy()
        lw_rel = (u.robot.data.body_pos_w[0, lw_bid].detach().cpu().numpy() - base_pos).tolist()
        rw_rel = (u.robot.data.body_pos_w[0, rw_bid].detach().cpu().numpy() - base_pos).tolist()
        body_masses = {
            name: float(u.robot.root_physx_view.get_masses()[0, i].item())
            for i, name in enumerate(u.robot.body_names)
        }
        kin_ref = {
            "total_mass_kg": float(sum(body_masses.values())),
            "body_masses_kg": body_masses,
            "default_pose_wheel_body_rel_base_m": {"left": lw_rel, "right": rw_rel},
            "default_joint_pos_ordered": u.robot.data.default_joint_pos[0, u._wl_joint_ids_tensor].detach().cpu().tolist(),
            "ordered_joint_names": [u.robot.joint_names[i] for i in u._wl_joint_ids],
        }
        (out_root / "isaac_kinematics_ref.json").write_text(json.dumps(kin_ref, indent=2), encoding="utf-8")
        print(f"[EXPORT] Kinematics ref: total_mass={kin_ref['total_mass_kg']:.4f} kg, L_rel={np.round(lw_rel, 5)}, R_rel={np.round(rw_rel, 5)}", flush=True)

        # 2. Export shared rough terrain hfields directly from Isaac Lab's Warp mesh (/World/ground)
        wp_mesh = u.height_scanner.meshes["/World/ground"]
        t_origins = u.terrain.terrain_origins.detach().cpu().numpy()  # (6, 8, 3)
        tile_specs = [
            # 12 paired rough tiles (4 terrain types x 3 difficulty rows 1/3/5) + (3, 2) single-tile replay
            ("plane_for_wl", 1, 0), ("plane_for_wl", 3, 1), ("plane_for_wl", 5, 0),
            ("slope_for_wl_low", 1, 2), ("slope_for_wl_low", 3, 3), ("slope_for_wl_low", 5, 2),
            ("slope_for_wl_low", 3, 2),
            ("inv_slope_for_wl_low", 1, 4), ("inv_slope_for_wl_low", 3, 5), ("inv_slope_for_wl_low", 5, 4),
            ("random_uniform_for_wl", 1, 6), ("random_uniform_for_wl", 3, 7), ("random_uniform_for_wl", 5, 6),
        ]
        manifest = {}
        for tname, r, c in tile_specs:
            ox, oy, oz = [float(v) for v in t_origins[r, c]]
            z_grid, xs, ys, miss = _sample_warp_mesh_hfield(wp_mesh, ox, oy, half_size=6.0, res=0.04, device=args_cli.device)
            key = f"{tname}_r{r}_c{c}"
            fpath = terrain_dir / f"{key}.npz"
            np.savez(
                fpath,
                z_grid=z_grid,
                x_coords=xs,
                y_coords=ys,
                radius_x=np.float32(6.0),
                radius_y=np.float32(6.0),
                center_x=np.float32(ox),
                center_y=np.float32(oy),
                origin=np.array([ox, oy, oz], dtype=np.float32),
                terrain_type=tname,
                row=np.int32(r),
                col=np.int32(c),
            )
            manifest[key] = {
                "file": fpath.name,
                "terrain_type": tname,
                "row": r,
                "col": c,
                "origin": [ox, oy, oz],
                "z_min": float(z_grid.min()),
                "z_max": float(z_grid.max()),
                "miss_rate": miss,
            }
        (terrain_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[EXPORT] Exported {len(manifest)} shared rough terrain hfields from Isaac Warp mesh -> {terrain_dir}", flush=True)

        # 3. Export offline frame-by-frame alignment trace covering:
        #    - step 0 (first frame, repeated history, zero last_action)
        #    - turning rollout (opposite L/R signs, wheel angles crossing +/-pi)
        #    - clipping edge cases (|action| > 2.0, |tau_leg| > 30, |tau_wheel| > 5)
        wrapped = CustomVecEnvWrapper(raw_env, clip_actions=None)
        # Load all 3 PyTorch policies to record exact PyTorch actions on the SAME obs sequence!
        him_cfg = load_cfg_from_registry("Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0", "rsl_rl_cfg_entry_point")
        dw_cfg = load_cfg_from_registry("Robotics-Wheelbipe-WL-VMC-Rough-DreamWaQ-v0", "rsl_rl_cfg_entry_point")
        jpd_cfg = load_cfg_from_registry("Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0", "rsl_rl_cfg_entry_point")

        runner_him = OnPolicyHIMRunner(wrapped, him_cfg.to_dict(), log_dir=None, device=args_cli.device)
        runner_him.load(ckpt_him)
        pol_him = runner_him.get_inference_policy(device=args_cli.device)

        runner_dw = OnPolicyDreamWaqRunner(wrapped, dw_cfg.to_dict(), log_dir=None, device=args_cli.device)
        runner_dw.load(ckpt_dw)
        pol_dw = runner_dw.get_inference_policy(device=args_cli.device)

        runner_jpd = OnPolicyHIMRunner(wrapped, jpd_cfg.to_dict(), log_dir=None, device=args_cli.device)
        runner_jpd.load(ckpt_jpd)
        pol_jpd = runner_jpd.get_inference_policy(device=args_cli.device)

        # Place on flat plane tile (1, 0) and run 160 steps with turning cmd (0.5, 0.8, 0.15) so wheels cross +/-pi!
        plane_origin = torch.tensor(t_origins[1, 0], dtype=torch.float32, device=u.device)
        pose0 = torch.zeros((1, 7), dtype=torch.float32, device=u.device)
        pose0[0, :3] = plane_origin
        pose0[0, 2] += 0.178 + float(u.cfg.spawn_z_clearance)
        pose0[0, 3] = 1.0
        cmd0 = torch.tensor([[0.5, 0.8, 0.15]], dtype=torch.float32, device=u.device)
        obs = u.apply_paired_initial_state(
            torch.tensor([0], dtype=torch.long, device=u.device),
            pose0,
            joint_pos=u.robot.data.default_joint_pos.clone(),
            commands=cmd0,
        )

        N = 160
        rec = {k: [] for k in (
            "root_ang_vel_b", "root_quat_w", "commands", "jpos", "jvel", "last_clipped_action",
            "policy_27", "policy_hist_135",
            "act_him_vmc", "act_dw_vmc", "act_him_jpd",
            "vmc_raw_efforts", "vmc_efforts", "jpd_raw_efforts", "jpd_efforts",
            "substep_jpos", "substep_jvel", "applied_action_for_effort",
        )}
        max_wheel_abs = 0.0
        wheel_wrapped_seen = False
        prev_wpos = None

        with torch.inference_mode():
            for step in range(N):
                u.commands.copy_(cmd0)
                jpos, jvel = u._get_ordered_joint_state()
                jp_np = jpos[0].detach().cpu().numpy()
                jv_np = jvel[0].detach().cpu().numpy()
                max_wheel_abs = max(max_wheel_abs, float(np.max(np.abs(jp_np[[2, 5]]))))
                if prev_wpos is not None and np.any(np.abs(jp_np[[2, 5]] - prev_wpos) > 3.0):
                    wheel_wrapped_seen = True
                prev_wpos = jp_np[[2, 5]].copy()

                # Record exact inputs and Isaac outputs at this policy step
                rec["root_ang_vel_b"].append(u.robot.data.root_ang_vel_b[0].detach().cpu().numpy())
                rec["root_quat_w"].append(u.robot.data.root_quat_w[0].detach().cpu().numpy())
                rec["commands"].append(u.commands[0].detach().cpu().numpy())
                rec["jpos"].append(jp_np)
                rec["jvel"].append(jv_np)
                rec["last_clipped_action"].append(u._actions[0].detach().cpu().numpy())
                rec["policy_27"].append(obs["policy"][0].detach().cpu().numpy())
                rec["policy_hist_135"].append(obs["policy_hist"][0].detach().cpu().numpy())

                a_him = pol_him(obs)
                a_dw = pol_dw(obs)
                a_jpd = pol_jpd(obs)
                rec["act_him_vmc"].append(a_him[0].detach().cpu().numpy())
                rec["act_dw_vmc"].append(a_dw[0].detach().cpu().numpy())
                rec["act_him_jpd"].append(a_jpd[0].detach().cpu().numpy())

                # On last 10 steps, inject extreme clipping stress actions (|a|>2 -> effort >30/>5)
                if step >= N - 10:
                    stress_a = torch.tensor([[3.5, -3.5, 4.0, -3.5, 3.5, -4.0]], device=u.device)
                    use_a = stress_a
                else:
                    use_a = a_him

                # Compute exact Isaac VMC efforts AND exact Isaac JointPD efforts at current (jpos, jvel, use_a)
                rec["substep_jpos"].append(jp_np)
                rec["substep_jvel"].append(jv_np)
                rec["applied_action_for_effort"].append(use_a[0].detach().cpu().numpy())

                # VMC effort using Isaac env's exact code path
                u._use_vmc = True
                saved_actions = u._actions.clone()
                saved_prev = u._prev_actions.clone()
                u._pre_physics_step(use_a)
                u._apply_action()
                rec["vmc_raw_efforts"].append(u._last_raw_efforts[0].detach().cpu().numpy().copy())
                rec["vmc_efforts"].append(u._last_efforts[0].detach().cpu().numpy().copy())

                # JointPD effort using Isaac env's exact code path
                u._use_vmc = False
                u._pre_physics_step(use_a)
                u._apply_action()
                rec["jpd_raw_efforts"].append(u._last_raw_efforts[0].detach().cpu().numpy().copy())
                rec["jpd_efforts"].append(u._last_efforts[0].detach().cpu().numpy().copy())

                # Restore VMC mode and step forward with HIM policy
                u._use_vmc = True
                u._actions.copy_(saved_actions)
                u._prev_actions.copy_(saved_prev)
                obs, _, _, _ = wrapped.step(a_him)

        npz_out = out_root / "offline_alignment_traces.npz"
        np.savez(npz_out, **{k: np.asarray(v, dtype=np.float32) for k, v in rec.items()})
        print(
            f"[EXPORT] Saved {N}-frame offline alignment traces -> {npz_out} | "
            f"max|wheel_pos|={max_wheel_abs:.3f} rad, wrap_jump_seen={wheel_wrapped_seen}",
            flush=True,
        )
    finally:
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()

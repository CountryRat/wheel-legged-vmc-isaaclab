# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Synchronized side-view + top-view video replay and full telemetry audit for Step 2 WL checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os

parser = argparse.ArgumentParser(description="Record side/top videos and full telemetry for a WL checkpoint.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--label", type=str, default="")
parser.add_argument("--tile_row", type=int, default=3)
parser.add_argument("--tile_col", type=int, default=2)  # slope_for_wl_low
parser.add_argument("--cmd_vx", type=float, default=0.5)
parser.add_argument("--cmd_wz", type=float, default=0.0)
parser.add_argument("--cmd_h", type=float, default=0.15)
parser.add_argument("--duration_s", type=float, default=10.0)
parser.add_argument("--video_stride", type=int, default=2)  # 100Hz / 2 = 50 fps
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--device", type=str, default="cuda:0")
args_cli, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.sensors import Camera, CameraCfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

import agent_tasks  # noqa: F401
import agent_world  # noqa: F401
from agent_rl.rsl_rl.env import RslRlVecEnvWrapper as CustomVecEnvWrapper
from agent_rl.rsl_rl.runners import OnPolicyDreamWaqRunner, OnPolicyHIMRunner
from rsl_rl.runners import OnPolicyRunner


def _load_runner(task: str, checkpoint: str, raw_env):
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    runner_name = getattr(agent_cfg, "runner_class", "OnPolicyRunner")
    if runner_name == "OnPolicyRunner":
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper as StdVecEnvWrapper

        wrapped = StdVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    elif runner_name == "OnPolicyHIMRunner":
        wrapped = CustomVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyHIMRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    elif runner_name == "OnPolicyDreamWaqRunner":
        wrapped = CustomVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyDreamWaqRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    else:
        raise ValueError(f"Unsupported runner_class: {runner_name}")
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=raw_env.unwrapped.device)
    return wrapped, runner, policy, runner_name


def _draw_hud(img_rgb: np.ndarray, title: str, lines: list[str]) -> np.ndarray:
    frame = img_rgb.copy()
    h_box = 24 + 19 * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (6, 6), (min(frame.shape[1] - 6, 420), 6 + h_box), (15, 18, 25), -1)
    cv2.addWeighted(overlay, 0.62, frame, 0.38, 0.0, frame)
    cv2.putText(frame, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 120), 1, cv2.LINE_AA)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (14, 44 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 255), 1, cv2.LINE_AA)
    return frame


def main() -> None:
    os.makedirs(args_cli.out_dir, exist_ok=True)
    label = args_cli.label or args_cli.task

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), float(args_cli.duration_s) + 10.0)
    env_cfg.fixed_command = (args_cli.cmd_vx, args_cli.cmd_wz, args_cli.cmd_h)
    env_cfg.sim.render_interval = env_cfg.decimation

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        u = raw_env.unwrapped

        # Add two world-space tracking cameras (side view + top view)
        cam_side_cfg = CameraCfg(
            prim_path="/World/ReplayCamSide",
            update_period=0.0,
            height=args_cli.height,
            width=args_cli.width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 100.0)
            ),
        )
        cam_top_cfg = CameraCfg(
            prim_path="/World/ReplayCamTop",
            update_period=0.0,
            height=args_cli.height,
            width=args_cli.width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 100.0)
            ),
        )
        cam_side = Camera(cam_side_cfg)
        cam_top = Camera(cam_top_cfg)
        u.scene.sensors["replay_cam_side"] = cam_side
        u.scene.sensors["replay_cam_top"] = cam_top
        u.sim.reset()
        cam_side.reset()
        cam_top.reset()

        wrapped, runner, policy, runner_name = _load_runner(args_cli.task, args_cli.checkpoint, raw_env)

        # Deterministic identical terrain tile & initial state
        t_origins = u.terrain.terrain_origins
        origin = t_origins[args_cli.tile_row, args_cli.tile_col].clone()
        sub_keys = list(u.terrain.cfg.terrain_generator.sub_terrains.keys())
        props = np.array([v.proportion for v in u.terrain.cfg.terrain_generator.sub_terrains.values()], dtype=float)
        props /= props.sum()
        cumsum = np.cumsum(props)
        num_cols = u.terrain.cfg.terrain_generator.num_cols
        sub_idx = int(np.min(np.where(args_cli.tile_col / num_cols + 0.001 < cumsum)[0]))
        terrain_name = sub_keys[sub_idx]

        root_pose = torch.zeros((1, 7), dtype=torch.float32, device=u.device)
        root_pose[0, :3] = origin
        root_pose[0, 2] += float(u.robot.data.default_root_state[0, 2].item()) + float(u.cfg.spawn_z_clearance)
        root_pose[0, 3] = 1.0  # identity quaternion (yaw=0, facing +x)
        cmd_tensor = torch.tensor([[args_cli.cmd_vx, args_cli.cmd_wz, args_cli.cmd_h]], dtype=torch.float32, device=u.device)
        init_jpos = u.robot.data.default_joint_pos.clone()

        obs = u.apply_paired_initial_state(
            torch.tensor([0], dtype=torch.long, device=u.device),
            root_pose,
            joint_pos=init_jpos,
            commands=cmd_tensor,
        )
        spawn_xy = root_pose[0, :2].detach().cpu().numpy().copy()

        n_steps = int(round(args_cli.duration_s / u.step_dt))
        fps = int(round((1.0 / u.step_dt) / max(args_cli.video_stride, 1)))
        side_path = os.path.join(args_cli.out_dir, "side.mp4")
        top_path = os.path.join(args_cli.out_dir, "top.mp4")

        side_writer = imageio.get_writer(side_path, fps=fps, codec="libx264", quality=7, macro_block_size=16)
        top_writer = imageio.get_writer(top_path, fps=fps, codec="libx264", quality=7, macro_block_size=16)

        # Telemetry arrays
        t_arr = np.zeros(n_steps, dtype=np.float32)
        xy_rel = np.zeros((n_steps, 2), dtype=np.float32)
        pos_w_arr = np.zeros((n_steps, 3), dtype=np.float32)
        ground_z_arr = np.zeros(n_steps, dtype=np.float32)
        h_rel_arr = np.zeros(n_steps, dtype=np.float32)
        rpy_deg_arr = np.zeros((n_steps, 3), dtype=np.float32)
        lin_vel_b_arr = np.zeros((n_steps, 3), dtype=np.float32)
        ang_vel_b_arr = np.zeros((n_steps, 3), dtype=np.float32)
        efforts_arr = np.zeros((n_steps, 6), dtype=np.float32)
        raw_efforts_arr = np.zeros((n_steps, 6), dtype=np.float32)
        actions_arr = np.zeros((n_steps, 6), dtype=np.float32)
        raw_actions_arr = np.zeros((n_steps, 6), dtype=np.float32)
        leg_len_arr = np.zeros((n_steps, 2), dtype=np.float32)
        theta_arr = np.zeros((n_steps, 2), dtype=np.float32)
        term_arr = np.zeros(n_steps, dtype=np.bool_)

        # Collect on-distribution obs for DreamWaQ resampling check
        collected_pol = []
        collected_hist = []

        from agent_tasks.direct.wheelbipe.wheelbipe_wl.vmc import compute_virtual_leg_state

        first_fall_s = float(args_cli.duration_s)
        has_fallen = False

        with torch.inference_mode():
            for step in range(n_steps):
                u.commands.copy_(cmd_tensor)
                if runner_name == "OnPolicyDreamWaqRunner":
                    collected_pol.append(obs["policy"].detach().clone())
                    collected_hist.append(obs["policy_hist"].detach().clone())

                act = policy(obs)
                obs, _, _, _ = wrapped.step(act)
                u.commands.copy_(cmd_tensor)

                pos_w = u.robot.data.root_pos_w[0]
                quat_w = u.robot.data.root_quat_w[0:1]
                roll, pitch, yaw = math_utils.euler_xyz_from_quat(quat_w)
                # Wrap roll/pitch/yaw to [-pi, pi]
                roll_v = float(math.atan2(math.sin(roll.item()), math.cos(roll.item())))
                pitch_v = float(math.atan2(math.sin(pitch.item()), math.cos(pitch.item())))
                yaw_v = float(math.atan2(math.sin(yaw.item()), math.cos(yaw.item())))
                _, gz = u._get_height_scan_and_ground_z()
                gz_v = float(gz[0].item())
                h_rel_v = float(pos_w[2].item()) - gz_v

                jpos, jvel = u._get_ordered_joint_state()
                llen, th, _, _, _, _ = compute_virtual_leg_state(jpos, jvel)

                t_arr[step] = (step + 1) * u.step_dt
                pos_np = pos_w.detach().cpu().numpy()
                pos_w_arr[step] = pos_np
                xy_rel[step] = pos_np[:2] - spawn_xy
                ground_z_arr[step] = gz_v
                h_rel_arr[step] = h_rel_v
                rpy_deg_arr[step] = np.degrees([roll_v, pitch_v, yaw_v])
                lin_vel_b_arr[step] = u.robot.data.root_lin_vel_b[0].detach().cpu().numpy()
                ang_vel_b_arr[step] = u.robot.data.root_ang_vel_b[0].detach().cpu().numpy()
                efforts_arr[step] = u._last_efforts[0].detach().cpu().numpy()
                raw_efforts_arr[step] = u._last_raw_efforts[0].detach().cpu().numpy()
                actions_arr[step] = u._actions[0].detach().cpu().numpy()
                raw_actions_arr[step] = u._raw_actions[0].detach().cpu().numpy()
                leg_len_arr[step] = llen[0].detach().cpu().numpy()
                theta_arr[step] = th[0].detach().cpu().numpy()
                term_now = bool(u.reset_terminated[0].item())
                term_arr[step] = term_now
                if term_now and not has_fallen:
                    first_fall_s = (step + 1) * u.step_dt
                    has_fallen = True

                # Capture synchronized side & top views
                if step % args_cli.video_stride == 0:
                    rx, ry, rz = float(pos_np[0]), float(pos_np[1]), float(pos_np[2])
                    eye_side = torch.tensor([[rx, ry - 1.35, rz + 0.22]], dtype=torch.float32, device=u.device)
                    tgt_side = torch.tensor([[rx, ry, rz + 0.04]], dtype=torch.float32, device=u.device)
                    eye_top = torch.tensor([[rx - 0.15, ry, rz + 2.65]], dtype=torch.float32, device=u.device)
                    tgt_top = torch.tensor([[rx, ry, rz]], dtype=torch.float32, device=u.device)

                    cam_side.set_world_poses_from_view(eye_side, tgt_side)
                    cam_top.set_world_poses_from_view(eye_top, tgt_top)
                    u.sim.render()
                    cam_side.update(dt=0.0)
                    cam_top.update(dt=0.0)

                    img_s = cam_side.data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
                    img_t = cam_top.data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
                    hud = [
                        f"t={t_arr[step]:5.2f}s | dx={xy_rel[step,0]:+5.2f}m  dy={xy_rel[step,1]:+5.2f}m",
                        f"vx={lin_vel_b_arr[step,0]:+5.2f} (cmd {args_cli.cmd_vx:.1f}) | wz={ang_vel_b_arr[step,2]:+5.2f}",
                        f"h_rel={h_rel_v:5.3f}m (cmd {args_cli.cmd_h:.2f}) | L0=({leg_len_arr[step,0]:.3f},{leg_len_arr[step,1]:.3f})",
                        f"R/P/Y={rpy_deg_arr[step,0]:+5.1f}/{rpy_deg_arr[step,1]:+5.1f}/{rpy_deg_arr[step,2]:+6.1f} deg",
                    ]
                    side_writer.append_data(_draw_hud(img_s, f"{label} [SIDE] ({terrain_name})", hud))
                    top_writer.append_data(_draw_hud(img_t, f"{label} [TOP] ({terrain_name})", hud))

        side_writer.close()
        top_writer.close()

        # Unwrap yaw for continuous angle tracking
        yaw_unwrapped_deg = np.degrees(np.unwrap(np.radians(rpy_deg_arr[:, 2])))

        # DreamWaQ on-distribution zero-update resampling check
        dw_resample_stats = None
        if runner_name == "OnPolicyDreamWaqRunner" and len(collected_pol) > 0:
            ac = runner.alg.policy
            obs_real = {
                "policy": torch.cat(collected_pol, dim=0),
                "policy_hist": torch.cat(collected_hist, dim=0),
            }
            torch.manual_seed(0)
            with torch.inference_mode():
                _, _, _, _, mean_vel, logvar_vel, mean_lat, logvar_lat = ac.cenet_forward(obs_real, sample=True)
                act_r = ac.act(obs_real).detach()
                old_mu = ac.action_mean.detach().clone()
                old_sig = ac.action_std.detach().clone()
                old_lp = ac.get_actions_log_prob(act_r).detach().clone()

                _ = ac.act(obs_real)
                new_mu = ac.action_mean.detach().clone()
                new_sig = ac.action_std.detach().clone()
                new_lp = ac.get_actions_log_prob(act_r).detach().clone()

                ratio = torch.exp(new_lp - old_lp)
                kl = torch.sum(
                    torch.log(new_sig / old_sig + 1e-5)
                    + (old_sig.pow(2) + (old_mu - new_mu).pow(2)) / (2.0 * new_sig.pow(2))
                    - 0.5,
                    dim=-1,
                )
                det_mu = ac.act_inference(obs_real)

                # Isolate latent-only vs vel-only resampling contribution
                # (1) sample ONLY latent, keep vel deterministic:
                c_lat1 = ac.reparameterise(mean_lat, logvar_lat, sample=True)
                c_lat2 = ac.reparameterise(mean_lat, logvar_lat, sample=True)
                mu_lat1 = ac._sanitize_tensor(ac.actor(torch.cat((obs_real["policy"], mean_vel, c_lat1), dim=-1)), ac.action_mean_clip)
                mu_lat2 = ac._sanitize_tensor(ac.actor(torch.cat((obs_real["policy"], mean_vel, c_lat2), dim=-1)), ac.action_mean_clip)
                kl_lat_only = torch.sum((mu_lat1 - mu_lat2).pow(2) / (2.0 * old_sig.pow(2)), dim=-1)

                # (2) sample ONLY vel, keep latent deterministic:
                c_vel1 = ac.reparameterise(mean_vel, logvar_vel, sample=True)
                c_vel2 = ac.reparameterise(mean_vel, logvar_vel, sample=True)
                mu_vel1 = ac._sanitize_tensor(ac.actor(torch.cat((obs_real["policy"], c_vel1, mean_lat), dim=-1)), ac.action_mean_clip)
                mu_vel2 = ac._sanitize_tensor(ac.actor(torch.cat((obs_real["policy"], c_vel2, mean_lat), dim=-1)), ac.action_mean_clip)
                kl_vel_only = torch.sum((mu_vel1 - mu_vel2).pow(2) / (2.0 * old_sig.pow(2)), dim=-1)

                dw_resample_stats = {
                    "n_real_frames": int(obs_real["policy"].shape[0]),
                    "std_vel_mean": float(torch.exp(0.5 * logvar_vel).mean().item()),
                    "std_vel_max": float(torch.exp(0.5 * logvar_vel).max().item()),
                    "logvar_vel_min": float(logvar_vel.min().item()),
                    "logvar_vel_max": float(logvar_vel.max().item()),
                    "std_lat_mean": float(torch.exp(0.5 * logvar_lat).mean().item()),
                    "mean_lat_abs_mean": float(mean_lat.abs().mean().item()),
                    "zero_update_mu_diff_mean": float((new_mu - old_mu).abs().mean().item()),
                    "zero_update_mu_diff_max": float((new_mu - old_mu).abs().max().item()),
                    "zero_update_ratio_mean": float(ratio.mean().item()),
                    "zero_update_ratio_std": float(ratio.std().item()),
                    "zero_update_ratio_p5": float(ratio.quantile(0.05).item()),
                    "zero_update_ratio_p95": float(ratio.quantile(0.95).item()),
                    "zero_update_clip_frac": float(((ratio - 1.0).abs() > 0.2).float().mean().item()),
                    "zero_update_kl_mean": float(kl.mean().item()),
                    "zero_update_kl_p95": float(kl.quantile(0.95).item()),
                    "kl_lat_only_mean": float(kl_lat_only.mean().item()),
                    "kl_vel_only_mean": float(kl_vel_only.mean().item()),
                    "sample_vs_det_mu_diff_mean": float((old_mu - det_mu).abs().mean().item()),
                }

        # Compute comprehensive posture, trajectory, and torque stats
        # Pre-fall slice
        valid_end = int(np.argmax(term_arr)) if np.any(term_arr) else n_steps
        sl = slice(0, max(valid_end, 1))
        wz_s = ang_vel_b_arr[sl, 2]
        wz_zero_crossings = int(np.sum(np.diff(np.signbit(wz_s))))
        wz_pos_frac = float(np.mean(wz_s > 0.05))
        wz_neg_frac = float(np.mean(wz_s < -0.05))
        path_len = float(np.sum(np.linalg.norm(np.diff(xy_rel[sl], axis=0), axis=-1))) if valid_end > 1 else 0.0

        tau_L_leg = efforts_arr[sl, [0, 1]]
        tau_R_leg = efforts_arr[sl, [3, 4]]
        # Note right leg joints are mirrored, so compare |tau| and also signed mirrored sum (tau_L + tau_R should be ~0 if symmetric)
        tau_hip_sym_diff = float(np.mean(np.abs(tau_L_leg[:, 0] + tau_R_leg[:, 0])))
        tau_knee_sym_diff = float(np.mean(np.abs(tau_L_leg[:, 1] + tau_R_leg[:, 1])))
        tau_leg_jitter = float(np.mean(np.std(np.diff(efforts_arr[sl][:, [0, 1, 3, 4]], axis=0), axis=0))) if valid_end > 2 else 0.0

        summary = {
            "label": label,
            "task": args_cli.task,
            "checkpoint": args_cli.checkpoint,
            "terrain": {"row": args_cli.tile_row, "col": args_cli.tile_col, "type": terrain_name, "origin": origin.cpu().tolist()},
            "cmd": [args_cli.cmd_vx, args_cli.cmd_wz, args_cli.cmd_h],
            "duration_s": args_cli.duration_s,
            "survived_full_10s": not has_fallen,
            "first_fall_s": round(first_fall_s, 3),
            "net_dx_m": float(xy_rel[valid_end - 1, 0]),
            "net_dy_m": float(xy_rel[valid_end - 1, 1]),
            "max_abs_dy_m": float(np.max(np.abs(xy_rel[sl, 1]))),
            "path_length_m": path_len,
            "vx_mean": float(np.mean(lin_vel_b_arr[sl, 0])),
            "vx_rmse": float(np.sqrt(np.mean((lin_vel_b_arr[sl, 0] - args_cli.cmd_vx) ** 2))),
            "wz_mean": float(np.mean(wz_s)),
            "wz_std": float(np.std(wz_s)),
            "wz_rmse": float(np.sqrt(np.mean((wz_s - args_cli.cmd_wz) ** 2))),
            "wz_zero_crossings": wz_zero_crossings,
            "wz_pos_gt_0.05_frac": wz_pos_frac,
            "wz_neg_lt_-0.05_frac": wz_neg_frac,
            "yaw_total_change_deg": float(yaw_unwrapped_deg[valid_end - 1] - yaw_unwrapped_deg[0]),
            "yaw_min_max_deg": [float(np.min(yaw_unwrapped_deg[sl])), float(np.max(yaw_unwrapped_deg[sl]))],
            "h_rel_mean_m": float(np.mean(h_rel_arr[sl])),
            "h_rel_bias_m": float(np.mean(h_rel_arr[sl] - args_cli.cmd_h)),
            "h_rel_min_m": float(np.min(h_rel_arr[sl])),
            "h_rel_max_m": float(np.max(h_rel_arr[sl])),
            "h_rmse_m": float(np.sqrt(np.mean((h_rel_arr[sl] - args_cli.cmd_h) ** 2))),
            "L0_mean_m": [float(np.mean(leg_len_arr[sl, 0])), float(np.mean(leg_len_arr[sl, 1]))],
            "roll_mean_deg": float(np.mean(rpy_deg_arr[sl, 0])),
            "roll_std_deg": float(np.std(rpy_deg_arr[sl, 0])),
            "roll_abs_max_deg": float(np.max(np.abs(rpy_deg_arr[sl, 0]))),
            "pitch_mean_deg": float(np.mean(rpy_deg_arr[sl, 1])),
            "pitch_std_deg": float(np.std(rpy_deg_arr[sl, 1])),
            "pitch_abs_max_deg": float(np.max(np.abs(rpy_deg_arr[sl, 1]))),
            "tau_leg_rms_nm": [float(np.sqrt(np.mean(efforts_arr[sl, i] ** 2))) for i in (0, 1, 3, 4)],
            "tau_leg_max_abs_nm": [float(np.max(np.abs(efforts_arr[sl, i]))) for i in (0, 1, 3, 4)],
            "tau_wheel_rms_nm": [float(np.sqrt(np.mean(efforts_arr[sl, i] ** 2))) for i in (2, 5)],
            "tau_hip_lr_asym_nm": tau_hip_sym_diff,
            "tau_knee_lr_asym_nm": tau_knee_sym_diff,
            "tau_leg_step_jitter_nm": tau_leg_jitter,
            "act_clip_frac_per_dim": [float(np.mean(np.abs(raw_actions_arr[sl, i]) > u.cfg.action_clip)) for i in range(6)],
            "videos": {"side": side_path, "top": top_path},
            "dreamwaq_on_dist_resample": dw_resample_stats,
        }

        np.savez(
            os.path.join(args_cli.out_dir, "telemetry.npz"),
            t=t_arr,
            xy_rel=xy_rel,
            pos_w=pos_w_arr,
            ground_z=ground_z_arr,
            h_rel=h_rel_arr,
            rpy_deg=rpy_deg_arr,
            yaw_unwrapped_deg=yaw_unwrapped_deg,
            lin_vel_b=lin_vel_b_arr,
            ang_vel_b=ang_vel_b_arr,
            efforts=efforts_arr,
            raw_efforts=raw_efforts_arr,
            actions=actions_arr,
            raw_actions=raw_actions_arr,
            leg_len=leg_len_arr,
            theta=theta_arr,
            term=term_arr,
        )
        with open(os.path.join(args_cli.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"\n=== REPLAY SUMMARY [{label}] ({terrain_name} row={args_cli.tile_row} col={args_cli.tile_col}) ===", flush=True)
        print(
            f"  survived={summary['survived_full_10s']} (first_fall={first_fall_s:.2f}s) | "
            f"net_dx={summary['net_dx_m']:+.3f} m | net_dy={summary['net_dy_m']:+.3f} m | max|dy|={summary['max_abs_dy_m']:.3f} m | path={path_len:.2f} m",
            flush=True,
        )
        print(
            f"  vx: mean={summary['vx_mean']:+.3f}, RMSE={summary['vx_rmse']:.3f} m/s | "
            f"wz: mean={summary['wz_mean']:+.3f}, std={summary['wz_std']:.3f}, RMSE={summary['wz_rmse']:.3f} rad/s | "
            f"yaw_delta={summary['yaw_total_change_deg']:+.1f} deg (wz>0.05:{wz_pos_frac:.1%}, wz<-0.05:{wz_neg_frac:.1%}, zc={wz_zero_crossings})",
            flush=True,
        )
        print(
            f"  h_rel: mean={summary['h_rel_mean_m']:.4f} m (bias={summary['h_rel_bias_m']:+.4f} m), "
            f"range=[{summary['h_rel_min_m']:.4f}, {summary['h_rel_max_m']:.4f}] m, RMSE={summary['h_rmse_m']:.4f} m | "
            f"L0_mean=({summary['L0_mean_m'][0]:.3f}, {summary['L0_mean_m'][1]:.3f}) m",
            flush=True,
        )
        print(
            f"  roll: mean={summary['roll_mean_deg']:+.2f}, std={summary['roll_std_deg']:.2f}, max={summary['roll_abs_max_deg']:.2f} deg | "
            f"pitch: mean={summary['pitch_mean_deg']:+.2f}, std={summary['pitch_std_deg']:.2f}, max={summary['pitch_abs_max_deg']:.2f} deg",
            flush=True,
        )
        print(
            f"  tau_leg_rms(lf0,lf1,rf0,rf1)={[round(x,2) for x in summary['tau_leg_rms_nm']]} Nm | "
            f"LR_asym(hip/knee)=({tau_hip_sym_diff:.2f}/{tau_knee_sym_diff:.2f}) Nm | jitter={tau_leg_jitter:.2f} Nm | "
            f"act_clip_per_dim={[round(x,2) for x in summary['act_clip_frac_per_dim']]}",
            flush=True,
        )
        if dw_resample_stats is not None:
            print(f"  [DreamWaQ ON-DIST RESAMPLE] {json.dumps(dw_resample_stats)}", flush=True)
        print(f"  Videos: {side_path} , {top_path}", flush=True)
    finally:
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()

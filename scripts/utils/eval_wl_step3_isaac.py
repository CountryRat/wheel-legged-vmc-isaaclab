# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Collect exact matched Isaac Lab flat & rough metrics (same schema as MuJoCo run_eval.py)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True, choices=["HIM+VMC", "DreamWaQ+VMC", "HIM+JointPD"])
parser.add_argument("--suite", type=str, required=True, choices=["flat", "rough"])
parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
parser.add_argument("--duration_s", type=float, default=10.0)
parser.add_argument("--out_json", type=str, required=True)
args_cli, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

import agent_tasks  # noqa: F401
import agent_world  # noqa: F401
from agent_rl.rsl_rl.env import RslRlVecEnvWrapper as CustomVecEnvWrapper
from agent_rl.rsl_rl.runners import OnPolicyDreamWaqRunner, OnPolicyHIMRunner

MODEL_SPECS = {
    "HIM+VMC": {
        "task_flat": "Robotics-Wheelbipe-WL-VMC-Flat-HIM-v0",
        "task_rough": "Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0",
        "ckpt": "logs/rsl_rl/wheelbipe_wl_vmc_rough_him/2026-12-08_13-42-47_wl_rough_him_vmc_800/model_799.pt",
        "runner": "him",
    },
    "DreamWaQ+VMC": {
        "task_flat": "Robotics-Wheelbipe-WL-VMC-Flat-DreamWaQ-v0",
        "task_rough": "Robotics-Wheelbipe-WL-VMC-Rough-DreamWaQ-v0",
        "ckpt": "logs/rsl_rl/wheelbipe_wl_vmc_rough_dreamwaq/2026-12-08_13-49-44_wl_rough_dreamwaq_vmc_800/model_799.pt",
        "runner": "dreamwaq",
    },
    "HIM+JointPD": {
        "task_flat": "Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0",
        "task_rough": "Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0",
        "ckpt": "logs/rsl_rl/wheelbipe_wl_jointpd_rough_him/2026-12-08_13-57-16_wl_rough_him_jointpd_800/model_799.pt",
        "runner": "him",
    },
}

FLAT_SCENARIOS = [("stand", (0.0, 0.0, 0.15)), ("straight", (0.5, 0.0, 0.15)), ("turn", (0.3, 0.8, 0.15))]
ROUGH_GROUPS = [
    ("plane_for_wl", [(1, 0), (3, 1), (5, 0)], (0.5, 0.0, 0.15)),
    ("slope_for_wl_low", [(1, 2), (3, 3), (5, 2)], (0.5, 0.0, 0.15)),
    ("inv_slope_for_wl_low", [(1, 4), (3, 5), (5, 4)], (0.5, 0.0, 0.15)),
    ("random_uniform_for_wl", [(1, 6), (3, 7), (5, 6)], (0.5, 0.0, 0.15)),
]


def _agg(trials):
    n = len(trials)
    surv = sum(1 for t in trials if t["survived_10s"])
    return {
        "n_trials": n,
        "survived": surv,
        "survival_str": f"{surv}/{n}",
        "first_fall_s_mean": float(np.mean([t["first_fall_s"] for t in trials])),
        "first_fall_s_min": float(np.min([t["first_fall_s"] for t in trials])),
        "net_d_cmd_m": float(np.mean([t["net_d_cmd_m"] for t in trials])),
        "net_d_lat_abs_m": float(np.mean([abs(t["net_d_lat_m"]) for t in trials])),
        "vx_rmse": float(np.mean([t["vx_rmse"] for t in trials])),
        "wz_rmse": float(np.mean([t["wz_rmse"] for t in trials])),
        "h_bias_m": float(np.mean([t["h_bias_m"] for t in trials])),
        "h_rmse": float(np.mean([t["h_rmse"] for t in trials])),
        "act_clip_rate": float(np.mean([t["act_clip_rate"] for t in trials])),
        "leg_sat_rate": float(np.mean([t["leg_sat_rate"] for t in trials])),
        "whl_sat_rate": float(np.mean([t["whl_sat_rate"] for t in trials])),
    }


def main() -> None:
    spec = MODEL_SPECS[args_cli.model]
    is_rough = args_cli.suite == "rough"
    task = spec["task_rough"] if is_rough else spec["task_flat"]
    seeds = list(args_cli.seeds)
    n_sd = len(seeds)
    n_groups = len(ROUGH_GROUPS) if is_rough else len(FLAT_SCENARIOS)
    total_envs = n_groups * n_sd

    env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=total_envs)
    if not is_rough:
        env_cfg.terrain.terrain_type = "plane"
        env_cfg.terrain.terrain_generator = None
        env_cfg.spawn_z_clearance = 0.0
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), float(args_cli.duration_s) + 5.0)
    env_cfg.fixed_command = (0.0, 0.0, 0.15)

    raw_env = gym.make(task, cfg=env_cfg)
    try:
        agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        wrapped = CustomVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        runner_cls = OnPolicyHIMRunner if spec["runner"] == "him" else OnPolicyDreamWaqRunner
        runner = runner_cls(wrapped, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
        runner.load(spec["ckpt"])
        policy = runner.get_inference_policy(device="cuda:0")

        u = raw_env.unwrapped
        t_origins = getattr(u.terrain, "terrain_origins", None)
        root_poses = torch.zeros((total_envs, 7), device="cuda:0")
        joint_pos = u.robot.data.default_joint_pos.clone()
        cmd_tensor = torch.zeros((total_envs, 3), device="cuda:0")
        yaws0 = np.zeros(total_envs, dtype=np.float64)
        meta_list = []

        for g_i in range(n_groups):
            if is_rough:
                g_name, rc_list, cmd = ROUGH_GROUPS[g_i]
            else:
                g_name, cmd = FLAT_SCENARIOS[g_i]
            for s_i, sd in enumerate(seeds):
                idx = g_i * n_sd + s_i
                rng = np.random.default_rng(int(sd))
                dx = float(rng.uniform(-0.25, 0.25))
                dy = float(rng.uniform(-0.25, 0.25))
                dyaw = float(rng.uniform(-0.35, 0.35))
                d_hip = float(rng.uniform(-0.06, 0.06))
                d_knee = float(rng.uniform(-0.06, 0.06))
                yaws0[idx] = dyaw
                if is_rough:
                    r, c = rc_list[s_i % len(rc_list)]
                    origin = t_origins[r, c].clone()
                    tkey = f"{g_name}_r{r}_c{c}"
                else:
                    origin = u.terrain.env_origins[idx].clone()
                    tkey = "flat"
                pos = origin.clone()
                pos[0] += dx
                pos[1] += dy
                pos[2] += float(u.robot.data.default_root_state[idx, 2].item()) + float(u.cfg.spawn_z_clearance)
                q_yaw = math_utils.quat_from_euler_xyz(
                    torch.tensor([0.0], device="cuda:0"),
                    torch.tensor([0.0], device="cuda:0"),
                    torch.tensor([dyaw], device="cuda:0"),
                )[0]
                root_poses[idx, :3] = pos
                root_poses[idx, 3:] = q_yaw
                lf0, lf1, _, rf0, rf1, _ = u._wl_joint_ids
                joint_pos[idx, lf0] += d_hip
                joint_pos[idx, lf1] += d_knee
                joint_pos[idx, rf0] -= d_hip
                joint_pos[idx, rf1] -= d_knee
                cmd_tensor[idx] = torch.tensor(cmd, device="cuda:0")
                meta_list.append((g_name, sd, tkey, cmd))

        obs = u.apply_paired_initial_state(
            torch.arange(total_envs, device="cuda:0"), root_poses, joint_pos=joint_pos, commands=cmd_tensor
        )
        p0_xy = root_poses[:, :2].detach().cpu().numpy().astype(np.float64).copy()
        last_valid_xy = p0_xy.copy()

        n_steps = int(round(args_cli.duration_s / u.step_dt))
        alive = torch.ones(total_envs, dtype=torch.bool, device="cuda:0")
        valid_steps = torch.zeros(total_envs, device="cuda:0")
        first_fall_s = torch.full((total_envs,), float(args_cli.duration_s), device="cuda:0")
        vx_sq = torch.zeros(total_envs, device="cuda:0")
        wz_sq = torch.zeros(total_envs, device="cuda:0")
        h_sum = torch.zeros(total_envs, device="cuda:0")
        h_sq = torch.zeros(total_envs, device="cuda:0")
        act_c = torch.zeros(total_envs, device="cuda:0")
        leg_c = torch.zeros(total_envs, device="cuda:0")
        whl_c = torch.zeros(total_envs, device="cuda:0")

        with torch.inference_mode():
            for step in range(n_steps):
                u.commands.copy_(cmd_tensor)
                obs, _, _, _ = wrapped.step(policy(obs))
                u.commands.copy_(cmd_tensor)
                term = u.reset_terminated
                newly = term & alive
                first_fall_s = torch.where(newly, torch.full_like(first_fall_s, (step + 1) * u.step_dt), first_fall_s)
                sv = alive & (~term)
                m = sv.float()
                valid_steps += m
                vx = u.robot.data.root_lin_vel_b[:, 0]
                wz = u.robot.data.root_ang_vel_b[:, 2]
                _, gz = u._get_height_scan_and_ground_z()
                h_err = (u.robot.data.root_pos_w[:, 2] - gz) - cmd_tensor[:, 2]
                vx_sq += m * (vx - cmd_tensor[:, 0]) ** 2
                wz_sq += m * (wz - cmd_tensor[:, 1]) ** 2
                h_sum += m * h_err
                h_sq += m * h_err ** 2
                act_c += m * (u._raw_actions.abs() > u.cfg.action_clip).any(dim=-1).float()
                leg_c += m * (u._last_raw_efforts[:, u._leg_local_ids].abs() > u.cfg.leg_effort_limit).any(dim=-1).float()
                whl_c += m * (u._last_raw_efforts[:, u._wheel_local_ids].abs() > u.cfg.wheel_effort_limit).any(dim=-1).float()

                xy_now = u.robot.data.root_pos_w[:, :2].detach().cpu().numpy().astype(np.float64)
                sv_np = sv.detach().cpu().numpy()
                last_valid_xy[sv_np] = xy_now[sv_np]
                alive &= ~term

        trials_by_group = {}
        all_trials = []
        for idx, (g_name, sd, tkey, cmd) in enumerate(meta_list):
            denom = max(float(valid_steps[idx].item()), 1.0)
            dp = last_valid_xy[idx] - p0_xy[idx]
            hvec = np.array([math.cos(yaws0[idx]), math.sin(yaws0[idx])])
            lvec = np.array([-math.sin(yaws0[idx]), math.cos(yaws0[idx])])
            tr = {
                "engine": "isaac",
                "seed": int(sd),
                "terrain_key": tkey,
                "cmd": list(cmd),
                "survived_10s": bool(alive[idx].item()),
                "first_fall_s": round(float(first_fall_s[idx].item()), 3),
                "net_d_cmd_m": float(np.dot(dp, hvec)),
                "net_d_lat_m": float(np.dot(dp, lvec)),
                "vx_rmse": math.sqrt(float(vx_sq[idx].item()) / denom),
                "wz_rmse": math.sqrt(float(wz_sq[idx].item()) / denom),
                "h_bias_m": float(h_sum[idx].item()) / denom,
                "h_rmse": math.sqrt(float(h_sq[idx].item()) / denom),
                "act_clip_rate": float(act_c[idx].item()) / denom,
                "leg_sat_rate": float(leg_c[idx].item()) / denom,
                "whl_sat_rate": float(whl_c[idx].item()) / denom,
            }
            trials_by_group.setdefault(g_name, []).append(tr)
            all_trials.append(tr)

        out_obj = {
            "model": args_cli.model,
            "suite": args_cli.suite,
            "groups": {k: {"summary": _agg(v), "trials": v} for k, v in trials_by_group.items()},
            "overall": _agg(all_trials),
        }
        out_p = Path(args_cli.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        ov = out_obj["overall"]
        print(
            f"[ISAAC {args_cli.model:12s} | {args_cli.suite:5s}] surv={ov['survival_str']} | "
            f"dx={ov['net_d_cmd_m']:+.2f}m | vx={ov['vx_rmse']:.3f} | wz={ov['wz_rmse']:.3f} | "
            f"h_bias={ov['h_bias_m']:+.4f}m (RMSE={ov['h_rmse']:.4f}m) | "
            f"sat={ov['act_clip_rate']:.1%}/{ov['leg_sat_rate']:.1%}/{ov['whl_sat_rate']:.1%}",
            flush=True,
        )
    finally:
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()

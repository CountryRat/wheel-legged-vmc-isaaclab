# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Self-contained physics/control health check and 3-seed functional benchmark for WL VMC."""

from __future__ import annotations

import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="WL VMC health check and functional evaluation.")
parser.add_argument("--mode", choices=["check_fixed", "check_floating", "eval"], default="check_floating")
parser.add_argument("--task", type=str, default="Robotics-Wheelbipe-WL-VMC-Flat-v0")
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
parser.add_argument("--eval_duration_s", type=float, default=10.0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import agent_world  # noqa: F401
import agent_tasks  # noqa: F401
from agent_world.assets.wheelbipe_wl import WL_JOINT_NAMES, build_wheelbipe_wl_cfg
from agent_tasks.direct.wheelbipe.wheelbipe_wl.env_cfg import WheelbipeWLVmcFlatEnvCfg
from agent_tasks.direct.wheelbipe.wheelbipe_wl.vmc import compute_virtual_leg_state


def _run_fixed_base_impulse_check() -> None:
    """Verify leg & wheel sign conventions under fixed-base suspended conditions."""
    print("\n=== [CHECK 1] Fixed-base leg & wheel sign / impulse check ===")
    cfg = WheelbipeWLVmcFlatEnvCfg()
    cfg.scene.num_envs = 1
    cfg.robot_cfg = build_wheelbipe_wl_cfg(fix_base=True, init_pos=(0.0, 0.0, 0.60)).replace(
        prim_path="/World/envs/env_.*/Robot"
    )
    cfg.fixed_command = (0.0, 0.0, 0.15)
    env = gym.make(args_cli.task, cfg=cfg)
    u = env.unwrapped
    obs, _ = env.reset()

    # Check joint names, limits, drive gains
    jnames = tuple(u.robot.joint_names[i] for i in u._wl_joint_ids)
    assert jnames == WL_JOINT_NAMES, f"Joint order mismatch: {jnames}"
    jlim = u.robot.data.soft_joint_pos_limits[0, u._wl_joint_ids_tensor].cpu().tolist()
    stiff = u.robot.data.joint_stiffness[0, u._wl_joint_ids_tensor].cpu().tolist()
    damp = u.robot.data.joint_damping[0, u._wl_joint_ids_tensor].cpu().tolist()
    print(f"  Ordered joints: {jnames}")
    print(f"  Joint pos limits: {[[round(a, 4), round(b, 4)] for a, b in jlim]}")
    print(f"  Actuator/sim stiffness: {stiff}, damping: {damp}")
    assert all(abs(s) < 1e-6 for s in stiff) and all(abs(d) < 1e-6 for d in damp), "Expected zero drive gains!"

    # 1a. Leg radial extension impulse (+L0 ref on both legs)
    jpos0, jvel0 = u._get_ordered_joint_state()
    L0_start, th0_start, _, _, _, _ = compute_virtual_leg_state(jpos0, jvel0)
    act_ext = torch.tensor([[0.0, 0.8, 0.0, 0.0, 0.8, 0.0]], device=u.device)  # Lref = 0.255 > 0.237
    for _ in range(15):
        env.step(act_ext)
    jpos1, jvel1 = u._get_ordered_joint_state()
    L0_ext, th0_ext, _, _, _, _ = compute_virtual_leg_state(jpos1, jvel1)
    print(f"  Leg extend pulse:  L0 {L0_start[0].tolist()} -> {L0_ext[0].tolist()} (delta={(L0_ext - L0_start)[0].tolist()})")

    # 1b. Leg theta impulse (+theta ref on both legs)
    env.reset()
    jpos0, jvel0 = u._get_ordered_joint_state()
    L0_start, th0_start, _, _, _, _ = compute_virtual_leg_state(jpos0, jvel0)
    act_th = torch.tensor([[0.6, 0.62, 0.0, 0.6, 0.62, 0.0]], device=u.device)
    for _ in range(15):
        env.step(act_th)
    jpos1, jvel1 = u._get_ordered_joint_state()
    L0_th, th0_th, _, _, _, _ = compute_virtual_leg_state(jpos1, jvel1)
    print(f"  Leg theta pulse:   th {th0_start[0].tolist()} -> {th0_th[0].tolist()} (delta={(th0_th - th0_start)[0].tolist()})")

    # 1c. Wheel positive velocity commands (spin > 2*pi to verify continuous joint!)
    env.reset()
    act_w = torch.tensor([[0.0, 0.62, 1.0, 0.0, 0.62, 1.0]], device=u.device)
    accum_rot = [0.0, 0.0]
    for _ in range(120):
        obs, _, _, _, _ = env.step(act_w)
        jvel_step = u._get_ordered_joint_state()[1][0, [2, 5]].cpu().tolist()
        accum_rot[0] += jvel_step[0] * u.step_dt
        accum_rot[1] += jvel_step[1] * u.step_dt
    jpos_w, jvel_w = u._get_ordered_joint_state()
    wpos = jpos_w[0, [2, 5]].cpu().tolist()
    wvel = jvel_w[0, [2, 5]].cpu().tolist()
    obs_wpos = obs["policy"][0, 17:19].cpu().tolist()
    print(f"  Continuous wheel test (1.2s, +10 rad/s ref): integrated_rot={[round(x, 2) for x in accum_rot]} rad, raw_pos={[round(x, 3) for x in wpos]}, vel={[round(x, 3) for x in wvel]}, wrapped_obs_pos={[round(x, 3) for x in obs_wpos]}")
    assert accum_rot[0] > 2.0 * math.pi and accum_rot[1] > 2.0 * math.pi, "Wheels did not rotate continuously past 2*pi!"
    assert all(-math.pi - 1e-4 <= v <= math.pi + 1e-4 for v in obs_wpos), "Wrapped wheel obs out of [-pi, pi]!"
    env.close()


def _run_floating_base_checks() -> None:
    """Verify wheel-ground contact, single/dual wheel motion signs, zero-action free fall, and partial reset."""
    print("\n=== [CHECK 2] Floating-base wheel contact, wheel motion signs, zero-action & partial reset ===")
    cfg = WheelbipeWLVmcFlatEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.fixed_command = (0.0, 0.0, 0.15)
    env = gym.make(args_cli.task, cfg=cfg)
    u = env.unwrapped

    # Device & cloning consistency
    obs, _ = env.reset()
    assert obs["policy"].shape == (args_cli.num_envs, 27), f"Unexpected obs shape {obs['policy'].shape}"
    assert obs["policy"].device == torch.device(u.device)
    assert torch.isfinite(obs["policy"]).all()

    # Check initial wheel body z and contact
    w_z0 = u.robot.data.body_pos_w[:, u._robot_wheel_body_ids, 2] - u.scene.env_origins[:, 2:3]
    b_z0 = u.robot.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
    print(f"  At reset: base_z={b_z0[0].item():.4f} m, wheel_center_z={w_z0[0].tolist()} m (expected ~0.0675 + clearance)")

    # Run 250 steps (2.5 s) of zero action on floating base to record landing, contact, tip-over time
    zero_act = torch.zeros((args_cli.num_envs, 6), device=u.device)
    first_contact_t = None
    first_term_t = None
    first_term_reason = None
    substep_ok = True
    max_leg_eff = 0.0
    max_wheel_eff = 0.0
    leg_sat_steps = 0
    wheel_sat_steps = 0
    total_steps = 0

    for step in range(250):
        obs, rew, term, trunc, info = env.step(zero_act)
        total_steps += 1
        if u._step_substep_calls != cfg.decimation:
            substep_ok = False
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
        assert torch.isfinite(u._last_efforts).all()

        eff_l = u._last_efforts[:, u._leg_local_ids].abs().max().item()
        eff_w = u._last_efforts[:, u._wheel_local_ids].abs().max().item()
        max_leg_eff = max(max_leg_eff, eff_l)
        max_wheel_eff = max(max_wheel_eff, eff_w)
        leg_sat_steps += int((u._last_raw_efforts[:, u._leg_local_ids].abs() > cfg.leg_effort_limit).any().item())
        wheel_sat_steps += int((u._last_raw_efforts[:, u._wheel_local_ids].abs() > cfg.wheel_effort_limit).any().item())

        w_forces = torch.linalg.norm(u.contact_sensor.data.net_forces_w[0, u._wheel_contact_ids, :], dim=-1)
        if first_contact_t is None and (w_forces > 1.0).all().item():
            first_contact_t = (step + 1) * u.step_dt
            wz_c = (u.robot.data.body_pos_w[0, u._robot_wheel_body_ids, 2] - u.scene.env_origins[0, 2]).tolist()
            bz_c = (u.robot.data.root_pos_w[0, 2] - u.scene.env_origins[0, 2]).item()
            print(f"  First dual-wheel ground contact at t={first_contact_t:.3f}s: wheel_forces={w_forces.tolist()} N, wheel_z={wz_c}, base_z={bz_c:.4f} m")

        if first_term_t is None and term[0].item():
            first_term_t = (step + 1) * u.step_dt
            tr = u.extras.get("term_reasons", {})
            reasons = [k for k in ("base_contact", "flipped", "non_finite") if k in tr and tr[k][0].item()]
            first_term_reason = ",".join(reasons)

    print(
        f"  Zero-action floating-base summary (2.5s): substep_ok={substep_ok}, "
        f"max_leg_eff={max_leg_eff:.2f} Nm (<=30), max_wheel_eff={max_wheel_eff:.2f} Nm (<=5), "
        f"leg_sat_steps={leg_sat_steps}/{total_steps}, wheel_sat_steps={wheel_sat_steps}/{total_steps}, "
        f"first_term_t={first_term_t}s ({first_term_reason})"
    )
    assert substep_ok
    assert max_leg_eff <= cfg.leg_effort_limit + 1e-4
    assert max_wheel_eff <= cfg.wheel_effort_limit + 1e-4

    # Single-wheel and dual-wheel motion sign tests on ground (20 steps = 0.20s after settling 5 steps)
    wheel_cases = [
        ("left_wheel_+5",  [0.0, 0.62,  0.5, 0.0, 0.62,  0.0]),
        ("right_wheel_+5", [0.0, 0.62,  0.0, 0.0, 0.62,  0.5]),
        ("both_same_+5",   [0.0, 0.62,  0.5, 0.0, 0.62,  0.5]),
        ("mirror_L+5_R-5", [0.0, 0.62,  0.5, 0.0, 0.62, -0.5]),
    ]
    for cname, act_list in wheel_cases:
        env.reset()
        act_t = torch.tensor([act_list], device=u.device).repeat(args_cli.num_envs, 1)
        for _ in range(15):
            env.step(act_t)
        vx = u.robot.data.root_lin_vel_b[0, 0].item()
        wz = u.robot.data.root_ang_vel_b[0, 2].item()
        wvel = u._get_ordered_joint_state()[1][0, [2, 5]].cpu().tolist()
        print(f"  Wheel sign test [{cname:14s}]: vx={vx:+.3f} m/s, wz={wz:+.3f} rad/s, wheel_vel={wvel}")

    # Partial reset isolation test: advance all envs 10 steps with distinct actions, then reset env 0 only
    env.reset()
    distinct_act = torch.zeros((args_cli.num_envs, 6), device=u.device)
    distinct_act[0] = torch.tensor([0.2, 0.3, 0.4, 0.2, 0.3, -0.4], device=u.device)
    distinct_act[1] = torch.tensor([-0.1, 0.5, -0.3, -0.1, 0.5, 0.3], device=u.device)
    for _ in range(10):
        env.step(distinct_act)
    env1_pos_before = u.robot.data.root_pos_w[1].clone()
    env1_act_before = u._actions[1].clone()
    env1_ep_before = u.episode_length_buf[1].clone()

    u._reset_idx(torch.tensor([0], dtype=torch.long, device=u.device))
    obs_after_partial = u._get_observations()["policy"]
    assert torch.allclose(u.robot.data.root_pos_w[1], env1_pos_before), "Partial reset corrupted env 1 root_pos!"
    assert torch.allclose(u._actions[1], env1_act_before), "Partial reset corrupted env 1 actions!"
    assert u.episode_length_buf[1].item() == env1_ep_before.item(), "Partial reset corrupted env 1 ep_len!"
    assert torch.allclose(obs_after_partial[0, 21:27], torch.zeros(6, device=u.device)), "Env 0 last_action not zeroed!"
    assert torch.isfinite(obs_after_partial).all()
    # One more step to verify reset env produces finite effort
    obs_next, _, _, _, _ = env.step(zero_act)
    assert torch.isfinite(obs_next["policy"]).all() and torch.isfinite(u._last_efforts).all()
    print("  Partial reset isolation check PASSED (env 0 cleanly reset; env 1 untouched; post-reset obs/effort finite).")

    env.close()


def _run_functional_eval() -> None:
    """Evaluate trained policy vs zero-action baseline on 3 fixed seeds x 10s scenarios."""
    assert args_cli.checkpoint and os.path.isfile(args_cli.checkpoint), f"Missing checkpoint: {args_cli.checkpoint}"
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    scenarios = [
        ("stand",    (0.0, 0.0, 0.15)),
        ("straight", (0.5, 0.0, 0.15)),
        ("turn",     (0.3, 0.8, 0.15)),
    ]

    n_sc = len(scenarios)
    n_sd = len(args_cli.seeds)
    n_mode_envs = n_sc * n_sd
    total_envs = 2 * n_mode_envs  # [0:n_mode_envs] trained_policy, [n_mode_envs:] zero_action

    cfg = WheelbipeWLVmcFlatEnvCfg()
    cfg.scene.num_envs = total_envs
    cfg.episode_length_s = max(args_cli.eval_duration_s + 5.0, 20.0)
    cfg.command_resampling_time_s = 1e6
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    raw_env = gym.make(args_cli.task, cfg=cfg)
    wrapped_env = RslRlVecEnvWrapper(raw_env)
    runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=raw_env.unwrapped.device)

    u = raw_env.unwrapped
    n_steps = int(round(args_cli.eval_duration_s / u.step_dt))

    # Build per-env fixed command tensor for both modes (identical initial state & commands)
    cmd_tensor = torch.zeros((total_envs, 3), dtype=torch.float32, device=u.device)
    for mode_idx in range(2):
        offset = mode_idx * n_mode_envs
        for sc_i, (_, cmd_tuple) in enumerate(scenarios):
            for sd_i in range(n_sd):
                idx = offset + sc_i * n_sd + sd_i
                cmd_tensor[idx, 0] = cmd_tuple[0]
                cmd_tensor[idx, 1] = cmd_tuple[1]
                cmd_tensor[idx, 2] = cmd_tuple[2]

    print(
        f"\n=== Functional Eval ({args_cli.eval_duration_s:.1f}s = {n_steps} steps per scenario, "
        f"seeds={args_cli.seeds}, parallel_envs={total_envs}) ===",
        flush=True,
    )
    print(f"Checkpoint: {args_cli.checkpoint}\n", flush=True)

    torch.manual_seed(args_cli.seeds[0])
    u.commands.copy_(cmd_tensor)
    u.command[:, 0] = cmd_tensor[:, 0]
    u.command[:, 1] = 0.0
    u.command[:, 2] = cmd_tensor[:, 1]
    obs_td = wrapped_env.get_observations()

    vx_err_sq_sum = torch.zeros(total_envs, device=u.device)
    wz_err_sq_sum = torch.zeros(total_envs, device=u.device)
    h_err_sq_sum = torch.zeros(total_envs, device=u.device)
    first_fall_s = torch.full((total_envs,), args_cli.eval_duration_s, device=u.device)
    has_fallen = torch.zeros(total_envs, dtype=torch.bool, device=u.device)
    reset_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)
    bc_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)
    fl_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)
    nf_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)
    to_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)
    act_clip_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)
    leg_sat_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)
    whl_sat_counts = torch.zeros(total_envs, dtype=torch.long, device=u.device)

    with torch.inference_mode():
        for step in range(n_steps):
            u.commands.copy_(cmd_tensor)
            act = policy(obs_td).clone()
            act[n_mode_envs:] = 0.0
            obs_td, _, _, _ = wrapped_env.step(act)
            u.commands.copy_(cmd_tensor)

            vx = u.robot.data.root_lin_vel_b[:, 0]
            wz = u.robot.data.root_ang_vel_b[:, 2]
            bz = u.robot.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
            vx_err_sq_sum += (vx - cmd_tensor[:, 0]) ** 2
            wz_err_sq_sum += (wz - cmd_tensor[:, 1]) ** 2
            h_err_sq_sum += (bz - cmd_tensor[:, 2]) ** 2

            act_clip_counts += (u._raw_actions.abs() > u.cfg.action_clip).any(dim=-1).long()
            leg_sat_counts += (u._last_raw_efforts[:, u._leg_local_ids].abs() > u.cfg.leg_effort_limit).any(dim=-1).long()
            whl_sat_counts += (u._last_raw_efforts[:, u._wheel_local_ids].abs() > u.cfg.wheel_effort_limit).any(dim=-1).long()

            term = u.reset_terminated
            trunc = u.reset_time_outs
            newly_fallen = term & (~has_fallen)
            first_fall_s = torch.where(newly_fallen, torch.full_like(first_fall_s, (step + 1) * u.step_dt), first_fall_s)
            has_fallen |= term
            reset_counts += (term | trunc).long()
            tr = u.extras.get("term_reasons", {})
            if "base_contact" in tr:
                bc_counts += (term & tr["base_contact"]).long()
            if "flipped" in tr:
                fl_counts += (term & tr["flipped"]).long()
            if "non_finite" in tr:
                nf_counts += (term & tr["non_finite"]).long()
            to_counts += trunc.long()

    for mode_idx, mode_name in enumerate(("trained_policy", "zero_action")):
        print(f"--- Mode: {mode_name} ---", flush=True)
        offset = mode_idx * n_mode_envs
        for sc_i, (sc_name, cmd_tuple) in enumerate(scenarios):
            sl = slice(offset + sc_i * n_sd, offset + (sc_i + 1) * n_sd)
            vx_rmse = torch.sqrt(vx_err_sq_sum[sl] / n_steps).mean().item()
            wz_rmse = torch.sqrt(wz_err_sq_sum[sl] / n_steps).mean().item()
            h_rmse = torch.sqrt(h_err_sq_sum[sl] / n_steps).mean().item()
            falls = [round(x, 2) for x in first_fall_s[sl].cpu().tolist()]
            resets = int(reset_counts[sl].sum().item())
            rc = {
                "base_contact": int(bc_counts[sl].sum().item()),
                "flipped": int(fl_counts[sl].sum().item()),
                "non_finite": int(nf_counts[sl].sum().item()),
                "time_out": int(to_counts[sl].sum().item()),
            }
            denom = n_sd * n_steps
            a_sat = act_clip_counts[sl].sum().item() / denom
            l_sat = leg_sat_counts[sl].sum().item() / denom
            w_sat = whl_sat_counts[sl].sum().item() / denom
            print(
                f"  [{sc_name:8s} cmd={cmd_tuple}] "
                f"first_fall_s={falls} | "
                f"vx_RMSE={vx_rmse:.3f} m/s | "
                f"wz_RMSE={wz_rmse:.3f} rad/s | "
                f"h_RMSE={h_rmse:.4f} m | "
                f"resets={resets} {rc} | "
                f"sat(act/leg/whl)={a_sat:.2%}/{l_sat:.2%}/{w_sat:.2%}",
                flush=True,
            )
    raw_env.close()


if __name__ == "__main__":
    try:
        if args_cli.mode == "check_fixed":
            _run_fixed_base_impulse_check()
        elif args_cli.mode == "check_floating":
            _run_floating_base_checks()
        else:
            _run_functional_eval()
    finally:
        simulation_app.close()

# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Step 2 verification and paired closed-loop evaluation suite for WL HIM / DreamWaQ / JointPD."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

parser = argparse.ArgumentParser(description="WL Step 2 checks and paired evaluation.")
parser.add_argument(
    "--mode",
    type=str,
    default="check_alg",
    choices=[
        "check_alg",
        "check_flat_interface",
        "check_rough_terrain",
        "check_jointpd",
        "eval_flat",
        "eval_rough",
    ],
)
parser.add_argument("--task", type=str, default="Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0")
parser.add_argument("--checkpoint", type=str, default="")
parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
parser.add_argument("--eval_duration_s", type=float, default=10.0)
parser.add_argument("--save_json", type=str, default="")
parser.add_argument("--headless", action="store_true", default=False)
parser.add_argument("--device", type=str, default="cuda:0")
args_cli, _ = parser.parse_known_args()


def _run_alg_unit_checks() -> None:
    """Pure PyTorch checks: HIM column slices, DreamWaQ all-done batch skip, privilege independence."""
    import torch
    from agent_rl.rsl_rl.algorithms.ppo_dreamwaq import PPODreamWaq
    from agent_rl.rsl_rl.modules.actor_critic_dreamwaq import ActorCriticDreamWaq
    from agent_rl.rsl_rl.modules.actor_critic_him import ActorCriticHIM
    from agent_rl.rsl_rl.modules.him_estimator import HIMEstimator
    from agent_rl.rsl_rl.storage.rollout_storage import RolloutStorageDreamWaq

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"=== [check_alg] Running pure PyTorch algorithm checks on {device} ===", flush=True)

    # 1. HIMEstimator exact column slice verification (WL vs V14 default)
    B, D = 16, 65
    col_ids = torch.arange(D, dtype=torch.float32, device=device).unsqueeze(0).expand(B, D) + 100.0
    hist = torch.randn(B, 135, device=device)

    # WL explicit slices: vel=[27:30], next_obs=[0:27]
    est_wl = HIMEstimator(
        temporal_steps=5,
        num_one_step_obs=27,
        num_estimate=3,
        vel_slice=(27, 30),
        next_obs_slice=(0, 27),
    ).to(device)
    captured_wl = {}

    def _hook_wl(_m, inp, _out):
        captured_wl["next_obs"] = inp[0].detach().clone()

    h1 = est_wl.target.register_forward_hook(_hook_wl)
    # Also verify exact vel target by setting encoder output to zero -> mse_loss == mean(vel^2)
    with torch.no_grad():
        for p in est_wl.encoder.parameters():
            p.zero_()
    est_loss_wl, swap_loss_wl = est_wl.update(hist, col_ids)
    h1.remove()
    expected_next_obs_wl = col_ids[:, 0:27]
    expected_vel_mse_wl = float(torch.mean(col_ids[:, 27:30] ** 2).item())
    assert torch.equal(captured_wl["next_obs"], expected_next_obs_wl), "WL HIM next_obs slice mismatch!"
    assert abs(est_loss_wl - expected_vel_mse_wl) < 1e-3, (
        f"WL HIM vel slice mismatch: got mse={est_loss_wl}, expected={expected_vel_mse_wl}"
    )
    print(
        f"  [PASS] WL HIMEstimator slices: next_obs cols=[0..26] exact, vel cols=[27..29] "
        f"(mse={est_loss_wl:.3f} vs expected {expected_vel_mse_wl:.3f}), swap={swap_loss_wl:.4f}",
        flush=True,
    )

    # Legacy V14 default slices: vel=[27:30], next_obs=[3:30]
    est_v14 = HIMEstimator(temporal_steps=5, num_one_step_obs=27, num_estimate=3).to(device)
    captured_v14 = {}

    def _hook_v14(_m, inp, _out):
        captured_v14["next_obs"] = inp[0].detach().clone()

    h2 = est_v14.target.register_forward_hook(_hook_v14)
    est_v14.update(hist, col_ids)
    h2.remove()
    assert torch.equal(captured_v14["next_obs"], col_ids[:, 3:30]), "Legacy V14 HIM slice changed!"
    print("  [PASS] Legacy V14 HIMEstimator default slice preserved: next_obs cols=[3..29]", flush=True)

    # 2. PPODreamWaq all-done minibatch check (CENet must skip update, PPO must update cleanly)
    torch.manual_seed(0)
    ac_dw = ActorCriticDreamWaq(
        num_actor_obs=27,
        num_critic_obs=65,
        num_actions=6,
        num_estimate=3,
        cenet_in_dim=135,
        cenet_out_dim=19,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        adaboot_mode="off",
    ).to(device)
    alg_dw = PPODreamWaq(ac_dw, num_learning_epochs=2, num_mini_batches=2, device=device)
    obs_shapes = {"policy": 27, "policy_hist": 135, "critic": 65, "prev_critic": 65}
    alg_dw.init_storage(num_envs=8, num_transitions_per_env=4, observations_shape=obs_shapes, action_shape=6)

    for _ in range(4):
        obs_d = {k: torch.randn(8, v, device=device) for k, v in obs_shapes.items()}
        next_obs_d = {k: torch.randn(8, v, device=device) for k, v in obs_shapes.items()}
        _ = alg_dw.act(obs_d)
        alg_dw.process_env_step(
            rewards=torch.randn(8, device=device),
            dones=torch.ones(8, device=device),  # ALL DONE!
            extras={},
            next_obs_dict=next_obs_d,
        )
    alg_dw.compute_returns({k: torch.randn(8, v, device=device) for k, v in obs_shapes.items()})

    decoder_before = [p.detach().clone() for p in ac_dw.decoder.parameters()]
    actor_before = [p.detach().clone() for p in ac_dw.actor.parameters()]
    losses_all_done = alg_dw.update()
    decoder_diff = max((p - b).abs().max().item() for p, b in zip(ac_dw.decoder.parameters(), decoder_before))
    actor_diff = max((p - b).abs().max().item() for p, b in zip(ac_dw.actor.parameters(), actor_before))
    assert decoder_diff == 0.0, f"CENet decoder updated on all-done batch! max_diff={decoder_diff}"
    assert len(alg_dw.vae_optimizer.state) == 0, "vae_optimizer stepped on all-done batch!"
    assert losses_all_done["recon"] == 0.0 and losses_all_done["est"] == 0.0 and losses_all_done["kld"] == 0.0
    assert actor_diff > 0.0, "PPO actor did NOT update on all-done batch!"
    assert all(math.isfinite(v) for v in losses_all_done.values()), f"Non-finite loss: {losses_all_done}"
    print(
        f"  [PASS] PPODreamWaq all-done minibatch: vae_opt_steps=0, decoder_diff={decoder_diff:.1e} (aux skipped), "
        f"actor_diff={actor_diff:.3e} (PPO updated cleanly)",
        flush=True,
    )

    # Also verify CENet DOES update when valid transitions exist
    for _ in range(4):
        obs_d = {k: torch.randn(8, v, device=device) for k, v in obs_shapes.items()}
        next_obs_d = {k: torch.randn(8, v, device=device) for k, v in obs_shapes.items()}
        _ = alg_dw.act(obs_d)
        alg_dw.process_env_step(
            rewards=torch.randn(8, device=device),
            dones=torch.zeros(8, device=device),
            extras={},
            next_obs_dict=next_obs_d,
        )
    alg_dw.compute_returns({k: torch.randn(8, v, device=device) for k, v in obs_shapes.items()})
    decoder_before2 = [p.detach().clone() for p in ac_dw.decoder.parameters()]
    losses_valid = alg_dw.update()
    decoder_diff2 = max((p - b).abs().max().item() for p, b in zip(ac_dw.decoder.parameters(), decoder_before2))
    assert decoder_diff2 > 0.0 and len(alg_dw.vae_optimizer.state) > 0, "CENet failed to update on valid batch!"
    print(
        f"  [PASS] PPODreamWaq valid batch: decoder_diff={decoder_diff2:.3e}, "
        f"est={losses_valid['est']:.4f}, recon={losses_valid['recon']:.4f}",
        flush=True,
    )

    # 2b. PPODreamWaq frozen-weight rollout-latent consistency check (ratio == 1, zero-update KL ~ 0)
    ac_dw.eval()
    alg_dw_frozen = PPODreamWaq(
        ac_dw, num_learning_epochs=1, num_mini_batches=1, reuse_rollout_latent=True, device=device
    )
    alg_dw_frozen.init_storage(num_envs=16, num_transitions_per_env=2, observations_shape=obs_shapes, action_shape=6)
    with torch.no_grad():
        for _ in range(2):
            obs_d = {k: torch.randn(16, v, device=device) for k, v in obs_shapes.items()}
            _ = alg_dw_frozen.act(obs_d)
            alg_dw_frozen.process_env_step(
                rewards=torch.zeros(16, device=device),
                dones=torch.zeros(16, device=device),
                extras={},
                next_obs_dict=obs_d,
            )
        alg_dw_frozen.compute_returns({k: torch.randn(16, v, device=device) for k, v in obs_shapes.items()})
        raw_b = next(alg_dw_frozen.storage.mini_batch_generator(1, 1))
        (
            obs_b, act_b, _, _, _, _, old_logp_b, old_mu_b, old_sigma_b, hid_b, masks_b, _, _, code_b
        ) = alg_dw_frozen._unpack_batch(raw_b)
        alg_dw_frozen.policy.act(obs_b, actor_code=code_b, masks=masks_b, hidden_states=hid_b[0])
        new_logp = alg_dw_frozen.policy.get_actions_log_prob(act_b)
        ratio = torch.exp(new_logp - old_logp_b.squeeze(-1))
        max_ratio_err = (ratio - 1.0).abs().max().item()
        max_mu_err = (alg_dw_frozen.policy.action_mean - old_mu_b).abs().max().item()
        assert max_mu_err < 1e-6, f"Frozen-weight mu mismatch: {max_mu_err}"
        assert max_ratio_err < 1e-5, f"Frozen-weight PPO ratio != 1: max|r-1|={max_ratio_err}"
    print(
        f"  [PASS] PPODreamWaq frozen-weight consistency: max|d_mu|={max_mu_err:.1e}, max|ratio-1|={max_ratio_err:.1e}",
        flush=True,
    )

    # 3. Privileged observation independence test for BOTH HIM and DreamWaQ inference
    ac_him = ActorCriticHIM(
        num_actor_obs=27,
        num_critic_obs=65,
        num_estimate=3,
        num_actor_obs_hist=5,
        num_actions=6,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        vel_slice=(27, 30),
        next_obs_slice=(0, 27),
    ).to(device)
    ac_him.eval()
    ac_dw.eval()

    pol = torch.randn(8, 27, device=device)
    phist = torch.randn(8, 135, device=device)
    obs_no_priv = {"policy": pol, "policy_hist": phist}
    obs_rand_priv = {
        "policy": pol,
        "policy_hist": phist,
        "critic": torch.randn(8, 65, device=device) * 50.0,
        "prev_critic": torch.randn(8, 65, device=device) * 50.0,
    }
    with torch.inference_mode():
        him_diff = (ac_him.act_inference(obs_no_priv) - ac_him.act_inference(obs_rand_priv)).abs().max().item()
        dw_diff = (ac_dw.act_inference(obs_no_priv) - ac_dw.act_inference(obs_rand_priv)).abs().max().item()
    assert him_diff == 0.0, f"HIM act_inference depended on critic! diff={him_diff}"
    assert dw_diff == 0.0, f"DreamWaQ act_inference depended on critic! diff={dw_diff}"
    print(
        f"  [PASS] Privileged-obs independence: HIM max_diff={him_diff:.1e}, DreamWaQ max_diff={dw_diff:.1e}",
        flush=True,
    )
    print("=== [check_alg] ALL PASSED ===", flush=True)


if args_cli.mode == "check_alg":
    _run_alg_unit_checks()
    sys.exit(0)

# --- Isaac Sim modes below ---
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=args_cli.headless)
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
from rsl_rl.runners import OnPolicyRunner


def _run_flat_interface_check() -> None:
    """Verify wrapper dims, history order, idempotent get_observations, prev_critic, and zero/partial/full termination."""
    print("=== [check_flat_interface] Starting ===", flush=True)
    task = "Robotics-Wheelbipe-WL-VMC-Flat-HIM-v0"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=4)
    env_cfg.fixed_command = (0.2, 0.0, 0.15)
    raw_env = gym.make(task, cfg=env_cfg)
    wrapper = CustomVecEnvWrapper(raw_env, clip_actions=None)
    u = raw_env.unwrapped

    # 1. Verify wrapper declarations
    expected_obs_dims = {"policy": 27, "policy_hist": 135, "critic": 65, "prev_critic": 65}
    assert wrapper.num_observations == expected_obs_dims, f"Obs dims mismatch: {wrapper.num_observations}"
    assert wrapper.num_privileged_obs == 65, f"Privileged obs dim mismatch: {wrapper.num_privileged_obs}"
    print(f"  [PASS] Wrapper dims: obs={wrapper.num_observations}, priv={wrapper.num_privileged_obs}", flush=True)

    # 2. Verify reset init: all 5 history frames equal frame 0, prev_critic == critic
    obs0, _ = wrapper.reset()
    for k, d in expected_obs_dims.items():
        assert tuple(obs0[k].shape) == (4, d), f"Key {k} shape {obs0[k].shape} != (4, {d})"
    h0 = obs0["policy_hist"].view(4, 5, 27)
    for f in range(5):
        assert torch.allclose(h0[:, f, :], obs0["policy"], atol=1e-6), f"Reset frame {f} != policy"
    assert torch.allclose(obs0["prev_critic"], obs0["critic"], atol=1e-6), "Reset prev_critic != critic"

    # 3. Repeated get_observations() must NOT advance history or mutate prev_critic
    obs0_repeat = wrapper.get_observations()
    for k in expected_obs_dims:
        assert torch.equal(obs0[k], obs0_repeat[k]), f"Repeated get_observations mutated {k}!"
    print("  [PASS] Reset fill & idempotent get_observations verified", flush=True)

    # 4. Step 3 times with distinct actions per env; check history oldest->newest & prev_critic & zero-term shapes
    pol_traj = [obs0["policy"].clone()]
    crit_traj = [obs0["critic"].clone()]
    for t in range(3):
        act = torch.zeros((4, 6), device=u.device)
        act[:, 0] = 0.05 * (t + 1)
        act[:, 2] = 0.2 * (t + 1)
        act[1, 0] = -0.05 * (t + 1)  # distinct trajectory for env 1
        obs_t, _, dones_t, extras_t = wrapper.step(act)
        assert dones_t.sum().item() == 0, f"Unexpected early done at step {t}"
        assert tuple(extras_t["termination_ids"].shape) == (0,), f"Zero-term ids shape: {extras_t['termination_ids'].shape}"
        assert tuple(extras_t["termination_privileged_obs"].shape) == (0, 65), (
            f"Zero-term priv shape: {extras_t['termination_privileged_obs'].shape}"
        )
        pol_traj.append(obs_t["policy"].clone())
        crit_traj.append(obs_t["critic"].clone())
        # Verify prev_critic == previous step's critic
        assert torch.allclose(obs_t["prev_critic"], crit_traj[-2], atol=1e-6), f"Step {t} prev_critic mismatch!"
        # Verify newest slot == current policy
        h_t = obs_t["policy_hist"].view(4, 5, 27)
        assert torch.allclose(h_t[:, -1, :], obs_t["policy"], atol=1e-6), "Newest hist frame != policy"
        # Verify repeated read after step does not shift history
        obs_t_rep = wrapper.get_observations()
        assert torch.equal(obs_t["policy_hist"], obs_t_rep["policy_hist"]), "Post-step get_observations shifted hist!"

    # Check exact chronological order across 5 frames after 3 steps: [f0, f0, f1, f2, f3]
    h3 = obs_t["policy_hist"].view(4, 5, 27)
    expected_frames = [pol_traj[0], pol_traj[0], pol_traj[1], pol_traj[2], pol_traj[3]]
    for fi, exp_f in enumerate(expected_frames):
        assert torch.allclose(h3[:, fi, :], exp_f, atol=1e-6), f"Frame {fi} mismatch in history order!"
    # Verify critic[:, :27] == policy and critic[:, 27:30] == root_lin_vel_b
    assert torch.allclose(obs_t["critic"][:, :27], obs_t["policy"], atol=1e-6)
    assert torch.allclose(obs_t["critic"][:, 27:30], u.robot.data.root_lin_vel_b, atol=1e-6)
    print("  [PASS] Chronological 5-frame order, prev_critic, critic layout, and zero-term shapes verified", flush=True)

    # 5. Partial termination: flip ONLY env 0 upside down and step
    env1_hist_before = obs_t["policy_hist"][1].clone()
    env1_crit_before = obs_t["critic"][1].clone()
    flip_pose = u.robot.data.root_pos_w[0:1].clone()
    flip_pose[:, 2] = 0.03  # below min_base_height_terminate (0.06)
    flip_quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32, device=u.device)  # upside down
    u.robot.write_root_pose_to_sim(torch.cat((flip_pose, flip_quat), dim=-1), torch.tensor([0], device=u.device))
    obs_p, _, dones_p, extras_p = wrapper.step(torch.zeros((4, 6), device=u.device))
    assert dones_p.cpu().tolist() == [1, 0, 0, 0], f"Expected partial done [1,0,0,0], got {dones_p.cpu().tolist()}"
    assert extras_p["termination_ids"].cpu().tolist() == [0], f"Partial term_ids: {extras_p['termination_ids']}"
    assert tuple(extras_p["termination_privileged_obs"].shape) == (1, 65)
    # Pre-reset terminal critic for env 0 must have flipped gravity_z > 0 (upside down), whereas post-reset critic has gravity_z < -0.9!
    term_gz = float(extras_p["termination_privileged_obs"][0, 5].item())
    post_gz = float(obs_p["critic"][0, 5].item())
    assert term_gz > 0.0 and post_gz < -0.9, f"Expected pre-reset flipped gz>0 & post-reset gz<-0.9, got {term_gz} / {post_gz}"
    # Env 0 history must be filled with post-reset policy; env 1 must preserve its old frames + shift
    h_p = obs_p["policy_hist"].view(4, 5, 27)
    for fi in range(5):
        assert torch.allclose(h_p[0, fi, :], obs_p["policy"][0], atol=1e-6), "Reset env 0 history not refilled!"
    assert torch.allclose(obs_p["prev_critic"][0], obs_p["critic"][0], atol=1e-6), "Reset env 0 prev_critic != critic!"
    assert torch.allclose(h_p[1, :4, :], env1_hist_before.view(5, 27)[1:, :], atol=1e-6), "Env 1 history corrupted by env 0 reset!"
    assert torch.allclose(obs_p["prev_critic"][1], env1_crit_before, atol=1e-6), "Env 1 prev_critic corrupted!"
    print(
        f"  [PASS] Partial termination verified (term_ids=[0], pre_reset_gz={term_gz:+.3f}, "
        f"post_reset_gz={post_gz:+.3f}, env 1 isolated)",
        flush=True,
    )

    # 6. Full-batch termination: flip ALL 4 envs upside down and step
    all_pos = u.robot.data.root_pos_w.clone()
    all_pos[:, 2] = 0.03
    all_quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32, device=u.device).expand(4, 4)
    u.robot.write_root_pose_to_sim(torch.cat((all_pos, all_quat), dim=-1), torch.arange(4, device=u.device))
    obs_f, _, dones_f, extras_f = wrapper.step(torch.zeros((4, 6), device=u.device))
    assert dones_f.cpu().tolist() == [1, 1, 1, 1], f"Expected all done, got {dones_f.cpu().tolist()}"
    assert extras_f["termination_ids"].cpu().tolist() == [0, 1, 2, 3]
    assert tuple(extras_f["termination_privileged_obs"].shape) == (4, 65)
    assert (extras_f["termination_privileged_obs"][:, 5] > 0.0).all().item()
    assert (obs_f["critic"][:, 5] < -0.9).all().item()
    print("  [PASS] Full-batch termination verified (term_ids=[0,1,2,3], shape=(4,65))", flush=True)

    raw_env.close()
    print("=== [check_flat_interface] ALL PASSED ===", flush=True)


def _run_rough_terrain_check() -> None:
    """Verify RM rough terrain generation, RayCaster hit rate/direction, and equal relative height on plane vs raised platform."""
    print("=== [check_rough_terrain] Starting ===", flush=True)
    task = "Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=16)
    env_cfg.fixed_command = (0.0, 0.0, 0.15)
    raw_env = gym.make(task, cfg=env_cfg)
    u = raw_env.unwrapped
    obs, _ = raw_env.reset()

    t_origins = u.terrain.terrain_origins  # (num_rows, num_cols, 3)
    num_rows, num_cols = t_origins.shape[0], t_origins.shape[1]
    sub_keys = list(u.terrain.cfg.terrain_generator.sub_terrains.keys())
    print(
        f"  Terrain grid: {num_rows} rows x {num_cols} cols, sub_terrains={sub_keys}, "
        f"origin_z_range=[{t_origins[:,:,2].min().item():.3f}, {t_origins[:,:,2].max().item():.3f}] m",
        flush=True,
    )

    # Check RayCaster hit rate across all 16 envs at reset
    valid_rate = float(1.0 - u._last_ray_miss_rate.mean().item())
    assert valid_rate > 0.99, f"RayCaster valid rate too low at spawn: {valid_rate:.4f}"
    print(f"  [PASS] Spawn RayCaster valid_rate={valid_rate:.4%}, scan_shape={tuple(obs['critic'][:, 30:].shape)}", flush=True)

    # Test same standing pose placed on a flat plane tile (col 0, z=0) vs a raised slope center platform (col 2, row 5, z>0)
    plane_origin = t_origins[0, 0].clone()  # plane_for_wl
    raised_origin = t_origins[num_rows - 1, 2].clone()  # slope_for_wl_low max difficulty (center platform is raised!)
    print(
        f"  Plane tile (0,0) origin={plane_origin.cpu().tolist()} | "
        f"Raised slope tile ({num_rows-1},2) origin={raised_origin.cpu().tolist()}",
        flush=True,
    )

    target_rel_z = 0.178
    test_ids = torch.tensor([0, 1, 2], dtype=torch.long, device=u.device)
    poses = torch.zeros((3, 7), dtype=torch.float32, device=u.device)
    poses[:, 3] = 1.0  # identity quat (w=1)
    # Env 0: plane center
    poses[0, :3] = plane_origin
    poses[0, 2] += target_rel_z
    # Env 1: raised slope platform center
    poses[1, :3] = raised_origin
    poses[1, 2] += target_rel_z
    # Env 2: on the downward slope face (+1.8 m in +x from raised slope center, where terrain slopes DOWN in +x!)
    poses[2, :3] = raised_origin
    poses[2, 0] += 1.8
    poses[2, 2] += target_rel_z

    obs_test = u.apply_paired_initial_state(test_ids, poses)
    rel_h, ground_z = u._get_height_scan_and_ground_z()
    h_plane = float((u.robot.data.root_pos_w[0, 2] - ground_z[0]).item())
    h_raised = float((u.robot.data.root_pos_w[1, 2] - ground_z[1]).item())
    assert abs(h_plane - target_rel_z) < 0.015, f"Plane relative height mismatch: {h_plane} vs {target_rel_z}"
    assert abs(h_raised - h_plane) < 0.02, f"Raised platform rel height {h_raised} != plane {h_plane}"

    # Verify directional slope reading on env 2 (on +x side of pyramid, ground drops as x increases -> rel_h increases with +x!)
    local_xy = u.height_scanner.ray_starts[0, :, :2]  # (35, 2)
    front_mask = local_xy[:, 0] > 0.20
    back_mask = local_xy[:, 0] < -0.20
    left_mask = local_xy[:, 1] > 0.15
    right_mask = local_xy[:, 1] < -0.15
    front_h = float(rel_h[2, front_mask].mean().item())
    back_h = float(rel_h[2, back_mask].mean().item())
    left_h = float(rel_h[2, left_mask].mean().item())
    right_h = float(rel_h[2, right_mask].mean().item())
    # Since pyramid slopes downward in +x, front ground z < back ground z -> front rel_h > back rel_h; left/right symmetric
    assert front_h > back_h + 0.02, f"Expected front_h > back_h on downslope, got front={front_h:.4f}, back={back_h:.4f}"
    assert abs(left_h - right_h) < 0.02, f"Expected left/right symmetry on x-slope, got L={left_h:.4f}, R={right_h:.4f}"
    print(
        f"  [PASS] Relative base height: plane={h_plane:.4f} m, raised_platform(z={raised_origin[2].item():.3f} m)="
        f"{h_raised:.4f} m (diff={abs(h_raised - h_plane):.4f} m)",
        flush=True,
    )
    print(
        f"  [PASS] RayCaster directional slope check on +x slope face: "
        f"front_rel_h={front_h:.4f} m > back_rel_h={back_h:.4f} m (diff={front_h - back_h:+.4f} m), "
        f"left={left_h:.4f} m vs right={right_h:.4f} m",
        flush=True,
    )

    # Check touchdown stability (15 steps of zero action from fresh spawn across all 16 rough tiles)
    raw_env.reset()
    _, gz0 = u._get_height_scan_and_ground_z()
    rel_z0 = (u.robot.data.root_pos_w[:, 2] - gz0)
    raw_env.step(torch.zeros((16, 6), device=u.device))
    step1_forces = u.contact_sensor.data.net_forces_w[:, u._wheel_contact_ids, :].norm(dim=-1)
    for _ in range(14):
        raw_env.step(torch.zeros((16, 6), device=u.device))
    touch_forces = u.contact_sensor.data.net_forces_w[:, u._wheel_contact_ids, :].norm(dim=-1).mean().item()
    print(
        f"  [PASS] Rough spawn check: t=0 base_rel_z=[{rel_z0.min().item():.4f}, {rel_z0.max().item():.4f}] m | "
        f"step1 max_wheel_force={step1_forces.max().item():.2f} N | "
        f"t=0.15s mean_wheel_force={touch_forces:.2f} N",
        flush=True,
    )
    assert step1_forces.max().item() < 500.0, f"Spawn interpenetration detected! step1 force={step1_forces.max().item():.2f} N"
    raw_env.close()
    print("=== [check_rough_terrain] ALL PASSED ===", flush=True)


def _run_jointpd_check() -> None:
    """Verify use_vmc=False Joint-PD direction, mirror symmetry, 200Hz substep, and effort limits."""
    from agent_world.assets.wheelbipe_wl import build_wheelbipe_wl_cfg

    print("=== [check_jointpd] Starting ===", flush=True)
    task = "Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0"
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1)
    env_cfg.terrain.terrain_type = "plane"
    env_cfg.terrain.terrain_generator = None
    env_cfg.height_scanner = None
    env_cfg.robot_cfg = build_wheelbipe_wl_cfg(fix_base=True, init_pos=(0.0, 0.0, 0.60)).replace(
        prim_path="/World/envs/env_.*/Robot"
    )
    raw_env = gym.make(task, cfg=env_cfg)
    try:
        u = raw_env.unwrapped
        assert not u._use_vmc, "Expected use_vmc=False!"

        raw_env.reset()
        j0, _ = u._get_ordered_joint_state()
        # Apply symmetric small positive hip & knee action [a_hip=+0.3, a_knee=+0.3] on both left and right legs
        act = torch.tensor([[0.3, 0.3, 0.0, 0.3, 0.3, 0.0]], device=u.device)
        max_leg_eff = 0.0
        for _ in range(40):
            raw_env.step(act)
            assert u._step_substep_calls == 2, f"Expected 2 substeps/step, got {u._step_substep_calls}"
            max_leg_eff = max(max_leg_eff, float(u._last_efforts[:, u._leg_local_ids].abs().max().item()))
        j1, _ = u._get_ordered_joint_state()
        dlf0 = float((j1[0, 0] - j0[0, 0]).item())
        dlf1 = float((j1[0, 1] - j0[0, 1]).item())
        drf0 = float((j1[0, 3] - j0[0, 3]).item())
        drf1 = float((j1[0, 4] - j0[0, 4]).item())
        assert dlf0 > 0.05 and drf0 < -0.05, f"Hip mirror direction error: dlf0={dlf0}, drf0={drf0}"
        assert dlf1 > 0.05 and drf1 < -0.05, f"Knee mirror direction error: dlf1={dlf1}, drf1={drf1}"
        assert abs(dlf0 + drf0) < 0.01 and abs(dlf1 + drf1) < 0.01, (
            f"L/R mirror asymmetry: hip ({dlf0:+.4f}, {drf0:+.4f}), knee ({dlf1:+.4f}, {drf1:+.4f})"
        )
        assert max_leg_eff <= u.cfg.leg_effort_limit + 1e-5
        print(
            f"  [PASS] Joint-PD (+0.3,+0.3) mirrored response: dlf0={dlf0:+.4f}, drf0={drf0:+.4f}, "
            f"dlf1={dlf1:+.4f}, drf1={drf1:+.4f} rad | max_leg_eff={max_leg_eff:.2f} Nm (<=30) | 200Hz ok",
            flush=True,
        )
    finally:
        raw_env.close()
    print("=== [check_jointpd] ALL PASSED ===", flush=True)


def _load_policy_and_estimator(task: str, checkpoint: str, raw_env):
    """Load runner/policy for Standard PPO, HIMLoco, or DreamWaQ and return (wrapped_env, runner, policy, runner_name)."""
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


def _estimate_velocity(runner, runner_name: str, obs_dict) -> torch.Tensor | None:
    """Return estimated 3D body linear velocity (N, 3) for HIM or DreamWaQ, or None for standard PPO."""
    if runner_name == "OnPolicyHIMRunner":
        vel, _ = runner.alg.policy.estimator(obs_dict["policy_hist"])
        return vel
    if runner_name == "OnPolicyDreamWaqRunner":
        _, _, _, _, mean_vel, _, _, _ = runner.alg.policy.cenet_forward(obs_dict, sample=False)
        return mean_vel
    return None


def _run_paired_eval(is_rough: bool) -> None:
    """Paired deterministic evaluation across genuine per-seed initial states & terrain tiles."""
    assert args_cli.checkpoint, "--checkpoint is required for eval mode!"
    seeds = list(args_cli.seeds)
    n_sd = len(seeds)

    if not is_rough:
        scenarios = [
            ("stand", (0.0, 0.0, 0.15)),
            ("straight", (0.5, 0.0, 0.15)),
            ("turn", (0.3, 0.8, 0.15)),
        ]
        n_groups = len(scenarios)
        total_envs = n_groups * n_sd
    else:
        # 4 RM terrain types x 2 difficulty levels (low=row 1, mid-high=row 4) -> grouped by terrain type!
        terrain_specs = [
            ("plane_for_wl", 0, (0.5, 0.0, 0.15)),
            ("slope_for_wl_low", 2, (0.5, 0.0, 0.15)),
            ("inv_slope_for_wl_low", 4, (0.5, 0.0, 0.15)),
            ("random_uniform_for_wl", 6, (0.5, 0.0, 0.15)),
        ]
        n_groups = len(terrain_specs)
        total_envs = n_groups * n_sd

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=total_envs)
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), float(args_cli.eval_duration_s) + 5.0)
    env_cfg.fixed_command = (0.0, 0.0, 0.15)  # disable random resampling

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    wrapped, runner, policy, runner_name = _load_policy_and_estimator(args_cli.task, args_cli.checkpoint, raw_env)
    u = raw_env.unwrapped
    n_steps = int(round(args_cli.eval_duration_s / u.step_dt))

    # Build genuinely distinct, reproducible per-seed paired initial conditions (identical across all models!)
    root_poses = torch.zeros((total_envs, 7), dtype=torch.float32, device=u.device)
    joint_pos = u.robot.data.default_joint_pos.clone()
    cmd_tensor = torch.zeros((total_envs, 3), dtype=torch.float32, device=u.device)
    instance_records = []

    t_origins = getattr(u.terrain, "terrain_origins", None)
    for g_i in range(n_groups):
        if not is_rough:
            g_name, cmd_tuple = scenarios[g_i]
        else:
            g_name, base_col, cmd_tuple = terrain_specs[g_i]
        for s_i, sd in enumerate(seeds):
            idx = g_i * n_sd + s_i
            rng = np.random.default_rng(int(sd))
            # Genuine small reproducible perturbation per seed (identical across all algorithms & control modes!)
            dx = float(rng.uniform(-0.25, 0.25))
            dy = float(rng.uniform(-0.25, 0.25))
            dyaw = float(rng.uniform(-0.35, 0.35))
            d_hip = float(rng.uniform(-0.06, 0.06))
            d_knee = float(rng.uniform(-0.06, 0.06))

            if is_rough and t_origins is not None:
                # Distinct terrain difficulty row per seed: rows 1, 3, 5 across the 3 seeds (levels 1/3/5 of 0..5)
                row_idx = min(1 + 2 * s_i, t_origins.shape[0] - 1)
                col_idx = base_col + (s_i % 2)
                origin = t_origins[row_idx, col_idx].clone()
                tile_info = {"row": int(row_idx), "col": int(col_idx), "terrain": g_name}
            else:
                origin = u.terrain.env_origins[idx].clone()
                tile_info = {"row": 0, "col": 0, "terrain": "flat_plane"}

            pos = origin.clone()
            pos[0] += dx
            pos[1] += dy
            pos[2] += float(u.robot.data.default_root_state[idx, 2].item()) + float(u.cfg.spawn_z_clearance)
            q_yaw = math_utils.quat_from_euler_xyz(
                torch.tensor([0.0], device=u.device),
                torch.tensor([0.0], device=u.device),
                torch.tensor([dyaw], device=u.device),
            )[0]
            root_poses[idx, :3] = pos
            root_poses[idx, 3:] = q_yaw

            # Apply symmetric small joint perturbation to legs (ordered via _wl_joint_ids)
            lf0_id, lf1_id, _, rf0_id, rf1_id, _ = u._wl_joint_ids
            joint_pos[idx, lf0_id] += d_hip
            joint_pos[idx, lf1_id] += d_knee
            joint_pos[idx, rf0_id] -= d_hip
            joint_pos[idx, rf1_id] -= d_knee

            cmd_tensor[idx, 0] = cmd_tuple[0]
            cmd_tensor[idx, 1] = cmd_tuple[1]
            cmd_tensor[idx, 2] = cmd_tuple[2]
            instance_records.append(
                {
                    "env_idx": idx,
                    "group": g_name,
                    "seed": int(sd),
                    "tile": tile_info,
                    "dx": round(dx, 4),
                    "dy": round(dy, 4),
                    "dyaw": round(dyaw, 4),
                    "d_hip": round(d_hip, 4),
                    "d_knee": round(d_knee, 4),
                    "cmd": list(cmd_tuple),
                }
            )

    obs = u.apply_paired_initial_state(
        torch.arange(total_envs, device=u.device),
        root_poses,
        joint_pos=joint_pos,
        commands=cmd_tensor,
    )

    # Verify privileged-obs independence right on the loaded checkpoint!
    priv_indep_diff = None
    if isinstance(obs, dict) and "critic" in obs and runner_name in ("OnPolicyHIMRunner", "OnPolicyDreamWaqRunner"):
        with torch.inference_mode():
            act_full = policy(obs)
            act_no_priv = policy({"policy": obs["policy"], "policy_hist": obs["policy_hist"]})
            obs_corrupt = dict(obs)
            obs_corrupt["critic"] = torch.randn_like(obs["critic"]) * 100.0
            obs_corrupt["prev_critic"] = torch.randn_like(obs["prev_critic"]) * 100.0
            act_corrupt = policy(obs_corrupt)
            priv_indep_diff = max(
                float((act_full - act_no_priv).abs().max().item()),
                float((act_full - act_corrupt).abs().max().item()),
            )
            assert priv_indep_diff == 0.0, f"Loaded policy depended on critic! diff={priv_indep_diff}"

    # Metrics: strictly pre-fall masked (alive_before_first_fall) so falling policies CANNOT get lower RMSE via resets!
    alive_mask = torch.ones(total_envs, dtype=torch.bool, device=u.device)
    alive_steps = torch.zeros(total_envs, dtype=torch.float32, device=u.device)
    first_fall_s = torch.full((total_envs,), float(args_cli.eval_duration_s), device=u.device)

    vx_sq_sum = torch.zeros(total_envs, device=u.device)
    wz_sq_sum = torch.zeros(total_envs, device=u.device)
    h_sq_sum = torch.zeros(total_envs, device=u.device)
    vel_est_sq_sum = torch.zeros(total_envs, device=u.device)
    vel_est_vx_sq_sum = torch.zeros(total_envs, device=u.device)
    ray_valid_sum = torch.zeros(total_envs, device=u.device)
    act_clip_sum = torch.zeros(total_envs, device=u.device)
    leg_sat_sum = torch.zeros(total_envs, device=u.device)
    whl_sat_sum = torch.zeros(total_envs, device=u.device)
    has_est = runner_name in ("OnPolicyHIMRunner", "OnPolicyDreamWaqRunner")

    with torch.inference_mode():
        for step in range(n_steps):
            u.commands.copy_(cmd_tensor)
            # Velocity estimation BEFORE stepping (for DreamWaQ: current vel; for HIM: predicts next vel)
            est_vel = _estimate_velocity(runner, runner_name, obs) if has_est else None
            cur_true_vel = u.robot.data.root_lin_vel_b.clone()

            act = policy(obs)
            obs, _, _, _ = wrapped.step(act)
            u.commands.copy_(cmd_tensor)

            # Check whether each env terminated on THIS step (before masking future post-reset steps)
            term = u.reset_terminated
            newly_fallen = term & alive_mask
            first_fall_s = torch.where(newly_fallen, torch.full_like(first_fall_s, (step + 1) * u.step_dt), first_fall_s)

            # Accumulate ONLY on valid surviving pre-fall steps (excluding post-reset trajectories)
            step_valid = alive_mask & (~term)
            m = step_valid.float()
            alive_steps += m

            vx = u.robot.data.root_lin_vel_b[:, 0]
            wz = u.robot.data.root_ang_vel_b[:, 2]
            _, gz = u._get_height_scan_and_ground_z()
            h_rel = u.robot.data.root_pos_w[:, 2] - gz

            vx_sq_sum += m * (vx - cmd_tensor[:, 0]) ** 2
            wz_sq_sum += m * (wz - cmd_tensor[:, 1]) ** 2
            h_sq_sum += m * (h_rel - cmd_tensor[:, 2]) ** 2
            ray_valid_sum += m * (1.0 - u._last_ray_miss_rate)

            act_clip_sum += m * (u._raw_actions.abs() > u.cfg.action_clip).any(dim=-1).float()
            leg_sat_sum += m * (u._last_raw_efforts[:, u._leg_local_ids].abs() > u.cfg.leg_effort_limit).any(dim=-1).float()
            whl_sat_sum += m * (u._last_raw_efforts[:, u._wheel_local_ids].abs() > u.cfg.wheel_effort_limit).any(dim=-1).float()

            if has_est and est_vel is not None:
                # HIM predicts next velocity; DreamWaQ estimates current velocity
                target_vel = u.robot.data.root_lin_vel_b if runner_name == "OnPolicyHIMRunner" else cur_true_vel
                vel_est_sq_sum += m * torch.mean((est_vel - target_vel) ** 2, dim=-1)
                vel_est_vx_sq_sum += m * (est_vel[:, 0] - target_vel[:, 0]) ** 2

            alive_mask &= ~term

    mode_tag = "ROUGH" if is_rough else "FLAT"
    print(
        f"\n=== Paired {mode_tag} Eval | task={args_cli.task} | runner={runner_name} | "
        f"duration={args_cli.eval_duration_s:.1f}s | seeds={seeds} | priv_indep_diff={priv_indep_diff} ===",
        flush=True,
    )
    print(f"Checkpoint: {args_cli.checkpoint}", flush=True)
    print("Metric policy: pre-fall masked (post-reset steps excluded so falling runs cannot lower RMSE)\n", flush=True)

    summary = {
        "task": args_cli.task,
        "runner": runner_name,
        "checkpoint": args_cli.checkpoint,
        "mode": mode_tag,
        "duration_s": args_cli.eval_duration_s,
        "seeds": seeds,
        "priv_indep_diff": priv_indep_diff,
        "instances": instance_records,
        "groups": {},
    }

    for g_i in range(n_groups):
        g_name = scenarios[g_i][0] if not is_rough else terrain_specs[g_i][0]
        sl = slice(g_i * n_sd, (g_i + 1) * n_sd)
        steps_g = torch.clamp(alive_steps[sl], min=1.0)
        falls = [round(x, 2) for x in first_fall_s[sl].cpu().tolist()]
        comp_rate = float(alive_mask[sl].float().mean().item())
        vx_rmse = float(torch.sqrt(vx_sq_sum[sl] / steps_g).mean().item())
        wz_rmse = float(torch.sqrt(wz_sq_sum[sl] / steps_g).mean().item())
        h_rmse = float(torch.sqrt(h_sq_sum[sl] / steps_g).mean().item())
        scan_valid = float((ray_valid_sum[sl] / steps_g).mean().item())
        a_sat = float((act_clip_sum[sl] / steps_g).mean().item())
        l_sat = float((leg_sat_sum[sl] / steps_g).mean().item())
        w_sat = float((whl_sat_sum[sl] / steps_g).mean().item())
        est_rmse = float(torch.sqrt(vel_est_sq_sum[sl] / steps_g).mean().item()) if has_est else None
        est_vx_rmse = float(torch.sqrt(vel_est_vx_sq_sum[sl] / steps_g).mean().item()) if has_est else None

        est_str = f"vel_est_RMSE={est_rmse:.3f} (vx={est_vx_rmse:.3f}) m/s | " if has_est else ""
        print(
            f"  [{g_name:22s}] first_fall_s={falls} | comp={comp_rate:5.1%} | "
            f"vx_RMSE={vx_rmse:.3f} m/s | wz_RMSE={wz_rmse:.3f} rad/s | h_RMSE={h_rmse:.4f} m | "
            f"{est_str}scan_valid={scan_valid:.2%} | sat(act/leg/whl)={a_sat:.2%}/{l_sat:.2%}/{w_sat:.2%}",
            flush=True,
        )
        summary["groups"][g_name] = {
            "first_fall_s": falls,
            "completion_rate": comp_rate,
            "vx_rmse": vx_rmse,
            "wz_rmse": wz_rmse,
            "h_rmse": h_rmse,
            "vel_est_rmse": est_rmse,
            "vel_est_vx_rmse": est_vx_rmse,
            "scan_valid_rate": scan_valid,
            "act_clip_rate": a_sat,
            "leg_sat_rate": l_sat,
            "whl_sat_rate": w_sat,
        }

    # Overall mean across all groups
    steps_all = torch.clamp(alive_steps, min=1.0)
    overall = {
        "completion_rate": float(alive_mask.float().mean().item()),
        "mean_first_fall_s": float(first_fall_s.mean().item()),
        "vx_rmse": float(torch.sqrt(vx_sq_sum / steps_all).mean().item()),
        "wz_rmse": float(torch.sqrt(wz_sq_sum / steps_all).mean().item()),
        "h_rmse": float(torch.sqrt(h_sq_sum / steps_all).mean().item()),
        "vel_est_rmse": float(torch.sqrt(vel_est_sq_sum / steps_all).mean().item()) if has_est else None,
        "vel_est_vx_rmse": float(torch.sqrt(vel_est_vx_sq_sum / steps_all).mean().item()) if has_est else None,
        "scan_valid_rate": float((ray_valid_sum / steps_all).mean().item()),
        "act_clip_rate": float((act_clip_sum / steps_all).mean().item()),
        "leg_sat_rate": float((leg_sat_sum / steps_all).mean().item()),
        "whl_sat_rate": float((whl_sat_sum / steps_all).mean().item()),
    }
    summary["overall"] = overall
    est_all_str = (
        f"vel_est_RMSE={overall['vel_est_rmse']:.3f} (vx={overall['vel_est_vx_rmse']:.3f}) m/s | " if has_est else ""
    )
    print(
        f"  [{'OVERALL':22s}] mean_fall={overall['mean_first_fall_s']:.2f}s | comp={overall['completion_rate']:5.1%} | "
        f"vx_RMSE={overall['vx_rmse']:.3f} m/s | wz_RMSE={overall['wz_rmse']:.3f} rad/s | h_RMSE={overall['h_rmse']:.4f} m | "
        f"{est_all_str}scan_valid={overall['scan_valid_rate']:.2%} | "
        f"sat(act/leg/whl)={overall['act_clip_rate']:.2%}/{overall['leg_sat_rate']:.2%}/{overall['whl_sat_rate']:.2%}",
        flush=True,
    )

    if args_cli.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.save_json)), exist_ok=True)
        with open(args_cli.save_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved paired eval JSON -> {args_cli.save_json}", flush=True)

    raw_env.close()


if __name__ == "__main__":
    try:
        if args_cli.mode == "check_flat_interface":
            _run_flat_interface_check()
        elif args_cli.mode == "check_rough_terrain":
            _run_rough_terrain_check()
        elif args_cli.mode == "check_jointpd":
            _run_jointpd_check()
        elif args_cli.mode == "eval_flat":
            _run_paired_eval(is_rough=False)
        elif args_cli.mode == "eval_rough":
            _run_paired_eval(is_rough=True)
    finally:
        simulation_app.close()

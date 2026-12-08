# =============================================================================
# Copyright (c) 2026 CountryRat
# Derived from clearlab-sustech/Wheel-Legged-Gym (commit c354431, BSD-3-Clause)
# Copyright (c) 2021, ETH Zurich, Nikita Rudin
# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Batched Virtual Model Control (VMC) kinematics and Jacobian mapping for WL.

Geometry convention (matching Wheel-Legged-Gym ``wheel_legged_vmc.py`` FK):
    Left leg:  q1 =  lf0_Joint, q2 =  lf1_Joint + pi/2
    Right leg: q1 = -rf0_Joint, q2 = -rf1_Joint + pi/2
    Right leg joint velocities are negated on input; right leg efforts are negated on output.

    x = offset + l1 * cos(q1) + l2 * cos(q1 + q2)
    y =          l1 * sin(q1) + l2 * sin(q1 + q2)
    L = hypot(x, y)
    theta = atan2(y, x) - pi/2

IMPORTANT FORMULA CORRECTION vs upstream Wheel-Legged-Gym:
    In upstream ``wheel_legged_vmc.py`` (commit c354431), the first-joint angular torque
    coefficient ``-t12`` uses ``-(l1*cos(theta0-q1) - l2*cos(q1+q2-theta0))/L`` which
    disagrees with ``d(theta)/d(q1)`` of the FK (e.g., at default left leg pose q1=0.5,
    q2=0.35+pi/2, central difference gives ~1.00210 whereas upstream ``-t12`` gives ~0.40529).
    Here we compute the exact analytic Jacobian ``J = d(L, theta) / d(q1, q2)`` directly
    from the FK so that ``[dL, dtheta]^T = J @ [dq1, dq2]^T`` and
    ``[tau1, tau2]^T = J^T @ [F, T]^T`` satisfy virtual work identically:
    ``tau1 * dq1 + tau2 * dq2 == F * dL + T * dtheta``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

HALF_PI: float = 0.5 * math.pi


def wrap_to_pi(angles: torch.Tensor) -> torch.Tensor:
    """Wrap angles in radians to ``[-pi, pi]`` without CPU synchronization."""
    return torch.remainder(angles + math.pi, 2.0 * math.pi) - math.pi


def joints_to_virtual_angles(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract mirrored virtual-leg joint coordinates from ordered 6-DoF tensors.

    Expected last-dim order:
        ``[lf0_Joint, lf1_Joint, l_wheel_Joint, rf0_Joint, rf1_Joint, r_wheel_Joint]``.

    Returns:
        ``(q1, q2, dq1, dq2)``, each of shape ``(..., 2)`` with column 0 = left, column 1 = right.
    """
    q1 = torch.stack((joint_pos[..., 0], -joint_pos[..., 3]), dim=-1)
    q2 = torch.stack((joint_pos[..., 1] + HALF_PI, -joint_pos[..., 4] + HALF_PI), dim=-1)
    dq1 = torch.stack((joint_vel[..., 0], -joint_vel[..., 3]), dim=-1)
    dq2 = torch.stack((joint_vel[..., 1], -joint_vel[..., 4]), dim=-1)
    return q1, q2, dq1, dq2


def forward_kinematics(
    q1: torch.Tensor,
    q2: torch.Tensor,
    *,
    offset: float = 0.054,
    l1: float = 0.15,
    l2: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute virtual leg polar state ``(L, theta)`` and planar coordinates ``(x, y)``."""
    q12 = q1 + q2
    x = offset + l1 * torch.cos(q1) + l2 * torch.cos(q12)
    y = l1 * torch.sin(q1) + l2 * torch.sin(q12)
    leg_len = torch.hypot(x, y)
    theta = torch.atan2(y, x) - HALF_PI
    return leg_len, theta, x, y


def forward_kinematics_and_jacobian(
    q1: torch.Tensor,
    q2: torch.Tensor,
    *,
    offset: float = 0.054,
    l1: float = 0.15,
    l2: float = 0.25,
    min_leg_len: float = 1.0e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FK ``(L, theta)`` and exact analytic Jacobian ``J = d(L, theta) / d(q1, q2)``.

    Returns:
        leg_len: shape ``(...)``
        theta: shape ``(...)``
        jacobian: shape ``(..., 2, 2)`` where
            ``jacobian[..., 0, :] = [dL/dq1, dL/dq2]``
            ``jacobian[..., 1, :] = [dtheta/dq1, dtheta/dq2]``
        singular_mask: bool tensor of shape ``(...)`` where ``leg_len < min_leg_len``
    """
    q12 = q1 + q2
    cos12 = torch.cos(q12)
    sin12 = torch.sin(q12)

    x = offset + l1 * torch.cos(q1) + l2 * cos12
    y = l1 * torch.sin(q1) + l2 * sin12
    leg_len = torch.hypot(x, y)
    theta = torch.atan2(y, x) - HALF_PI

    singular_mask = leg_len < min_leg_len
    l_safe = torch.clamp(leg_len, min=min_leg_len)
    l_sq = l_safe * l_safe

    # Partial derivatives of (x, y) w.r.t. (q1, q2):
    # dx/dq1 = -y,              dy/dq1 = x - offset
    # dx/dq2 = -l2 * sin(q1+q2), dy/dq2 = l2 * cos(q1+q2)
    dx_dq1 = -y
    dy_dq1 = x - offset
    dx_dq2 = -l2 * sin12
    dy_dq2 = l2 * cos12

    # Chain rule for L = sqrt(x^2 + y^2) and theta = atan2(y, x) - pi/2:
    # dL = (x dx + y dy) / L
    # dtheta = (-y dx + x dy) / L^2
    j00 = (x * dx_dq1 + y * dy_dq1) / l_safe
    j01 = (x * dx_dq2 + y * dy_dq2) / l_safe
    j10 = (-y * dx_dq1 + x * dy_dq1) / l_sq
    j11 = (-y * dx_dq2 + x * dy_dq2) / l_sq

    row0 = torch.stack((j00, j01), dim=-1)
    row1 = torch.stack((j10, j11), dim=-1)
    jacobian = torch.stack((row0, row1), dim=-2)
    return leg_len, theta, jacobian, singular_mask


def compute_virtual_leg_state(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    *,
    offset: float = 0.054,
    l1: float = 0.15,
    l2: float = 0.25,
    min_leg_len: float = 1.0e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute batched virtual leg states ``(L, theta, dL, dtheta, J, singular_mask)``."""
    q1, q2, dq1, dq2 = joints_to_virtual_angles(joint_pos, joint_vel)
    leg_len, theta, jacobian, singular_mask = forward_kinematics_and_jacobian(
        q1, q2, offset=offset, l1=l1, l2=l2, min_leg_len=min_leg_len
    )
    d_leg_len = jacobian[..., 0, 0] * dq1 + jacobian[..., 0, 1] * dq2
    d_theta = jacobian[..., 1, 0] * dq1 + jacobian[..., 1, 1] * dq2
    return leg_len, theta, d_leg_len, d_theta, jacobian, singular_mask


@dataclass
class VmcOutput:
    """Container for batched VMC control outputs and diagnostics."""

    efforts: torch.Tensor  # (N, 6) clipped joint efforts in WL_JOINT_NAMES order
    raw_efforts: torch.Tensor  # (N, 6) pre-clip joint efforts
    leg_len: torch.Tensor  # (N, 2)
    theta: torch.Tensor  # (N, 2)
    d_leg_len: torch.Tensor  # (N, 2)
    d_theta: torch.Tensor  # (N, 2)
    virtual_force: torch.Tensor  # (N, 2) radial force F [N]
    virtual_torque: torch.Tensor  # (N, 2) angular torque T [N*m]
    singular_mask: torch.Tensor  # (N, 2) bool


def compute_vmc_control(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    theta_ref: torch.Tensor,
    l0_ref: torch.Tensor,
    wheel_vel_ref: torch.Tensor,
    *,
    offset: float = 0.054,
    l1: float = 0.15,
    l2: float = 0.25,
    feedforward_force: float = 40.0,
    kp_l0: float = 900.0,
    kd_l0: float = 20.0,
    kp_theta: float = 50.0,
    kd_theta: float = 3.0,
    wheel_kd: float = 0.5,
    leg_effort_limit: float = 30.0,
    wheel_effort_limit: float = 5.0,
    min_leg_len: float = 1.0e-4,
) -> VmcOutput:
    """Compute batched VMC leg efforts and P-velocity wheel efforts.

    Sign conventions:
        - Positive radial force ``F`` extends the leg (increases ``L``).
        - Positive angular torque ``T`` increases ``theta``.
        - Wheel torque is computed in each wheel's raw joint coordinate:
          ``tau_w = wheel_kd * (wheel_vel_ref - wheel_vel)``.
    """
    leg_len, theta, d_leg_len, d_theta, jacobian, singular_mask = compute_virtual_leg_state(
        joint_pos, joint_vel, offset=offset, l1=l1, l2=l2, min_leg_len=min_leg_len
    )

    virtual_force = feedforward_force + kp_l0 * (l0_ref - leg_len) - kd_l0 * d_leg_len
    theta_err = wrap_to_pi(theta_ref - theta)
    virtual_torque = kp_theta * theta_err - kd_theta * d_theta

    # tau = J^T @ [F, T]
    tau1 = jacobian[..., 0, 0] * virtual_force + jacobian[..., 1, 0] * virtual_torque
    tau2 = jacobian[..., 0, 1] * virtual_force + jacobian[..., 1, 1] * virtual_torque

    # Wheel velocity proportional loop in raw joint coordinates
    wheel_vel = torch.stack((joint_vel[..., 2], joint_vel[..., 5]), dim=-1)
    tau_wheel = wheel_kd * (wheel_vel_ref - wheel_vel)

    # Assemble in canonical WL_JOINT_NAMES order, negating right-leg torques back to URDF frame
    raw_efforts = torch.stack(
        (
            tau1[..., 0],
            tau2[..., 0],
            tau_wheel[..., 0],
            -tau1[..., 1],
            -tau2[..., 1],
            tau_wheel[..., 1],
        ),
        dim=-1,
    )

    # Guard against any non-finite intermediate values before clipping
    raw_efforts = torch.nan_to_num(raw_efforts, nan=0.0, posinf=0.0, neginf=0.0)

    limits = raw_efforts.new_tensor(
        [
            leg_effort_limit,
            leg_effort_limit,
            wheel_effort_limit,
            leg_effort_limit,
            leg_effort_limit,
            wheel_effort_limit,
        ]
    )
    efforts = torch.clamp(raw_efforts, min=-limits, max=limits)

    return VmcOutput(
        efforts=efforts,
        raw_efforts=raw_efforts,
        leg_len=leg_len,
        theta=theta,
        d_leg_len=d_leg_len,
        d_theta=d_theta,
        virtual_force=virtual_force,
        virtual_torque=virtual_torque,
        singular_mask=singular_mask,
    )


def upstream_legacy_vmc_torques(
    q1: torch.Tensor,
    q2: torch.Tensor,
    virtual_force: torch.Tensor,
    virtual_torque: torch.Tensor,
    *,
    offset: float = 0.054,
    l1: float = 0.15,
    l2: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation of upstream Wheel-Legged-Gym ``VMC()`` for diff verification only."""
    leg_len, theta, _, _ = forward_kinematics(q1, q2, offset=offset, l1=l1, l2=l2)
    theta0 = theta + HALF_PI
    t11 = l1 * torch.sin(theta0 - q1) - l2 * torch.sin(q1 + q2 - theta0)
    t12 = (l1 * torch.cos(theta0 - q1) - l2 * torch.cos(q1 + q2 - theta0)) / leg_len
    t21 = -l2 * torch.sin(q1 + q2 - theta0)
    t22 = -l2 * torch.cos(q1 + q2 - theta0) / leg_len
    tau1 = t11 * virtual_force - t12 * virtual_torque
    tau2 = t21 * virtual_force - t22 * virtual_torque
    return tau1, tau2

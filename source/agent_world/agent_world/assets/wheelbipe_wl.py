# =============================================================================
# Copyright (c) 2026 SCUTRobotLab / CountryRat
# Derived from clearlab-sustech/Wheel-Legged-Gym (commit c354431, BSD-3-Clause)
# Copyright (c) 2021, ETH Zurich, Nikita Rudin
# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Asset configuration for the SUSTech CLEAR Lab 6-DoF wheel-legged robot (WL).

Source repository:
    https://github.com/clearlab-sustech/Wheel-Legged-Gym (commit c354431)
    Root LICENSE: BSD-3-Clause; resources/robots/wl/package.xml: BSD.
    Because upstream does not ship a dedicated `licenses/assets/` file for the STL meshes,
    this module generates a local import copy from the local upstream directory
    (configurable via ``WL_ASSET_SOURCE_DIR``, default ``/mnt/rl_data/Wheel-Legged-Gym/resources/robots/wl``)
    into ``assets/generated/wl/`` (git-ignored).

Import-copy patch:
    Only changes ``l_wheel_Joint`` and ``r_wheel_Joint`` from ``type="revolute"`` to
    ``type="continuous"`` while keeping effort/velocity limits, inertial properties,
    collision geometries, and relative ``../meshes/*.STL`` paths untouched.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg

from agent_world import AssetPath

WL_SOURCE_COMMIT = "c354431"
WL_DEFAULT_SOURCE_DIR = "/mnt/rl_data/Wheel-Legged-Gym/resources/robots/wl"

# Explicit canonical joint ordering required by WL VMC control and observations.
WL_JOINT_NAMES: tuple[str, ...] = (
    "lf0_Joint",
    "lf1_Joint",
    "l_wheel_Joint",
    "rf0_Joint",
    "rf1_Joint",
    "r_wheel_Joint",
)

WL_LEG_JOINT_NAMES: tuple[str, ...] = (
    "lf0_Joint",
    "lf1_Joint",
    "rf0_Joint",
    "rf1_Joint",
)

WL_WHEEL_JOINT_NAMES: tuple[str, ...] = (
    "l_wheel_Joint",
    "r_wheel_Joint",
)

WL_DEFAULT_JOINT_POS: dict[str, float] = {
    "lf0_Joint": 0.5,
    "lf1_Joint": 0.35,
    "l_wheel_Joint": 0.0,
    "rf0_Joint": -0.5,
    "rf1_Joint": -0.35,
    "r_wheel_Joint": 0.0,
}

# Kinematic & geometric parameters from upstream wl.urdf / wheel_legged_config.py
WL_HIP_OFFSET_X: float = 0.054
WL_THIGH_LENGTH: float = 0.15
WL_CALF_LENGTH: float = 0.25
WL_HIP_MOUNT_Z: float = 0.131
WL_WHEEL_RADIUS: float = 0.0675

# At default pose (lf0=0.5, lf1=0.35), FK gives y = 0.236922 m, L = 0.236933 m.
# Wheel center in base_link is z = 0.131 - 0.236922 = -0.105922 m.
# Wheel bottom in base_link is z = -0.105922 - 0.0675 = -0.173422 m.
# Spawn slightly above ground contact (0.178 m, ~4.6 mm clearance) for clean touchdown
# without drop-bounce or initial ground penetration.
WL_INIT_BASE_HEIGHT: float = 0.178


def get_wl_source_dir() -> Path:
    """Resolve the upstream WL robot resource directory."""
    return Path(os.environ.get("WL_ASSET_SOURCE_DIR", WL_DEFAULT_SOURCE_DIR)).expanduser().resolve()


def ensure_wl_urdf(source_dir: Path | None = None) -> str:
    """Create (or refresh) the local continuous-wheel URDF import copy for Isaac Lab.

    Preserves relative ``../meshes/*.STL`` paths, exact mesh filename casing,
    collision geometries, inertial tags, and wheel effort/velocity limits.
    """
    src_root = get_wl_source_dir() if source_dir is None else Path(source_dir).expanduser().resolve()
    src_urdf = src_root / "urdf" / "wl.urdf"
    src_meshes = src_root / "meshes"
    if not src_urdf.is_file():
        raise FileNotFoundError(
            f"Upstream WL URDF not found at {src_urdf}. "
            f"Set WL_ASSET_SOURCE_DIR to a valid Wheel-Legged-Gym resources/robots/wl directory."
        )
    if not src_meshes.is_dir():
        raise FileNotFoundError(f"Upstream WL meshes directory not found at {src_meshes}.")

    gen_root = Path(AssetPath) / "generated" / "wl"
    gen_urdf_dir = gen_root / "urdf"
    gen_urdf_dir.mkdir(parents=True, exist_ok=True)
    gen_meshes_link = gen_root / "meshes"

    if gen_meshes_link.is_symlink():
        if gen_meshes_link.resolve() != src_meshes:
            gen_meshes_link.unlink()
            gen_meshes_link.symlink_to(src_meshes, target_is_directory=True)
    elif not gen_meshes_link.exists():
        gen_meshes_link.symlink_to(src_meshes, target_is_directory=True)

    dst_urdf = gen_urdf_dir / "wl_continuous.urdf"

    tree = ET.parse(src_urdf)
    root = tree.getroot()
    patched_wheels: list[str] = []
    for joint in root.findall("joint"):
        jname = joint.get("name", "")
        if jname in WL_WHEEL_JOINT_NAMES:
            joint.set("type", "continuous")
            patched_wheels.append(jname)
    if set(patched_wheels) != set(WL_WHEEL_JOINT_NAMES):
        raise RuntimeError(f"Expected to patch {WL_WHEEL_JOINT_NAMES}, patched {patched_wheels}")

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if not dst_urdf.is_file() or dst_urdf.read_bytes() != xml_bytes:
        dst_urdf.write_bytes(xml_bytes)

    return str(dst_urdf)


def build_wheelbipe_wl_cfg(
    *,
    fix_base: bool = False,
    init_pos: tuple[float, float, float] = (0.0, 0.0, WL_INIT_BASE_HEIGHT),
    source_dir: Path | None = None,
) -> ArticulationCfg:
    """Build an ArticulationCfg for WL using Isaac Lab's UrdfFileCfg auto-converter."""
    urdf_path = ensure_wl_urdf(source_dir=source_dir)
    usd_cache_dir = str(Path(AssetPath) / "generated" / "wl" / "usd")
    usd_name = "wl_fixed.usd" if fix_base else "wl_floating.usd"

    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=urdf_path,
            usd_dir=usd_cache_dir,
            usd_file_name=usd_name,
            force_usd_conversion=False,
            fix_base=fix_base,
            self_collision=False,
            merge_fixed_joints=False,
            replace_cylinders_with_capsules=False,
            activate_contact_sensors=True,
            joint_drive=sim_utils.UrdfFileCfg.JointDriveCfg(
                drive_type="force",
                target_type="none",
                gains=sim_utils.UrdfFileCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0,
                    damping=0.0,
                ),
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=fix_base,
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=init_pos,
            joint_pos=dict(WL_DEFAULT_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        actuators={
            "legs": IdealPDActuatorCfg(
                joint_names_expr=list(WL_LEG_JOINT_NAMES),
                stiffness=0.0,
                damping=0.0,
                effort_limit=30.0,
                velocity_limit=1000.0,
            ),
            "wheels": IdealPDActuatorCfg(
                joint_names_expr=list(WL_WHEEL_JOINT_NAMES),
                stiffness=0.0,
                damping=0.0,
                effort_limit=5.0,
                velocity_limit=1000.0,
            ),
        },
    )


Wheelbipe_WL_VMC_CFG: ArticulationCfg = build_wheelbipe_wl_cfg(fix_base=False)

# =============================================================================
# Copyright (c) 2026 CountryRat
# Derived from SCUTRobotLab/wheeled-legged_RL (MIT)
# SPDX-License-Identifier: MIT
# =============================================================================
"""WL-scaled RoboMaster rough terrain and RayCaster scanner configurations."""

from __future__ import annotations

import isaaclab.terrains as terrain_gen
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

# RayCaster grid geometry for WL (wheelbase ~0.40 m, leg reach ~0.30 m):
# size=(0.72, 0.48), resolution=0.12 -> 7 x 5 = 35 rays centered on base_link, yaw-aligned.
WL_HEIGHT_SCAN_RESOLUTION: float = 0.12
WL_HEIGHT_SCAN_SIZE: tuple[float, float] = (0.72, 0.48)
WL_HEIGHT_SCAN_NUM_POINTS: int = 35  # 7 (x: -0.36..+0.36) x 5 (y: -0.24..+0.24)
WL_HEIGHT_SCAN_CLIP: tuple[float, float] = (-1.0, 1.0)


def make_wl_height_scanner_cfg(mesh_prim_path: str = "/World/ground") -> RayCasterCfg:
    """Create a yaw-aligned body height scanner bound to WL's base_link."""
    return RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 5.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(
            resolution=WL_HEIGHT_SCAN_RESOLUTION,
            size=WL_HEIGHT_SCAN_SIZE,
        ),
        debug_vis=False,
        mesh_prim_paths=[mesh_prim_path],
    )


# Low-difficulty RM rough sub-terrains sized for WL (wheel radius 0.0675 m, nominal base_z 0.15 m):
# - plane_for_wl: flat reference (25%)
# - slope_for_wl_low: gentle pyramid slope 3%..12% (~1.7..6.8 deg), 1.8 m flat spawn platform (25%)
# - inv_slope_for_wl_low: gentle inverted pyramid slope 3%..12% (~1.7..6.8 deg), 1.8 m center platform (25%)
# - random_uniform_for_wl: gentle uneven ground +/-1.5 cm (3 cm peak-to-peak < 0.5x wheel radius) (25%)
WL_PLANE_SUBTERRAIN = terrain_gen.MeshPlaneTerrainCfg(
    proportion=0.25,
)

WL_SLOPE_LOW_SUBTERRAIN = terrain_gen.HfPyramidSlopedTerrainCfg(
    proportion=0.25,
    slope_range=(0.03, 0.12),
    platform_width=1.8,
    inverted=False,
    border_width=0.5,
)

WL_INV_SLOPE_LOW_SUBTERRAIN = terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
    proportion=0.25,
    slope_range=(0.03, 0.12),
    platform_width=1.8,
    inverted=True,
    border_width=0.5,
)

WL_RANDOM_UNIFORM_SUBTERRAIN = terrain_gen.HfRandomUniformTerrainCfg(
    proportion=0.25,
    noise_range=(-0.015, 0.015),
    noise_step=0.005,
    downsampled_scale=0.25,
    border_width=0.5,
)

WL_RM_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=3.0,
    border_height=0.0,
    num_rows=6,  # difficulty levels 0..5 across difficulty_range
    num_cols=8,  # 2 columns per sub-terrain type (4 types x 2 cols = 8 cols)
    color_scheme="none",
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "plane_for_wl": WL_PLANE_SUBTERRAIN,
        "slope_for_wl_low": WL_SLOPE_LOW_SUBTERRAIN,
        "inv_slope_for_wl_low": WL_INV_SLOPE_LOW_SUBTERRAIN,
        "random_uniform_for_wl": WL_RANDOM_UNIFORM_SUBTERRAIN,
    },
)


# Step 4C: High-difficulty curriculum terrains sized for WL (wheel radius 0.0675 m, L0 in [0.10, 0.30] m):
# - stairs_up_wl: upward pyramid stairs 2..8 cm (up to 1.19x wheel radius), 0.35 m tread
# - stairs_down_wl: downward pyramid stairs 2..8 cm, 0.35 m tread
# - discrete_obstacles_wl: asymmetric raised/recessed boxes 2..7.5 cm for independent L/R leg suspension
# - steep_slope_wl: steeper RM ramps 5%..25% (~3..14 deg)
# - rough_rubble_wl: stronger uneven ground +/-3.5 cm (7 cm peak-to-peak)
WL_STAIRS_UP_SUBTERRAIN = terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
    proportion=0.20,
    step_height_range=(0.02, 0.08),
    step_width=0.35,
    platform_width=2.0,
    border_width=0.5,
    holes=False,
)

WL_STAIRS_DOWN_SUBTERRAIN = terrain_gen.MeshPyramidStairsTerrainCfg(
    proportion=0.20,
    step_height_range=(0.02, 0.08),
    step_width=0.35,
    platform_width=2.0,
    border_width=0.5,
    holes=False,
)

WL_DISCRETE_OBSTACLES_SUBTERRAIN = terrain_gen.HfDiscreteObstaclesTerrainCfg(
    proportion=0.20,
    obstacle_height_mode="choice",
    obstacle_width_range=(0.35, 1.0),
    obstacle_height_range=(0.02, 0.075),
    num_obstacles=24,
    platform_width=1.8,
    border_width=0.5,
)

WL_STEEP_SLOPE_SUBTERRAIN = terrain_gen.HfPyramidSlopedTerrainCfg(
    proportion=0.20,
    slope_range=(0.05, 0.25),
    platform_width=1.8,
    inverted=False,
    border_width=0.5,
)

WL_ROUGH_RUBBLE_SUBTERRAIN = terrain_gen.HfRandomUniformTerrainCfg(
    proportion=0.20,
    noise_range=(-0.035, 0.035),
    noise_step=0.005,
    downsampled_scale=0.25,
    border_width=0.5,
)

WL_RM_HARD_TERRAINS_CFG = TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=3.0,
    border_height=0.0,
    num_rows=10,  # 10 curriculum levels 0..9
    num_cols=10,  # 5 terrain types x 2 cols = 10 cols
    color_scheme="none",
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "stairs_up_wl": WL_STAIRS_UP_SUBTERRAIN,
        "stairs_down_wl": WL_STAIRS_DOWN_SUBTERRAIN,
        "discrete_obstacles_wl": WL_DISCRETE_OBSTACLES_SUBTERRAIN,
        "steep_slope_wl": WL_STEEP_SLOPE_SUBTERRAIN,
        "rough_rubble_wl": WL_ROUGH_RUBBLE_SUBTERRAIN,
    },
)

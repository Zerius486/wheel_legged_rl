# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for ``model3`` rough-terrain locomotion-only fine-tuning."""

import isaaclab.sim as sim_utils
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import (
    HfInvertedPyramidSlopedTerrainCfg,
    HfInvertedPyramidStairsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfPyramidStairsTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfWaveTerrainCfg,
    MeshPlaneTerrainCfg,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.utils import configclass

from wheel_legged_rl.assets import (
    MODEL3_BASE_HEIGHT_MAX,
    MODEL3_BASE_HEIGHT_MIN,
    MODEL3_HIP_REF_POS_B,
    MODEL3_LEG_DRIVE_JOINT_NAMES,
    MODEL3_WHEEL_BODY_NAMES,
)

from ... import mdp
from .jump_env_cfg import (
    MODEL3_JUMP_HEIGHT_CMD,
    Model3JumpCommandsCfg,
    Model3JumpCurriculumCfg,
    Model3JumpEnvCfg,
    Model3JumpRewardsCfg,
    Model3JumpSceneCfg,
)

MODEL3_ROUGH_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=2.0,
    num_rows=6,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.5,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "plane": MeshPlaneTerrainCfg(proportion=0.15),
        "random_uniform": HfRandomUniformTerrainCfg(
            proportion=0.20,
            noise_range=(0.0, 0.03),
            noise_step=0.005,
            downsampled_scale=0.2,
            border_width=1.0,
        ),
        "slope_pyramid": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.05, 0.25),
            platform_width=2.0,
            border_width=1.0,
        ),
        "inv_slope_pyramid": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.05, 0.25),
            platform_width=2.0,
            border_width=1.0,
        ),
        "stair_slope": HfPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.01, 0.035),
            step_width=0.15,
            platform_width=2.0,
            border_width=1.0,
        ),
        "inv_stair_slope": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.01, 0.035),
            step_width=0.15,
            platform_width=2.0,
            border_width=1.0,
        ),
        "wave": HfWaveTerrainCfg(
            proportion=0.10,
            amplitude_range=(0.02, 0.05),
            num_waves=6,
            border_width=1.0,
        ),
    },
)


def _wheel_body_cfg() -> SceneEntityCfg:
    """Build a wheel rigid-body entity config for ``model3``."""
    return SceneEntityCfg("robot", body_names=list(MODEL3_WHEEL_BODY_NAMES), preserve_order=True)


@configclass
class Model3RoughSceneCfg(Model3JumpSceneCfg):
    """Scene configuration with SCUTRobotLab-inspired rough-terrain curriculum."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=MODEL3_ROUGH_TERRAIN_CFG,
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.42)),
        debug_vis=False,
    )


@configclass
class Model3RoughCommandsCfg(Model3JumpCommandsCfg):
    """Rough-terrain locomotion-only commands (no jump commands)."""

    base_command = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        forward_axis_idx=0,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        jump_height_cmd=MODEL3_JUMP_HEIGHT_CMD,
        wheel_body_pattern=".*_wheel_link",
        rel_standing_envs=0.10,
        jump_probability=0.0,
        jump_duration_s=1.0,
        cooldown_s=1.2,
        min_flight_time_s=0.15,
        min_flight_height_m=0.21,
        step_trigger_scanner_name=None,
        step_trigger_initial_delay_s=1.0,
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(
            lin_vel_x=(-1.5, 2.0),
            ang_vel_z=(-1.5, 1.5),
            leg_length=(0.14, 0.20),
        ),
    )


@configclass
class Model3RoughRewardsCfg(Model3JumpRewardsCfg):
    """Rough-terrain reward suite allowing independent left/right suspension compliance."""

    leg_symmetry = RewTerm(
        func=mdp.body_leg_symmetry_l2,
        weight=-8.0,
        params={
            "wheel_asset_cfg": _wheel_body_cfg(),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_angle_symmetry = RewTerm(
        func=mdp.body_leg_angle_symmetry_l2,
        weight=-6.0,
        params={
            "wheel_asset_cfg": _wheel_body_cfg(),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_joint_mirror_symmetry = RewTerm(
        func=mdp.leg_joint_mirror_symmetry_l2,
        weight=-1.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )


@configclass
class Model3RoughEnvCfg(Model3JumpEnvCfg):
    """Configuration for the ``model3`` rough-terrain locomotion-only RL environment."""

    scene: Model3RoughSceneCfg = Model3RoughSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: Model3RoughCommandsCfg = Model3RoughCommandsCfg()
    rewards: Model3RoughRewardsCfg = Model3RoughRewardsCfg()
    curriculum: Model3JumpCurriculumCfg = Model3JumpCurriculumCfg()

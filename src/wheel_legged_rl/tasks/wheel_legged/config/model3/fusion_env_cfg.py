# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configurations for ``model3`` fusion (rough locomotion + flat jump) and Sim2Real DR."""

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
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
    MODEL3_WHEEL_JOINT_NAMES,
)

from ... import mdp
from .env_cfg import Model3EventCfg
from .jump_env_cfg import (
    MODEL3_JUMP_HEIGHT_CMD,
    Model3JumpCommandsCfg,
    Model3JumpCurriculumCfg,
    Model3JumpRewardsCfg,
)
from .rough_env_cfg import Model3RoughEnvCfg, Model3RoughSceneCfg

MODEL3_FUSION_TERRAIN_CFG = TerrainGeneratorCfg(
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
        "plane": MeshPlaneTerrainCfg(proportion=0.30),
        "random_uniform": HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.0, 0.03),
            noise_step=0.005,
            downsampled_scale=0.2,
            border_width=1.0,
        ),
        "slope_pyramid": HfPyramidSlopedTerrainCfg(
            proportion=0.12,
            slope_range=(0.05, 0.25),
            platform_width=2.0,
            border_width=1.0,
        ),
        "inv_slope_pyramid": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.12,
            slope_range=(0.05, 0.25),
            platform_width=2.0,
            border_width=1.0,
        ),
        "stair_slope": HfPyramidStairsTerrainCfg(
            proportion=0.12,
            step_height_range=(0.01, 0.035),
            step_width=0.15,
            platform_width=2.0,
            border_width=1.0,
        ),
        "inv_stair_slope": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.09,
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
class Model3FusionSceneCfg(Model3RoughSceneCfg):
    """Scene configuration mixing 30% flat tiles for jumping with 70% rough tiles for locomotion."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=MODEL3_FUSION_TERRAIN_CFG,
        max_init_terrain_level=2,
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
class Model3FusionCommandsCfg(Model3JumpCommandsCfg):
    """Commands issuing jumps only on flat tiles and locomotion-only commands on rough tiles."""

    base_command = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        forward_axis_idx=0,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        jump_height_cmd=MODEL3_JUMP_HEIGHT_CMD,
        wheel_body_pattern=".*_wheel_link",
        rel_standing_envs=0.10,
        jump_probability=0.65,
        jump_duration_s=1.0,
        cooldown_s=1.2,
        min_flight_time_s=0.15,
        min_flight_height_m=0.21,
        step_trigger_scanner_name=None,
        flat_only_scanner_name="height_scanner",
        flat_only_max_roughness_m=0.02,
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(
            lin_vel_x=(-1.5, 2.0),
            ang_vel_z=(-1.5, 1.5),
            leg_length=(0.14, 0.20),
        ),
    )


@configclass
class Model3FusionRewardsCfg(Model3JumpRewardsCfg):
    """Balanced symmetry rewards for both flat symmetric jumping and rough-terrain compliance."""

    leg_symmetry = RewTerm(
        func=mdp.body_leg_symmetry_l2,
        weight=-12.0,
        params={
            "wheel_asset_cfg": _wheel_body_cfg(),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_angle_symmetry = RewTerm(
        func=mdp.body_leg_angle_symmetry_l2,
        weight=-7.0,
        params={
            "wheel_asset_cfg": _wheel_body_cfg(),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_joint_mirror_symmetry = RewTerm(
        func=mdp.leg_joint_mirror_symmetry_l2,
        weight=-2.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )


@configclass
class Model3FusionEnvCfg(Model3RoughEnvCfg):
    """Configuration for ``model3`` unified rough locomotion and flat-ground forward jumping."""

    scene: Model3FusionSceneCfg = Model3FusionSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: Model3FusionCommandsCfg = Model3FusionCommandsCfg()
    rewards: Model3FusionRewardsCfg = Model3FusionRewardsCfg()
    curriculum: Model3JumpCurriculumCfg = Model3JumpCurriculumCfg()


@configclass
class Model3Sim2RealEventCfg(Model3EventCfg):
    """Sim2Real domain randomization over mass, CoM, wheel friction, actuator gains, and pushes."""

    randomize_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "mass_distribution_params": (-0.8, 1.5),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    randomize_base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    randomize_wheel_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=list(MODEL3_WHEEL_BODY_NAMES)),
            "static_friction_range": (0.4, 1.4),
            "dynamic_friction_range": (0.4, 1.4),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    randomize_leg_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
            "stiffness_distribution_params": (0.75, 1.25),
            "damping_distribution_params": (0.75, 1.25),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_wheel_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_WHEEL_JOINT_NAMES),
                preserve_order=True,
            ),
            "damping_distribution_params": (0.75, 1.25),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.6, 0.6), "y": (-0.4, 0.4)}},
    )


@configclass
class Model3Sim2RealActionsCfg:
    """Action configuration with 0-2 control-step (0-20 ms) latency for Sim2Real robustness."""

    leg_drives = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
        scale=0.5,
        use_default_offset=True,
        preserve_order=True,
        min_delay=0,
        max_delay=2,
    )
    wheel_vel = mdp.DelayedJointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(MODEL3_WHEEL_JOINT_NAMES),
        scale=20.0,
        use_default_offset=False,
        preserve_order=True,
        min_delay=0,
        max_delay=2,
    )


@configclass
class Model3Sim2RealEnvCfg(Model3FusionEnvCfg):
    """Configuration for ``model3`` Sim2Real domain-randomized fusion fine-tuning."""

    actions: Model3Sim2RealActionsCfg = Model3Sim2RealActionsCfg()
    events: Model3Sim2RealEventCfg = Model3Sim2RealEventCfg()

    def __post_init__(self) -> None:
        """Enable per-episode gas-spring parameter randomization without mutating shared defaults."""
        super().__post_init__()
        actuators = dict(self.scene.robot.actuators)
        actuators["springs"] = actuators["springs"].replace(
            preload_scale_range=(0.80, 1.20),
            stiffness_scale_range=(0.80, 1.20),
            damping_scale_range=(0.75, 1.25),
        )
        self.scene.robot = self.scene.robot.replace(actuators=actuators)

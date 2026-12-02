# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for the model3 step-up jumping and locomotion task."""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import (
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPitTerrainCfg,
    MeshPlaneTerrainCfg,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.utils import configclass
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from wheel_legged_rl.assets import (
    MODEL3_BASE_HEIGHT_MAX,
    MODEL3_BASE_HEIGHT_MIN,
    MODEL3_CFG,
    MODEL3_HIP_REF_POS_B,
    MODEL3_LEG_DRIVE_JOINT_NAMES,
    MODEL3_LEG_PEAK_EFFORT_LIMIT,
    MODEL3_PASSIVE_KNEE_JOINT_NAMES,
    MODEL3_UNDESIRED_CONTACT_BODY_NAMES,
    MODEL3_WHEEL_BODY_NAMES,
    MODEL3_WHEEL_JOINT_NAMES,
)
from wheel_legged_rl.models import HISTORY_LENGTH

from ... import mdp
from .env_cfg import (
    Model3ActionsCfg,
    Model3EnvCfg,
    Model3ObservationsCfg,
    Model3PhysicsCfg,
    Model3RewardsCfg,
    Model3SceneCfg,
    Model3TerminationsCfg,
)

MODEL3_JUMP_HEIGHT_CMD: float = 0.35
MODEL3_JUMP_CMD_THRESHOLD: float = 0.28

MODEL3_STEP_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(6.0, 6.0),
    border_width=2.0,
    num_rows=6,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "step_pit": MeshPitTerrainCfg(
            proportion=0.70,
            pit_depth_range=(0.05, 0.30),
            platform_width=2.4,
            double_pit=False,
        ),
        "step_stairs": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.05, 0.30),
            step_width=0.65,
            platform_width=2.2,
            border_width=0.5,
        ),
        "flat": MeshPlaneTerrainCfg(proportion=0.10),
    },
)


@configclass
class Model3JumpPhysicsCfg(Model3PhysicsCfg):
    """PhysX preset expanding GPU rigid patch capacity for generated trimesh step terrains."""

    isaacsim_physx: PhysxCfg = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    ovphysx: OvPhysxCfg = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    default: PhysxCfg = isaacsim_physx


@configclass
class Model3JumpSceneCfg(Model3SceneCfg):
    """Scene configuration with curriculum 5 cm to 30 cm step terrains and RayCaster scanner."""

    ground: AssetBaseCfg | None = None

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=None,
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

    robot: ArticulationCfg = MODEL3_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        actuators={
            **MODEL3_CFG.actuators,
            "leg_drives": MODEL3_CFG.actuators["leg_drives"].replace(
                effort_limit_sim=MODEL3_LEG_PEAK_EFFORT_LIMIT,
                stiffness=60.0,
                damping=2.0,
            ),
        },
    )

    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.0, 0.6]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class Model3JumpCommandsCfg:
    """Jump-capable 3D command specifications with automatic step-edge jump triggering."""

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
        step_trigger_height_m=0.035,
        step_trigger_initial_delay_s=1.0,
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(
            lin_vel_x=(-1.5, 2.0),
            ang_vel_z=(-1.5, 1.5),
            leg_length=(0.14, 0.20),
        ),
    )


@configclass
class Model3JumpActionsCfg(Model3ActionsCfg):
    """Action specifications widening leg-drive stroke scale to ``0.5 rad`` for takeoff."""

    leg_drives = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
        scale=0.5,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class Model3JumpObservationsCfg(Model3ObservationsCfg):
    """Observation specifications enabling 77D RayCaster terrain scan for the critic."""

    @configclass
    class PolicyCfg(Model3ObservationsCfg.PolicyCfg):
        """5-frame proprioceptive actor history keeping 25D/125D deployment layout."""

        proprio = ObsTerm(
            func=mdp.proprio_obs,
            noise=mdp.ProprioUniformNoiseCfg(),
            history_length=HISTORY_LENGTH,
            flatten_history_dim=True,
            params={
                "command_name": "base_command",
                "hip_asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                    preserve_order=True,
                ),
                "joint_vel_asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES + MODEL3_WHEEL_JOINT_NAMES),
                    preserve_order=True,
                ),
            },
        )

    @configclass
    class CriticCfg(Model3ObservationsCfg.CriticCfg):
        """Privileged critic observations ``c_t in R^144`` populated with terrain height scan."""

        privileged = ObsTerm(
            func=mdp.critic_obs,
            params={
                "command_name": "base_command",
                "hip_asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                    preserve_order=True,
                ),
                "passive_knee_asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(MODEL3_PASSIVE_KNEE_JOINT_NAMES),
                    preserve_order=True,
                ),
                "joint_vel_asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES + MODEL3_WHEEL_JOINT_NAMES),
                    preserve_order=True,
                ),
                "wheel_asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=list(MODEL3_WHEEL_BODY_NAMES),
                    preserve_order=True,
                ),
                "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
                "forward_axis_idx": 0,
                "height_scanner_cfg": SceneEntityCfg("height_scanner"),
            },
        )

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


def _wheel_sensor_cfg() -> SceneEntityCfg:
    """Build a wheel contact sensor entity config for ``model3``."""
    return SceneEntityCfg("contact_forces", body_names=list(MODEL3_WHEEL_BODY_NAMES), preserve_order=True)


def _wheel_body_cfg() -> SceneEntityCfg:
    """Build a wheel rigid-body entity config for ``model3``."""
    return SceneEntityCfg("robot", body_names=list(MODEL3_WHEEL_BODY_NAMES), preserve_order=True)


def _height_scanner_cfg() -> SceneEntityCfg:
    """Build a terrain RayCaster entity config for ``model3``."""
    return SceneEntityCfg("height_scanner")


@configclass
class Model3JumpRewardsCfg(Model3RewardsCfg):
    """Reference-aligned step-up jump reward suite adapted from ``fudan_rl_wheel_leg`` (``p60.50.2``)."""

    track_lin_vel_x = RewTerm(
        func=mdp.track_lin_vel_x,
        weight=2.0,
        params={"std": 0.5, "command_name": "base_command", "forward_axis_idx": 0},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z,
        weight=1.0,
        params={"std": 0.5, "command_name": "base_command"},
    )
    track_base_height = RewTerm(
        func=mdp.track_base_height_stance,
        weight=1.0,
        params={
            "std": 0.04,
            "command_name": "base_command",
            "kernel": "cauchy",
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "sensor_cfg": _wheel_sensor_cfg(),
            "height_scanner_cfg": _height_scanner_cfg(),
        },
    )
    track_base_height_fine = RewTerm(
        func=mdp.track_base_height_stance,
        weight=0.5,
        params={
            "std": 0.015,
            "command_name": "base_command",
            "kernel": "gaussian",
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "sensor_cfg": _wheel_sensor_cfg(),
            "height_scanner_cfg": _height_scanner_cfg(),
        },
    )
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-12.0)
    terminating = RewTerm(func=mdp.is_terminated, weight=-60.0)
    lin_vel_z = RewTerm(
        func=mdp.lin_vel_z_stance_l2,
        weight=-1.5,
        params={
            "command_name": "base_command",
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "sensor_cfg": _wheel_sensor_cfg(),
        },
    )
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.1)
    leg_symmetry = RewTerm(
        func=mdp.body_leg_symmetry_l2,
        weight=-20.0,
        params={
            "wheel_asset_cfg": _wheel_body_cfg(),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_angle_symmetry = RewTerm(
        func=mdp.body_leg_angle_symmetry_l2,
        weight=-8.0,
        params={
            "wheel_asset_cfg": _wheel_body_cfg(),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_joint_mirror_symmetry = RewTerm(
        func=mdp.leg_joint_mirror_symmetry_l2,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    leg_tilt = RewTerm(
        func=mdp.body_leg_tilt_l2,
        weight=-0.5,
        params={
            "wheel_asset_cfg": _wheel_body_cfg(),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    dof_pos_limits = RewTerm(
        func=mdp.soft_joint_pos_limits_l1,
        weight=-1.0,
        params={
            "margin": 0.03,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    leg_torques = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)

    encourage_jump = RewTerm(
        func=mdp.reference_encourage_jump,
        weight=1.0,
        params={
            "command_name": "base_command",
            "max_height": 0.50,
            "max_vel_z": 3.2,
            "sensor_cfg": _wheel_sensor_cfg(),
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "height_scanner_cfg": _height_scanner_cfg(),
        },
    )
    jump_upward_vel = RewTerm(
        func=mdp.reference_line_z,
        weight=6.0,
        params={
            "command_name": "base_command",
            "max_vel_z": 3.2,
            "sensor_cfg": _wheel_sensor_cfg(),
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "min_height": 0.18,
            "height_scanner_cfg": _height_scanner_cfg(),
            "allow_grounded_push": True,
        },
    )
    jump_takeoff_extension = RewTerm(
        func=mdp.reference_takeoff_extend_body,
        weight=0.5,
        params={
            "target_l0": 0.25,
            "exp_scale": 4.0,
            "command_name": "base_command",
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "wheel_asset_cfg": _wheel_body_cfg(),
            "sensor_cfg": _wheel_sensor_cfg(),
            "forward_axis_idx": 0,
            "min_vel_z": 0.15,
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
        },
    )
    jump_flight = RewTerm(
        func=mdp.jump_flight,
        weight=0.15,
        params={
            "command_name": "base_command",
            "sensor_cfg": _wheel_sensor_cfg(),
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "min_height": 0.18,
            "height_scanner_cfg": _height_scanner_cfg(),
        },
    )
    uncommanded_flight = RewTerm(
        func=mdp.uncommanded_flight,
        weight=-2.0,
        params={
            "command_name": "base_command",
            "sensor_cfg": _wheel_sensor_cfg(),
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
        },
    )
    jump_air_time = RewTerm(
        func=mdp.jump_air_time,
        weight=1.0,
        params={
            "command_name": "base_command",
            "max_air_time": 0.50,
            "sensor_cfg": _wheel_sensor_cfg(),
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "min_height": 0.18,
            "height_scanner_cfg": _height_scanner_cfg(),
        },
    )
    jump_flight_height = RewTerm(
        func=mdp.reference_base_height_flight,
        weight=6.0,
        params={
            "target_height": 0.42,
            "exp_scale": 6.0,
            "command_name": "base_command",
            "min_height": 0.18,
            "sensor_cfg": _wheel_sensor_cfg(),
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "height_scanner_cfg": _height_scanner_cfg(),
        },
    )
    jump_leg_tuck = RewTerm(
        func=mdp.reference_leg_tuck_body,
        weight=1.7,
        params={
            "target_l0": 0.135,
            "exp_scale": 4.0,
            "command_name": "base_command",
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "wheel_asset_cfg": _wheel_body_cfg(),
            "sensor_cfg": _wheel_sensor_cfg(),
            "forward_axis_idx": 0,
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
            "min_height": 0.18,
            "height_scanner_cfg": _height_scanner_cfg(),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={
            "threshold": 5.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=list(MODEL3_UNDESIRED_CONTACT_BODY_NAMES)),
        },
    )
    wheel_air_spin = RewTerm(
        func=mdp.wheel_air_spin_l2,
        weight=-0.01,
        params={
            "wheel_asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_WHEEL_JOINT_NAMES),
                preserve_order=True,
            ),
            "sensor_cfg": _wheel_sensor_cfg(),
            "command_name": "base_command",
            "jump_cmd_threshold": MODEL3_JUMP_CMD_THRESHOLD,
        },
    )


@configclass
class Model3JumpTerminationsCfg(Model3TerminationsCfg):
    """Terrain-relative terminations preventing premature height triggers on step climbs."""

    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(60.0)},
    )
    low_base_height = DoneTerm(
        func=mdp.root_height_below_minimum_terrain,
        params={"minimum_height": 0.095, "height_scanner_cfg": _height_scanner_cfg()},
    )
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "threshold": 30.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]),
        },
    )


@configclass
class Model3JumpCurriculumCfg:
    """Terrain difficulty progression from 5 cm to 30 cm steps."""

    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_step_jump,
        params={"height_scanner_cfg": _height_scanner_cfg()},
    )


@configclass
class Model3JumpEnvCfg(Model3EnvCfg):
    """Configuration for the ``model3`` step-up jumping RL environment."""

    scene: Model3JumpSceneCfg = Model3JumpSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: Model3JumpCommandsCfg = Model3JumpCommandsCfg()
    observations: Model3JumpObservationsCfg = Model3JumpObservationsCfg()
    actions: Model3JumpActionsCfg = Model3JumpActionsCfg()
    rewards: Model3JumpRewardsCfg = Model3JumpRewardsCfg()
    terminations: Model3JumpTerminationsCfg = Model3JumpTerminationsCfg()

    def __post_init__(self) -> None:
        """Apply PhysX terrain patch settings and align height scanner update period."""
        super().__post_init__()
        self.sim.physics = Model3JumpPhysicsCfg()
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.sim.dt * self.decimation

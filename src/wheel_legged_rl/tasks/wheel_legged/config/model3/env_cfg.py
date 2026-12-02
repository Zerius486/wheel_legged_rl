# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for the model3 closed-chain wheel-legged locomotion task."""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from wheel_legged_rl.assets import (
    MODEL3_BASE_HEIGHT_MAX,
    MODEL3_BASE_HEIGHT_MIN,
    MODEL3_CFG,
    MODEL3_CONTROL_DECIMATION,
    MODEL3_GAIN_RANDOMIZATION_RANGE,
    MODEL3_HIP_REF_POS_B,
    MODEL3_LEG_DRIVE_JOINT_NAMES,
    MODEL3_PASSIVE_KNEE_JOINT_NAMES,
    MODEL3_PHYSICS_DT,
    MODEL3_UNDESIRED_CONTACT_BODY_NAMES,
    MODEL3_WHEEL_BODY_NAMES,
    MODEL3_WHEEL_JOINT_NAMES,
)
from wheel_legged_rl.models import HISTORY_LENGTH

from ... import mdp


@configclass
class Model3PhysicsCfg(PresetCfg):
    """Physics presets for ``model3`` requiring PhysX for Mimic and closed-chain constraints."""

    isaacsim_physx: PhysxCfg = PhysxCfg()
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    default: PhysxCfg = isaacsim_physx


@configclass
class Model3SceneCfg(InteractiveSceneCfg):
    """Configuration for the ``model3`` robot scene with full-body contact sensing."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    robot: ArticulationCfg = MODEL3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


@configclass
class Model3CommandsCfg:
    """Command specifications ``(v_x^cmd, yaw_rate^cmd, h^cmd)`` for ``model3`` (+X forward)."""

    base_command = mdp.WheelLeggedCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 5.0),
        rel_standing_envs=0.15,
        forward_axis_idx=0,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        ranges=mdp.WheelLeggedCommandCfg.Ranges(
            lin_vel_x=(-2.0, 2.0),
            ang_vel_z=(-2.0, 2.0),
            leg_length=(0.14, 0.21),
        ),
    )


@configclass
class Model3ActionsCfg:
    """Action specifications: 4 active leg-drive position targets + 2 wheel velocity targets (``R^6``)."""

    leg_drives = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
    )
    wheel_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(MODEL3_WHEEL_JOINT_NAMES),
        scale=20.0,
        use_default_offset=False,
        preserve_order=True,
    )


@configclass
class Model3ObservationsCfg:
    """Asymmetric observation specifications matching the deployed 25D/125D actor and 144D critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        """5-frame flattened proprioceptive history ``s_t = [o_{t-4}; ...; o_t] in R^125``."""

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

        def __post_init__(self) -> None:
            """Enable sensor noise and concatenate proprioceptive policy observations."""
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged critic observations ``c_t in R^144``."""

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
            },
        )

        def __post_init__(self) -> None:
            """Disable sensor noise and concatenate privileged critic observations."""
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Model3EventCfg:
    """Reset and domain randomization configuration preserving closed-chain closure."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "roll": (-0.08, 0.08),
                "pitch": (-0.08, 0.08),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.1, 0.1),
                "z": (-0.05, 0.05),
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.2, 0.2),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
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
            "stiffness_distribution_params": MODEL3_GAIN_RANDOMIZATION_RANGE,
            "damping_distribution_params": MODEL3_GAIN_RANDOMIZATION_RANGE,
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
            "damping_distribution_params": MODEL3_GAIN_RANDOMIZATION_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.25, 0.25)}},
    )


@configclass
class Model3RewardsCfg:
    """Phase 1 model-agnostic locomotion reward suite for ``model3``."""

    track_lin_vel_x = RewTerm(
        func=mdp.track_lin_vel_x,
        weight=1.5,
        params={"std": 0.5, "command_name": "base_command", "forward_axis_idx": 0},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z,
        weight=1.0,
        params={"std": 0.5, "command_name": "base_command"},
    )
    track_base_height = RewTerm(
        func=mdp.track_base_height_gated,
        weight=1.0,
        params={"std": 0.04, "command_name": "base_command", "kernel": "cauchy"},
    )
    track_base_height_fine = RewTerm(
        func=mdp.track_base_height_gated,
        weight=0.5,
        params={"std": 0.015, "command_name": "base_command", "kernel": "gaussian"},
    )
    terminating = RewTerm(func=mdp.is_terminated, weight=-100.0)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-8.0)
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    leg_symmetry = RewTerm(
        func=mdp.body_leg_symmetry_l2,
        weight=-2.0,
        params={
            "wheel_asset_cfg": SceneEntityCfg(
                "robot",
                body_names=list(MODEL3_WHEEL_BODY_NAMES),
                preserve_order=True,
            ),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_angle_symmetry = RewTerm(
        func=mdp.body_leg_angle_symmetry_l2,
        weight=-2.0,
        params={
            "wheel_asset_cfg": SceneEntityCfg(
                "robot",
                body_names=list(MODEL3_WHEEL_BODY_NAMES),
                preserve_order=True,
            ),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    leg_tilt = RewTerm(
        func=mdp.body_leg_tilt_l2,
        weight=-0.3,
        params={
            "wheel_asset_cfg": SceneEntityCfg(
                "robot",
                body_names=list(MODEL3_WHEEL_BODY_NAMES),
                preserve_order=True,
            ),
            "hip_ref_pos_b": MODEL3_HIP_REF_POS_B,
            "forward_axis_idx": 0,
        },
    )
    stand_still = RewTerm(
        func=mdp.stand_still_vel_l2,
        weight=-0.5,
        params={
            "command_name": "base_command",
            "wheel_asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_WHEEL_JOINT_NAMES),
                preserve_order=True,
            ),
            "forward_axis_idx": 0,
        },
    )
    leg_torques = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.0e-5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    wheel_power = RewTerm(
        func=mdp.wheel_power_l1,
        weight=-5.0e-4,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_WHEEL_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    torque_limits = RewTerm(
        func=mdp.applied_torque_limits_l2,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES + MODEL3_WHEEL_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES + MODEL3_WHEEL_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    dof_pos_limits = RewTerm(
        func=mdp.soft_joint_pos_limits_l1,
        weight=-5.0,
        params={
            "margin": 0.06,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-3.0,
        params={
            "threshold": 1.0,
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
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=list(MODEL3_WHEEL_BODY_NAMES),
                preserve_order=True,
            ),
        },
    )


@configclass
class Model3TerminationsCfg:
    """Termination terms preventing falls and low belly-drag reward hacking on ``model3``."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(45.0)},
    )
    low_base_height = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.095},
    )
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "threshold": 5.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]),
        },
    )


@configclass
class Model3EnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the ``model3`` closed-chain wheel-legged robot RL environment."""

    scene: Model3SceneCfg = Model3SceneCfg(num_envs=4096, env_spacing=2.5)
    commands: Model3CommandsCfg = Model3CommandsCfg()
    observations: Model3ObservationsCfg = Model3ObservationsCfg()
    actions: Model3ActionsCfg = Model3ActionsCfg()
    events: Model3EventCfg = Model3EventCfg()
    rewards: Model3RewardsCfg = Model3RewardsCfg()
    terminations: Model3TerminationsCfg = Model3TerminationsCfg()

    def __post_init__(self) -> None:
        """Set simulation timing (500 Hz / 100 Hz control), PhysX backend, and contact period."""
        self.decimation = MODEL3_CONTROL_DECIMATION
        self.episode_length_s = 20.0
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.5, -1.5, 0.8))
        self.sim.dt = MODEL3_PHYSICS_DT
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = False
        self.sim.physics = Model3PhysicsCfg()
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

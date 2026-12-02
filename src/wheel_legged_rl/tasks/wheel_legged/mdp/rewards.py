# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for wheel-legged locomotion matching ``README.md``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor
    from isaaclab.terrains import TerrainImporter

# Linkage constants aligned with docs/robot_params.md (test-model v1.0 parallel 5-bar leg).
C_HIP: float = 0.0945  # half hip spacing along body Y axis [m] (full spacing 0.189 m)
L1: float = 0.210  # thigh length, hip axis to knee axis [m]
L2: float = 0.250  # shank length, knee axis to wheel axle [m]
THETA1_0: float = math.atan2(0.09801029, 0.18572555)  # CAD zero front thigh splay 0.48557355 rad (27.8213 deg)
THETA2_0: float = math.atan2(0.09615449, 0.18669310)  # CAD zero rear thigh splay 0.47560742 rad (27.2503 deg)
L0_MIN: float = 0.1631  # minimum leg length at 19.88 deg hip limit [m]
L0_MAX: float = 0.4410  # maximum leg length at -27.25 deg hip limit [m]
L0_DEFAULT: float = 0.3468  # virtual leg length at CAD zero pose (q = 0) [m]
WHEEL_RADIUS: float = 0.055  # wheel outer radius measured from test-model v1.0 mesh [m]
JUMP_CMD_THRESHOLD: float = 0.45  # h^cmd >= threshold indicates an active jump request [m]
DEFAULT_CONTACT_FORCE_THRESHOLD: float = 1.0  # normal force threshold for wheel-ground contact [N]


def leg_kinematics(joint_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve parallel 5-bar forward kinematics from the 4 active hip angles.

    Accounts for the left-leg ``quat=(0, 0, 1, 0)`` mirror flip in ``robot.usda``,
    the ``2 * C_HIP = 0.189 m`` hip spacing, and the CAD zero-pose offsets.

    Args:
        joint_pos: Hip joint angles of shape ``(num_envs, 4)`` ordered as
            ``[left_thleg1, left_thleg2, right_thleg1, right_thleg2]``, or
            ``(num_envs, 2)`` for a single leg.

    Returns:
        Tuple ``(l0, theta0)`` of virtual leg length [m] and virtual leg fore-aft
        tilt angle [rad], each of shape ``(num_envs, num_legs)``.
    """
    q = joint_pos.reshape(joint_pos.shape[0], -1, 2)
    if q.shape[1] == 2:
        sign1 = q.new_tensor([1.0, -1.0])
        sign2 = q.new_tensor([-1.0, 1.0])
    else:
        sign1 = q.new_ones(q.shape[1])
        sign2 = -q.new_ones(q.shape[1])

    theta1 = THETA1_0 + sign1 * q[..., 0]
    theta2 = THETA2_0 + sign2 * q[..., 1]

    y_k1 = -C_HIP - L1 * torch.sin(theta1)
    z_k1 = -L1 * torch.cos(theta1)
    y_k2 = C_HIP + L1 * torch.sin(theta2)
    z_k2 = -L1 * torch.cos(theta2)

    dy = y_k2 - y_k1
    dz = z_k2 - z_k1
    d = torch.sqrt(torch.clamp(dy**2 + dz**2, min=1.0e-12))
    h = torch.sqrt(torch.clamp(L2**2 - 0.25 * d**2, min=0.0))

    y_w = 0.5 * (y_k1 + y_k2) + h * (dz / d)
    z_w = 0.5 * (z_k1 + z_k2) - h * (dy / d)

    l0 = torch.sqrt(y_w**2 + z_w**2)
    theta0 = torch.atan2(y_w, -z_w)
    return l0, theta0


def leg_length(joint_pos: torch.Tensor) -> torch.Tensor:
    """Compute virtual leg length ``L0`` from the parallel 5-bar hip joint angles.

    Args:
        joint_pos: Hip joint angles of shape ``(num_envs, 4)`` ordered as
            ``[left_thleg1, left_thleg2, right_thleg1, right_thleg2]``.

    Returns:
        Virtual leg lengths [m] of shape ``(num_envs, num_legs)``.
    """
    l0, _ = leg_kinematics(joint_pos)
    return l0


def track_lin_vel_x(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    forward_axis_idx: int = 1,
) -> torch.Tensor:
    """Cauchy kernel on the forward velocity error, ``1 / (1 + (e/std)^2)``.

    Projects longitudinal body velocity onto the horizontal plane (``v_fwd * cos(tilt)``)
    so pitching on slopes is not rewarded. Defaults to ``forward_axis_idx=1`` (+Y) for
    ``test-model v1.0`` and supports ``forward_axis_idx=0`` (+X) for ``model3``.

    Args:
        env: Active manager-based RL environment.
        std: Kernel width parameter [m/s].
        command_name: Name of the command term providing velocity targets.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        forward_axis_idx: Body-frame forward axis index (0 for +X, 1 for +Y).

    Returns:
        Per-environment velocity tracking reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    gravity_fwd = asset.data.projected_gravity_b.torch[:, forward_axis_idx]
    cos_pitch = torch.sqrt(torch.clamp(1.0 - gravity_fwd**2, min=0.0))
    error = command[:, 0] - asset.data.root_lin_vel_b.torch[:, forward_axis_idx] * cos_pitch
    return 1.0 / (1.0 + (error / std) ** 2)


def track_ang_vel_z(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> torch.Tensor:
    """Cauchy kernel on the yaw rate error, ``1 / (1 + (e/std)^2)``.

    Args:
        env: Active manager-based RL environment.
        std: Kernel width parameter [rad/s].
        command_name: Name of the command term providing yaw-rate targets.
        asset_cfg: SceneEntityCfg selecting the robot articulation.

    Returns:
        Per-environment yaw-rate tracking reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = command[:, 1] - asset.data.root_ang_vel_b.torch[:, 2]
    return 1.0 / (1.0 + (error / std) ** 2)


def track_leg_length(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> torch.Tensor:
    """Gaussian kernel on leg-length error ``exp(-(e/std)^2)`` averaged across both legs.

    Args:
        env: Active manager-based RL environment.
        std: Kernel width parameter [m].
        command_name: Name of the command term providing target leg length in column 2.
        asset_cfg: SceneEntityCfg selecting the 4 hip joints in order
            ``[left_thleg1, left_thleg2, right_thleg1, right_thleg2]``.

    Returns:
        Per-environment leg-length tracking reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 2].unsqueeze(-1)
    error = command - leg_length(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    return torch.mean(torch.exp(-torch.square(error / std)), dim=-1)


def leg_symmetry_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> torch.Tensor:
    """L2 penalty on left-right virtual leg-length difference ``(L0_left - L0_right)^2``.

    Args:
        env: Active manager-based RL environment.
        asset_cfg: SceneEntityCfg selecting the 4 active hip joints.

    Returns:
        Per-environment squared leg-length asymmetry of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    l0 = leg_length(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    return torch.square(l0[:, 0] - l0[:, 1])


def hip_coordination_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> torch.Tensor:
    """L2 penalty on virtual-leg fore-aft tilt angle ``theta0^2`` summed over both legs.

    Args:
        env: Active manager-based RL environment.
        asset_cfg: SceneEntityCfg selecting the 4 active hip joints.

    Returns:
        Per-environment summed squared virtual-leg tilt of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    _, theta0 = leg_kinematics(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    return torch.sum(torch.square(theta0), dim=-1)


def _is_jump_commanded(
    env: ManagerBasedRLEnv,
    command_name: str,
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
) -> torch.Tensor:
    """Return a boolean mask indicating environments with an active jump command."""
    return env.command_manager.get_command(command_name)[:, 2] >= jump_cmd_threshold


def _wheel_contact_state(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(in_flight, any_wheel_contact)`` boolean masks from wheel contact sensors."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    in_contact = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0] > contact_force_threshold
    any_contact = torch.any(in_contact, dim=-1)
    return ~any_contact, any_contact


def _stance_mask(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    jump_cmd_threshold: float,
    contact_force_threshold: float,
) -> torch.Tensor:
    """Return True for grounded environments not actively executing a jump."""
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    return ~(jump_cmd | in_flight)


def track_leg_length_stance(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """Gaussian leg-length tracking active only during non-jump ground stance.

    Args:
        env: Active manager-based RL environment.
        std: Kernel width parameter [m].
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        asset_cfg: SceneEntityCfg selecting the 4 active hip joints.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for ground contact [N].

    Returns:
        Per-environment stance leg-length reward of shape ``(num_envs,)``.
    """
    stance_mask = _stance_mask(env, command_name, sensor_cfg, jump_cmd_threshold, contact_force_threshold)
    return track_leg_length(env, std=std, command_name=command_name, asset_cfg=asset_cfg) * stance_mask


def lin_vel_z_stance_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """L2 penalty on world vertical velocity suppressed during jump commands and flight.

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for ground contact [N].

    Returns:
        Per-environment squared vertical velocity penalty of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    stance_mask = _stance_mask(env, command_name, sensor_cfg, jump_cmd_threshold, contact_force_threshold)
    return torch.square(asset.data.root_lin_vel_w.torch[:, 2]) * stance_mask


def jump_upward_vel(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_vel_z: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
) -> torch.Tensor:
    """Reward positive upward base velocity while a jump command is active.

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        max_vel_z: Upper clamp on rewarded upward velocity [m/s].
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].

    Returns:
        Per-environment upward takeoff velocity reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    vel_z = torch.clamp(asset.data.root_lin_vel_w.torch[:, 2], min=0.0, max=max_vel_z)
    return vel_z * jump_cmd


def jump_takeoff_extension(
    env: ManagerBasedRLEnv,
    target_l0: float,
    std: float,
    command_name: str,
    min_vel_z: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """Reward extending both legs during grounded upward push-off under a jump command.

    Args:
        env: Active manager-based RL environment.
        target_l0: Desired extended virtual leg length during push-off [m].
        std: Gaussian kernel width [m].
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        min_vel_z: Minimum upward velocity [m/s] gating takeoff extension reward.
        asset_cfg: SceneEntityCfg selecting the 4 active hip joints.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for ground contact [N].

    Returns:
        Per-environment takeoff extension reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    _, any_contact = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    takeoff_mask = jump_cmd & any_contact & (asset.data.root_lin_vel_w.torch[:, 2] > min_vel_z)
    l0 = leg_length(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    reward = torch.mean(torch.exp(-torch.square((l0 - target_l0) / std)), dim=-1)
    return reward * takeoff_mask


def _above_min_height(
    env: ManagerBasedRLEnv,
    min_height: float | None,
    asset_cfg: SceneEntityCfg,
    height_scanner_cfg: SceneEntityCfg | None,
) -> torch.Tensor | bool:
    """Return a boolean mask requiring local terrain clearance above ``min_height``."""
    if min_height is None:
        return True
    asset: Articulation = env.scene[asset_cfg.name]
    return (asset.data.root_pos_w.torch[:, 2] - _center_ground_height(env, height_scanner_cfg)) > min_height


def jump_flight(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    min_height: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward full airborne state (both wheels off ground) while jump is commanded.

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for ground contact [N].
        min_height: Optional minimum base height above local ground [m] gating credit.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Binary flight indicator of shape ``(num_envs,)`` cast to float.
    """
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    above_min = _above_min_height(env, min_height, asset_cfg, height_scanner_cfg)
    return (jump_cmd & in_flight & above_min).float()


def uncommanded_flight(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """Penalize being airborne when no jump command is active (prevents continuous bouncing).

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for ground contact [N].

    Returns:
        Binary indicator of shape ``(num_envs,)`` equal to 1.0 during unsolicited flight.
    """
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    return ((~jump_cmd) & in_flight).float()


def jump_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_air_time: float = 0.5,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    min_height: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward sustained dual-wheel airtime during a commanded jump.

    Mirrors open-source ``air_time`` / ``encourage_jump`` shaping by rewarding continuous
    airborne duration across both wheels rather than brief wheel-chatter micro-hops.

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        max_air_time: Upper clamp on rewarded airborne duration [s].
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        min_height: Optional minimum base height above local ground [m] gating credit.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Per-environment airborne duration reward of shape ``(num_envs,)``.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    air_time = torch.min(contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids], dim=-1)[0]
    above_min = _above_min_height(env, min_height, asset_cfg, height_scanner_cfg)
    return torch.clamp(air_time, min=0.0, max=max_air_time) * jump_cmd * above_min


def _center_ground_height(
    env: ManagerBasedRLEnv,
    height_scanner_cfg: SceneEntityCfg | None,
) -> torch.Tensor:
    """Return ground elevation directly beneath each robot from a RayCaster, or zeros."""
    sensors = getattr(env.scene, "sensors", None)
    if height_scanner_cfg is None or not sensors or height_scanner_cfg.name not in sensors:
        return torch.zeros(env.num_envs, device=env.device)
    scanner = sensors[height_scanner_cfg.name]
    hit_z = torch.nan_to_num(scanner.data.ray_hits_w.torch[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    return hit_z[:, hit_z.shape[1] // 2]


def jump_flight_height(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    command_name: str,
    min_height: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward base height approaching ``target_height`` during a commanded flight phase.

    Args:
        env: Active manager-based RL environment.
        target_height: Desired apex base height above local ground [m].
        std: Gaussian kernel width [m].
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        min_height: Minimum base height above local ground [m] required for flight credit.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for ground contact [N].
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Per-environment flight height reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    z = asset.data.root_pos_w.torch[:, 2] - _center_ground_height(env, height_scanner_cfg)
    reward = torch.exp(-torch.square((z - target_height) / std))
    return reward * (jump_cmd & in_flight & (z > min_height))


def jump_leg_tuck(
    env: ManagerBasedRLEnv,
    target_l0: float,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """Reward tucking both virtual legs toward ``target_l0`` while airborne during a jump.

    Args:
        env: Active manager-based RL environment.
        target_l0: Desired tucked virtual leg length in flight [m].
        std: Gaussian kernel width [m].
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        asset_cfg: SceneEntityCfg selecting the 4 active hip joints.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for ground contact [N].

    Returns:
        Per-environment airborne leg-tuck reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    l0 = leg_length(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    reward = torch.mean(torch.exp(-torch.square((l0 - target_l0) / std)), dim=-1)
    return reward * (jump_cmd & in_flight)


def body_virtual_leg_kinematics(
    env: ManagerBasedRLEnv,
    wheel_asset_cfg: SceneEntityCfg,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    forward_axis_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute geometry-agnostic virtual leg length and fore-aft tilt from wheel body poses.

    Works identically for serial legs, parallel five-bar linkages, and closed-chain
    crank-rocker legs by measuring the vector from each body-fixed hip reference pivot to
    the corresponding wheel body center in the robot base frame.

    Args:
        env: Active manager-based RL environment.
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m], ordered
            identically to ``wheel_asset_cfg.body_ids``.
        forward_axis_idx: Body-frame forward axis index (0 for +X, 1 for +Y).

    Returns:
        Tuple ``(l0, theta0)`` of virtual leg length [m] and sagittal tilt angle [rad],
        each of shape ``(num_envs, 2)``.
    """
    asset: Articulation = env.scene[wheel_asset_cfg.name]
    root_pos_w = asset.data.root_pos_w.torch[:, :3]
    root_quat_w = asset.data.root_quat_w.torch[:, :4]
    wheel_pos_w = asset.data.body_pos_w.torch[:, wheel_asset_cfg.body_ids, :3]
    rel_pos_w = wheel_pos_w - root_pos_w.unsqueeze(1)
    num_wheels = rel_pos_w.shape[1]
    quat_expanded = root_quat_w.unsqueeze(1).expand(-1, num_wheels, -1).reshape(-1, 4)
    wheel_pos_b = quat_apply_inverse(quat_expanded, rel_pos_w.reshape(-1, 3)).reshape(rel_pos_w.shape)
    hip_ref = wheel_pos_b.new_tensor(hip_ref_pos_b).unsqueeze(0)
    leg_vec_b = wheel_pos_b - hip_ref
    p_fwd = leg_vec_b[..., forward_axis_idx]
    p_z = leg_vec_b[..., 2]
    l0 = torch.sqrt(p_fwd**2 + p_z**2 + 1.0e-12)
    theta0 = torch.atan2(p_fwd, -p_z)
    return l0, theta0


def track_base_height_gated(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    kernel: str = "gaussian",
    upright_min_cos: float = 0.7,
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Track commanded base height with an upright-posture gate preventing belly-drag hacking.

    Args:
        env: Active manager-based RL environment.
        std: Kernel width parameter [m].
        command_name: Name of the command term providing target height in column 2.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        kernel: Kernel type, either ``"gaussian"`` or ``"cauchy"``.
        upright_min_cos: Saturation threshold on ``-projected_gravity_b[:, 2]`` for full gate.
        height_scanner_cfg: Optional RayCaster config used to measure height above terrain.

    Returns:
        Per-environment upright-gated height tracking reward of shape ``(num_envs,)``.

    Raises:
        ValueError: If ``kernel`` is not ``"gaussian"`` or ``"cauchy"``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    height = asset.data.root_pos_w.torch[:, 2] - _center_ground_height(env, height_scanner_cfg)
    error = command[:, 2] - height
    if kernel == "gaussian":
        base_reward = torch.exp(-torch.square(error / std))
    elif kernel == "cauchy":
        base_reward = 1.0 / (1.0 + torch.square(error / std))
    else:
        raise ValueError(f"Unsupported kernel '{kernel}'. Expected 'gaussian' or 'cauchy'.")
    upright_gate = torch.clamp(-asset.data.projected_gravity_b.torch[:, 2], min=0.0, max=upright_min_cos) / max(
        upright_min_cos, 1.0e-6
    )
    return base_reward * upright_gate


def body_leg_symmetry_l2(
    env: ManagerBasedRLEnv,
    wheel_asset_cfg: SceneEntityCfg,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    forward_axis_idx: int = 0,
) -> torch.Tensor:
    """L2 penalty on left-right virtual leg-length asymmetry ``(L0_0 - L0_1)^2``.

    Args:
        env: Active manager-based RL environment.
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m].
        forward_axis_idx: Body-frame forward axis index.

    Returns:
        Per-environment squared leg-length asymmetry of shape ``(num_envs,)``.
    """
    l0, _ = body_virtual_leg_kinematics(env, wheel_asset_cfg, hip_ref_pos_b, forward_axis_idx)
    return torch.square(l0[:, 0] - l0[:, 1])


def body_leg_angle_symmetry_l2(
    env: ManagerBasedRLEnv,
    wheel_asset_cfg: SceneEntityCfg,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    forward_axis_idx: int = 0,
) -> torch.Tensor:
    """L2 penalty on left-right virtual leg fore-aft angle difference ``(theta0_0 - theta0_1)^2``.

    Prevents leg scissoring / straddling across arbitrary closed-chain or serial leg designs.

    Args:
        env: Active manager-based RL environment.
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m].
        forward_axis_idx: Body-frame forward axis index.

    Returns:
        Per-environment squared virtual-leg angle difference of shape ``(num_envs,)``.
    """
    _, theta0 = body_virtual_leg_kinematics(env, wheel_asset_cfg, hip_ref_pos_b, forward_axis_idx)
    return torch.square(theta0[:, 0] - theta0[:, 1])


def body_leg_tilt_l2(
    env: ManagerBasedRLEnv,
    wheel_asset_cfg: SceneEntityCfg,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    forward_axis_idx: int = 0,
) -> torch.Tensor:
    """L2 penalty on virtual-leg fore-aft tilt ``theta0^2`` summed across both legs.

    Args:
        env: Active manager-based RL environment.
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m].
        forward_axis_idx: Body-frame forward axis index.

    Returns:
        Per-environment summed squared virtual-leg tilt of shape ``(num_envs,)``.
    """
    _, theta0 = body_virtual_leg_kinematics(env, wheel_asset_cfg, hip_ref_pos_b, forward_axis_idx)
    return torch.sum(torch.square(theta0), dim=-1)


def stand_still_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    wheel_asset_cfg: SceneEntityCfg,
    lin_cmd_threshold: float = 0.05,
    ang_cmd_threshold: float = 0.05,
    forward_axis_idx: int = 0,
) -> torch.Tensor:
    """Penalize base forward drift and wheel spinning when velocity commands are near zero.

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing velocity targets.
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel joints.
        lin_cmd_threshold: Deadzone threshold for forward linear velocity command [m/s].
        ang_cmd_threshold: Deadzone threshold for yaw rate command [rad/s].
        forward_axis_idx: Body-frame forward axis index.

    Returns:
        Per-environment standing drift/spin penalty of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[wheel_asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_still = (torch.abs(cmd[:, 0]) < lin_cmd_threshold) & (torch.abs(cmd[:, 1]) < ang_cmd_threshold)
    base_drift_sq = torch.square(asset.data.root_lin_vel_b.torch[:, forward_axis_idx])
    wheel_vel_sq = torch.sum(torch.square(asset.data.joint_vel.torch[:, wheel_asset_cfg.joint_ids]), dim=-1)
    return (base_drift_sq + 0.01 * wheel_vel_sq) * is_still.float()


def wheel_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> torch.Tensor:
    """Penalize positive mechanical output power ``sum(max(tau * q_dot, 0))`` on wheels.

    Args:
        env: Active manager-based RL environment.
        asset_cfg: SceneEntityCfg selecting the wheel joints.

    Returns:
        Per-environment positive mechanical power [W] of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    power = asset.data.applied_torque.torch[:, asset_cfg.joint_ids] * asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.clamp(power, min=0.0), dim=-1)


def wheel_air_spin_l2(
    env: ManagerBasedRLEnv,
    wheel_asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    command_name: str | None = None,
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
) -> torch.Tensor:
    """Penalize spinning a wheel whose ground contact force is below threshold.

    When ``command_name`` is provided, the penalty is suppressed during active jump
    commands so takeoff/flight wheel spin for pitch stabilization is not penalized.

    Args:
        env: Active manager-based RL environment.
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel joints (ordered consistently
            with ``sensor_cfg``).
        sensor_cfg: SceneEntityCfg selecting the two wheel bodies on the contact sensor.
        contact_force_threshold: Normal force threshold for ground contact [N].
        command_name: Optional command term name used to suppress penalty during jumps.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].

    Returns:
        Per-environment squared airborne wheel velocity penalty of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[wheel_asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    in_contact = torch.max(torch.linalg.norm(forces, dim=-1), dim=1)[0] > contact_force_threshold
    wheel_vel_sq = torch.square(asset.data.joint_vel.torch[:, wheel_asset_cfg.joint_ids])
    penalty = torch.sum(wheel_vel_sq * (~in_contact).float(), dim=-1)
    if command_name is not None:
        non_jump_mask = (~_is_jump_commanded(env, command_name, jump_cmd_threshold)).float()
        penalty = penalty * non_jump_mask
    return penalty


def soft_joint_pos_limits_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    margin: float = 0.06,
) -> torch.Tensor:
    """L1 penalty when joint positions enter a safety margin inside their soft limits.

    Args:
        env: Active manager-based RL environment.
        asset_cfg: SceneEntityCfg selecting the joints to monitor.
        margin: Margin distance inside lower/upper limits where penalty activates [rad or m].

    Returns:
        Per-environment summed margin violation of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    pos = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    limits = asset.data.soft_joint_pos_limits.torch[:, asset_cfg.joint_ids]
    lower_violation = torch.clamp(margin - (pos - limits[..., 0]), min=0.0)
    upper_violation = torch.clamp(margin - (limits[..., 1] - pos), min=0.0)
    return torch.sum(lower_violation + upper_violation, dim=-1)


def applied_torque_limits_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    soft_ratio: float = 0.85,
) -> torch.Tensor:
    """Squared normalized penalty when applied torque exceeds ``soft_ratio`` of joint effort limits.

    Args:
        env: Active manager-based RL environment.
        asset_cfg: SceneEntityCfg selecting the actuated joints to monitor.
        soft_ratio: Normalized effort fraction threshold above which penalty activates.

    Returns:
        Per-environment summed squared limit excess of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    tau = torch.abs(asset.data.applied_torque.torch[:, asset_cfg.joint_ids])
    limits = torch.clamp(asset.data.joint_effort_limits.torch[:, asset_cfg.joint_ids], min=1.0e-6)
    excess = torch.clamp(tau / limits - soft_ratio, min=0.0)
    return torch.sum(torch.square(excess), dim=-1)


def track_base_height_stance(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    kernel: str = "cauchy",
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Track commanded base height with upright gate only during non-jump ground stance.

    Args:
        env: Active manager-based RL environment.
        std: Kernel width parameter [m].
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        kernel: Kernel type, either ``"gaussian"`` or ``"cauchy"``.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        height_scanner_cfg: Optional RayCaster config used to measure height above terrain.

    Returns:
        Per-environment stance height tracking reward of shape ``(num_envs,)``.
    """
    stance_mask = _stance_mask(env, command_name, sensor_cfg, jump_cmd_threshold, contact_force_threshold)
    return (
        track_base_height_gated(
            env,
            std=std,
            command_name=command_name,
            asset_cfg=asset_cfg,
            kernel=kernel,
            height_scanner_cfg=height_scanner_cfg,
        )
        * stance_mask
    )


def jump_takeoff_extension_body(
    env: ManagerBasedRLEnv,
    target_l0: float,
    std: float,
    command_name: str,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    forward_axis_idx: int = 0,
    min_vel_z: float = 0.15,
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """Reward body-kinematics virtual-leg extension during grounded jump push-off.

    Args:
        env: Active manager-based RL environment.
        target_l0: Desired extended virtual leg length during takeoff [m].
        std: Gaussian kernel width [m].
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m].
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        forward_axis_idx: Body-frame forward axis index (0 for +X, 1 for +Y).
        min_vel_z: Minimum upward velocity [m/s] gating takeoff extension credit.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].

    Returns:
        Per-environment takeoff extension reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[wheel_asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    _, any_contact = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    takeoff_mask = jump_cmd & any_contact & (asset.data.root_lin_vel_w.torch[:, 2] > min_vel_z)
    l0, _ = body_virtual_leg_kinematics(
        env,
        wheel_asset_cfg=wheel_asset_cfg,
        hip_ref_pos_b=hip_ref_pos_b,
        forward_axis_idx=forward_axis_idx,
    )
    reward = torch.mean(torch.exp(-torch.square((l0 - target_l0) / std)), dim=-1)
    return reward * takeoff_mask


def jump_leg_tuck_body(
    env: ManagerBasedRLEnv,
    target_l0: float,
    std: float,
    command_name: str,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    forward_axis_idx: int = 0,
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    min_height: float | None = None,
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward body-kinematics virtual-leg tucking while airborne during a commanded jump.

    Args:
        env: Active manager-based RL environment.
        target_l0: Desired tucked virtual leg length in flight [m].
        std: Gaussian kernel width [m].
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m].
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        forward_axis_idx: Body-frame forward axis index (0 for +X, 1 for +Y).
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].
        min_height: Optional minimum base height above local ground [m] gating credit.
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Per-environment airborne leg-tuck reward of shape ``(num_envs,)``.
    """
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    l0, _ = body_virtual_leg_kinematics(
        env,
        wheel_asset_cfg=wheel_asset_cfg,
        hip_ref_pos_b=hip_ref_pos_b,
        forward_axis_idx=forward_axis_idx,
    )
    reward = torch.mean(torch.exp(-torch.square((l0 - target_l0) / std)), dim=-1)
    above_min = _above_min_height(env, min_height, wheel_asset_cfg, height_scanner_cfg)
    return reward * (jump_cmd & in_flight & above_min)


def step_elevation_gain(
    env: ManagerBasedRLEnv,
    height_scanner_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    max_elevation: float = 0.35,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """Reward climbing onto elevated terrain above the spawn origin while wheel-grounded.

    Args:
        env: Active manager-based RL environment.
        height_scanner_cfg: SceneEntityCfg selecting the terrain RayCaster sensor.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        max_elevation: Maximum rewarded terrain elevation above spawn origin [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].

    Returns:
        Per-environment clamped ground elevation gain [m] of shape ``(num_envs,)``.
    """
    ground_z = _center_ground_height(env, height_scanner_cfg)
    elev = torch.clamp(ground_z - env.scene.env_origins[:, 2], min=0.0, max=max_elevation)
    _, any_contact = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    return elev * any_contact.float()


def root_height_below_minimum_terrain(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Terminate when base height above local ground falls below ``minimum_height``.

    Args:
        env: Active manager-based RL environment.
        minimum_height: Minimum allowed base height above the local terrain surface [m].
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Boolean termination mask of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w.torch[:, 2] - _center_ground_height(env, height_scanner_cfg)
    return height < minimum_height


def terrain_levels_step_jump(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    height_scanner_cfg: SceneEntityCfg | None = None,
    promote_dist: float = 2.0,
    demote_dist: float = 0.5,
) -> torch.Tensor:
    """Update terrain curriculum levels based on planar distance cleared from spawn.

    Args:
        env: Active manager-based RL environment.
        env_ids: Environment indices being reset.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        height_scanner_cfg: Optional RayCaster config (reserved for step diagnostics).
        promote_dist: Planar distance from spawn origin [m] required to promote level.
        demote_dist: Planar distance threshold [m] below which terrain level demotes.

    Returns:
        Scalar mean terrain difficulty level across all environments.
    """
    del height_scanner_cfg
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter | None = env.scene.terrain
    if terrain is None:
        return torch.zeros((), device=env.device)
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    move_up = distance > promote_dist
    move_down = (distance < demote_dist) & (~move_up)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def reference_encourage_jump(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_height: float = 0.50,
    max_vel_z: float = 3.2,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reference ``encourage_jump`` reward: upward velocity plus landing height-integral bonus.

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        max_height: Upper clamp on accumulated airborne height above terrain [m].
        max_vel_z: Upper clamp on rewarded upward velocity [m/s].
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Per-environment jump encouragement reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    buf = getattr(env, "_ref_base_air_time", None)
    if buf is None or buf.shape[0] != env.num_envs:
        buf = torch.zeros(env.num_envs, device=env.device)
        env._ref_base_air_time = buf
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None:
        buf[ep_len <= 1] = 0.0
    first_contact = (buf > 0.0) & (~in_flight)
    step_dt = float(getattr(env, "step_dt", 0.01))
    z_rel = asset.data.root_pos_w.torch[:, 2] - _center_ground_height(env, height_scanner_cfg)
    buf += step_dt * torch.clamp(z_rel, min=0.0, max=max_height) * (jump_cmd & in_flight).float()
    rew = torch.clamp(buf - 5.0e-5, min=0.0) * first_contact.float() * 0.15
    vel_z = torch.clamp(asset.data.root_lin_vel_w.torch[:, 2], min=0.0, max=max_vel_z)
    rew = rew + vel_z * 0.15 * jump_cmd.float()
    buf *= in_flight.float()
    return rew


def reference_line_z(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_vel_z: float = 3.2,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    min_height: float | None = None,
    height_scanner_cfg: SceneEntityCfg | None = None,
    allow_grounded_push: bool = False,
) -> torch.Tensor:
    """Reference ``line_z`` reward: upward vertical velocity ``max(0, v_z)`` during commanded flight.

    Args:
        env: Active manager-based RL environment.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        max_vel_z: Upper clamp on rewarded upward velocity [m/s].
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].
        min_height: Optional minimum base height above local ground [m] gating credit.
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.
        allow_grounded_push: Whether to also award ``0.4 * v_z`` during grounded push-off (``v_z > 0.20 m/s``).

    Returns:
        Per-environment airborne upward velocity reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    above_min = _above_min_height(env, min_height, asset_cfg, height_scanner_cfg)
    vel_z = torch.clamp(asset.data.root_lin_vel_w.torch[:, 2], min=0.0, max=max_vel_z)
    flight_mask = (jump_cmd & in_flight & above_min).float()
    if not allow_grounded_push:
        return vel_z * flight_mask
    push_mask = (jump_cmd & (~in_flight) & (vel_z > 0.20)).float()
    return vel_z * (flight_mask + 0.4 * push_mask)


def reference_base_height_flight(
    env: ManagerBasedRLEnv,
    target_height: float,
    exp_scale: float,
    command_name: str,
    min_height: float = 0.18,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reference ``base_height_flight`` L1-exponential apex height reward during commanded flight.

    Args:
        env: Active manager-based RL environment.
        target_height: Desired apex base height above local ground [m].
        exp_scale: Exponential decay rate [1/m] applied to ``|z_rel - target_height|``.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        min_height: Minimum base height above local ground [m] required for flight credit.
        asset_cfg: SceneEntityCfg selecting the robot articulation.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Per-environment flight height reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    z_rel = asset.data.root_pos_w.torch[:, 2] - _center_ground_height(env, height_scanner_cfg)
    reward = torch.exp(-torch.abs(z_rel - target_height) * exp_scale)
    return reward * (jump_cmd & in_flight & (z_rel > min_height)).float()


def reference_leg_tuck_body(
    env: ManagerBasedRLEnv,
    target_l0: float,
    exp_scale: float,
    command_name: str,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    forward_axis_idx: int = 0,
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
    min_height: float | None = None,
    height_scanner_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reference ``leg_tuck`` L1-exponential virtual-leg tucking reward during commanded flight.

    Args:
        env: Active manager-based RL environment.
        target_l0: Desired tucked virtual leg length in flight [m].
        exp_scale: Exponential decay rate [1/m] applied to summed leg-length error.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m].
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        forward_axis_idx: Body-frame forward axis index (0 for +X, 1 for +Y).
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].
        min_height: Optional minimum base height above local ground [m] gating credit.
        height_scanner_cfg: Optional RayCaster config used to measure local ground Z.

    Returns:
        Per-environment airborne leg-tuck reward of shape ``(num_envs,)``.
    """
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    in_flight, _ = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    l0, _ = body_virtual_leg_kinematics(
        env,
        wheel_asset_cfg=wheel_asset_cfg,
        hip_ref_pos_b=hip_ref_pos_b,
        forward_axis_idx=forward_axis_idx,
    )
    leg_tuck_err = torch.sum(torch.abs(l0 - target_l0), dim=-1)
    reward = torch.exp(-leg_tuck_err * exp_scale)
    above_min = _above_min_height(env, min_height, wheel_asset_cfg, height_scanner_cfg)
    return reward * (jump_cmd & in_flight & above_min).float()


def reference_takeoff_extend_body(
    env: ManagerBasedRLEnv,
    target_l0: float,
    exp_scale: float,
    command_name: str,
    hip_ref_pos_b: tuple[tuple[float, float, float], tuple[float, float, float]],
    wheel_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),  # noqa: B008
    forward_axis_idx: int = 0,
    min_vel_z: float = 0.15,
    jump_cmd_threshold: float = JUMP_CMD_THRESHOLD,
    contact_force_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    """Reference ``takeoff_extend`` L1-exponential leg extension reward during grounded push-off.

    Args:
        env: Active manager-based RL environment.
        target_l0: Desired extended virtual leg length during takeoff [m].
        exp_scale: Exponential decay rate [1/m] applied to summed leg-length error.
        command_name: Name of the command term providing ``h^cmd`` in column 2.
        hip_ref_pos_b: Pair of ``(x, y, z)`` hip pivot offsets in base frame [m].
        wheel_asset_cfg: SceneEntityCfg selecting the two wheel rigid bodies.
        sensor_cfg: SceneEntityCfg selecting the wheel bodies on the contact sensor.
        forward_axis_idx: Body-frame forward axis index (0 for +X, 1 for +Y).
        min_vel_z: Minimum upward velocity [m/s] gating takeoff extension credit.
        jump_cmd_threshold: Minimum ``h^cmd`` threshold identifying a jump command [m].
        contact_force_threshold: Normal force threshold for wheel-ground contact [N].

    Returns:
        Per-environment takeoff extension reward of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[wheel_asset_cfg.name]
    jump_cmd = _is_jump_commanded(env, command_name, jump_cmd_threshold)
    _, any_contact = _wheel_contact_state(env, sensor_cfg, contact_force_threshold)
    takeoff_mask = jump_cmd & any_contact & (asset.data.root_lin_vel_w.torch[:, 2] > min_vel_z)
    l0, _ = body_virtual_leg_kinematics(
        env,
        wheel_asset_cfg=wheel_asset_cfg,
        hip_ref_pos_b=hip_ref_pos_b,
        forward_axis_idx=forward_axis_idx,
    )
    l0_err = torch.sum(torch.abs(l0 - target_l0), dim=-1)
    reward = torch.exp(-l0_err * exp_scale)
    return reward * takeoff_mask.float()


def leg_joint_mirror_symmetry_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> torch.Tensor:
    """L2 penalty on joint-space left-right mirror asymmetry for ``model3`` leg drives.

    Assumes ``asset_cfg.joint_ids`` are ordered ``[r_th, r_ll, l_th, l_ll]`` where left
    drive angles mirror right drive angles with opposite signs relative to default pose.

    Args:
        env: Active manager-based RL environment.
        asset_cfg: SceneEntityCfg selecting the 4 leg-drive joints in mirror-pair order.

    Returns:
        Per-environment summed squared mirror-pair deviation of shape ``(num_envs,)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    dq = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    return torch.square(dq[:, 0] + dq[:, 2]) + torch.square(dq[:, 1] + dq[:, 3])

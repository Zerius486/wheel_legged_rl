# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Asset configuration and gas-spring actuator for the model3 closed-chain wheel-legged robot."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

MODEL3_NAME: str = "model3"
MODEL3_ASSET_DIR: Path = Path(__file__).resolve().parent / "model3"
MODEL3_PARAMS_PATH: Path = MODEL3_ASSET_DIR / "parameters.json"

with MODEL3_PARAMS_PATH.open("r", encoding="utf-8") as _f:
    _MODEL3_PARAMS: dict = json.load(_f)

MODEL3_USD_PATH: Path = MODEL3_ASSET_DIR / str(_MODEL3_PARAMS["usd_path"])
MODEL3_PHYSICS_DT: float = float(_MODEL3_PARAMS["physics_dt_s"])
MODEL3_CONTROL_DECIMATION: int = int(_MODEL3_PARAMS["control_decimation"])
MODEL3_TOTAL_MASS_KG: float = float(_MODEL3_PARAMS["mass"]["total_kg"])

MODEL3_INITIAL_ROOT_HEIGHT_M: float = float(_MODEL3_PARAMS["initial_root_height_m"])
# Isaac Lab 3.0 InitialStateCfg.rot uses (x, y, z, w) quaternion order.
MODEL3_INITIAL_ROOT_QUAT_XYZW: tuple[float, float, float, float] = tuple(
    float(v) for v in _MODEL3_PARAMS["initial_root_quat_xyzw"]
)  # type: ignore[assignment]
MODEL3_INITIAL_JOINT_POSITIONS: dict[str, float] = {
    str(name): float(val) for name, val in _MODEL3_PARAMS["initial_joint_positions"].items()
}

_ACTIVE_JOINTS: list[dict] = list(_MODEL3_PARAMS["active_joints"])
_SPRING_JOINTS: list[dict] = list(_MODEL3_PARAMS["spring_joints"])
_SPRING_DEFAULT: dict = _SPRING_JOINTS[0]

MODEL3_LEG_DRIVE_JOINT_NAMES: tuple[str, ...] = tuple(str(item["name"]) for item in _ACTIVE_JOINTS[:4])
MODEL3_WHEEL_JOINT_NAMES: tuple[str, ...] = tuple(str(item["name"]) for item in _ACTIVE_JOINTS[4:6])
MODEL3_SPRING_JOINT_NAMES: tuple[str, ...] = tuple(str(item["name"]) for item in _SPRING_JOINTS)
MODEL3_PASSIVE_KNEE_JOINT_NAMES: tuple[str, ...] = (
    "joint_right_thleg",
    "joint_right_llleg_thleg",
    "joint_left_thleg_body",
    "joint_left_llleg_thleg",
)

MODEL3_WHEEL_BODY_NAMES: tuple[str, ...] = ("right_wheel_link", "left_wheel_link")
MODEL3_UNDESIRED_CONTACT_BODY_NAMES: tuple[str, ...] = (
    "base_link",
    ".*_thleg_link",
    ".*_llleg_link",
    ".*_llleg1_link",
    ".*_llleg2_link",
    ".*_llleg4_link",
)
# Right and left hip pivot offsets in base_link frame from robot.usda.
MODEL3_HIP_REF_POS_B: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-0.0050484, -0.1815, 0.10236),
    (-0.0050484, 0.1815, 0.10236),
)

MODEL3_LEG_EFFORT_LIMIT: float = float(_ACTIVE_JOINTS[0]["effort_Nm"])
MODEL3_LEG_PEAK_EFFORT_LIMIT: float = float(_ACTIVE_JOINTS[0]["peak_effort_Nm"])
MODEL3_LEG_VELOCITY_LIMIT: float = float(_ACTIVE_JOINTS[0]["velocity_rad_s"])
MODEL3_LEG_STIFFNESS: float = 40.0
MODEL3_LEG_DAMPING: float = 2.0

MODEL3_WHEEL_EFFORT_LIMIT: float = float(_ACTIVE_JOINTS[4]["effort_Nm"])
MODEL3_WHEEL_PEAK_EFFORT_LIMIT: float = float(_ACTIVE_JOINTS[4]["peak_effort_Nm"])
MODEL3_WHEEL_VELOCITY_LIMIT: float = float(_ACTIVE_JOINTS[4]["velocity_rad_s"])
MODEL3_WHEEL_DAMPING: float = 0.5
MODEL3_WHEEL_RADIUS_M: float = 0.06

MODEL3_GAIN_RANDOMIZATION_RANGE: tuple[float, float] = (0.8, 1.2)
MODEL3_BASE_HEIGHT_MIN: float = 0.12
MODEL3_BASE_HEIGHT_MAX: float = 0.22
MODEL3_BASE_HEIGHT_DEFAULT: float = 0.165


class GasSpringActuator(ActuatorBase):
    """Explicit prismatic gas-spring actuator applying Hooke's law along spring joints."""

    cfg: GasSpringActuatorCfg
    is_implicit_model: ClassVar[bool] = False

    def __init__(
        self,
        cfg: GasSpringActuatorCfg,
        joint_names: list[str],
        joint_ids: slice | torch.Tensor,
        num_envs: int,
        device: str,
        stiffness: torch.Tensor | float = 0.0,
        damping: torch.Tensor | float = 0.0,
        actuator_effort_limit: torch.Tensor | float | None = None,
        actuator_velocity_limit: torch.Tensor | float | None = None,
        effort_limit: torch.Tensor | float | None = None,
        velocity_limit: torch.Tensor | float | None = None,
    ) -> None:
        """Initialize the explicit gas-spring actuator matching ``ActuatorCollection`` signature."""
        del stiffness, damping
        super().__init__(
            cfg=cfg,
            joint_names=joint_names,
            joint_ids=joint_ids,
            num_envs=num_envs,
            device=device,
            actuator_effort_limit=actuator_effort_limit,
            actuator_velocity_limit=actuator_velocity_limit,
            effort_limit=effort_limit,
            velocity_limit=velocity_limit,
        )
        self._preload_scale = torch.ones((num_envs, self.num_joints), device=self._device)
        self._stiffness_scale = torch.ones((num_envs, self.num_joints), device=self._device)
        self._damping_scale = torch.ones((num_envs, self.num_joints), device=self._device)
        self.reset(slice(None))

    def reset(self, env_ids: Sequence[int] | slice | None) -> None:
        """Resample per-environment, per-spring gas-spring parameters on reset."""
        idx: Sequence[int] | slice = slice(None) if env_ids is None else env_ids
        n = self._num_envs if isinstance(idx, slice) else len(idx)
        if n == 0:
            return
        for tensor, (lo, hi) in (
            (self._preload_scale, self.cfg.preload_scale_range),
            (self._stiffness_scale, self.cfg.stiffness_scale_range),
            (self._damping_scale, self.cfg.damping_scale_range),
        ):
            if lo == hi:
                tensor[idx] = float(lo)
            elif isinstance(idx, slice):
                tensor[idx].uniform_(float(lo), float(hi))
            else:
                tensor[idx] = torch.empty((n, self.num_joints), device=self._device).uniform_(float(lo), float(hi))

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:
        """Compute passive spring effort from current prismatic position and velocity.

        Matches the Hooke's-law specification in ``docs/model3_asset.md`` and
        ``parameters.json``.

        Args:
            control_action: Incoming joint action container for this actuator group.
            joint_pos: Current spring joint positions [m], shape ``(num_envs, num_joints)``.
            joint_vel: Current spring joint velocities [m/s], shape ``(num_envs, num_joints)``.

        Returns:
            Updated ``ArticulationActions`` carrying passive ``joint_efforts``.
        """
        if not self.cfg.enabled:
            self.computed_effort = torch.zeros_like(joint_pos)
        else:
            ext = float(self.cfg.extension_sign)
            compression = torch.clamp(
                ext * (float(self.cfg.q_at_full_extension) - joint_pos),
                min=0.0,
                max=float(self.cfg.stroke),
            )
            force = torch.clamp(
                float(self.cfg.preload) * self._preload_scale
                + float(self.cfg.spring_stiffness) * self._stiffness_scale * compression
                - float(self.cfg.spring_damping) * self._damping_scale * ext * joint_vel,
                min=0.0,
                max=float(self.cfg.max_force),
            )
            self.computed_effort = ext * force

        self.applied_effort = self._clip_effort(self.computed_effort)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class GasSpringActuatorCfg(ActuatorBaseCfg):
    """Configuration for :class:`GasSpringActuator`."""

    class_type: type = GasSpringActuator

    stiffness: dict[str, float] | float | None = 0.0
    damping: dict[str, float] | float | None = 0.0
    extension_sign: float = float(_SPRING_DEFAULT["extension_sign"])
    q_at_full_extension: float = float(_SPRING_DEFAULT["q_at_full_extension_m"])
    stroke: float = float(_SPRING_DEFAULT["stroke_m"])
    preload: float = float(_SPRING_DEFAULT["preload_N"])
    spring_stiffness: float = float(_SPRING_DEFAULT["stiffness_N_m"])
    spring_damping: float = float(_SPRING_DEFAULT["damping_N_s_m"])
    max_force: float = float(_SPRING_DEFAULT["max_force_N"])
    enabled: bool = bool(_SPRING_DEFAULT["enabled"])
    preload_scale_range: tuple[float, float] = (1.0, 1.0)
    stiffness_scale_range: tuple[float, float] = (1.0, 1.0)
    damping_scale_range: tuple[float, float] = (1.0, 1.0)


MODEL3_CFG: ArticulationCfg = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(MODEL3_USD_PATH),
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, MODEL3_INITIAL_ROOT_HEIGHT_M),
        rot=MODEL3_INITIAL_ROOT_QUAT_XYZW,
        joint_pos=dict(MODEL3_INITIAL_JOINT_POSITIONS),
        joint_vel={".*": 0.0},
    ),
    actuators={
        "leg_drives": ImplicitActuatorCfg(
            joint_names_expr=list(MODEL3_LEG_DRIVE_JOINT_NAMES),
            effort_limit_sim=MODEL3_LEG_EFFORT_LIMIT,
            velocity_limit_sim=MODEL3_LEG_VELOCITY_LIMIT,
            stiffness=MODEL3_LEG_STIFFNESS,
            damping=MODEL3_LEG_DAMPING,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=list(MODEL3_WHEEL_JOINT_NAMES),
            effort_limit_sim=MODEL3_WHEEL_EFFORT_LIMIT,
            velocity_limit_sim=MODEL3_WHEEL_VELOCITY_LIMIT,
            stiffness=0.0,
            damping=MODEL3_WHEEL_DAMPING,
        ),
        "springs": GasSpringActuatorCfg(
            joint_names_expr=list(MODEL3_SPRING_JOINT_NAMES),
            actuator_effort_limit=200.0,
            joint_effort_limit=200.0,
            joint_velocity_limit=10.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)

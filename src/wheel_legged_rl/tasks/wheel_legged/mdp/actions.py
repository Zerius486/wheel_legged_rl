# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Delayed joint action terms simulating control-bus and actuator latency."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg, JointVelocityActionCfg
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer


class _ActionDelayMixin:
    """Shared per-episode random integer control-step delay buffer for action terms."""

    def _init_delay(self) -> None:
        self._delay_buffer = DelayBuffer(
            history_length=int(self.cfg.max_delay),
            batch_size=self.num_envs,
            device=self.device,
        )
        self._sample_delay(None)

    def _sample_delay(self, env_ids: Sequence[int] | None) -> None:
        if self.cfg.max_delay <= 0:
            return
        idx = slice(None) if env_ids is None else env_ids
        n = self.num_envs if isinstance(idx, slice) else len(idx)
        if n == 0:
            return
        self._delay_buffer.reset(env_ids)
        lags = torch.randint(
            int(self.cfg.min_delay),
            int(self.cfg.max_delay) + 1,
            (n,),
            dtype=torch.int,
            device=self.device,
        )
        self._delay_buffer.set_time_lag(lags, env_ids)

    def _apply_delay(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.cfg.max_delay <= 0:
            return tensor
        return self._delay_buffer.compute(tensor)


def _make_delayed_joint_position_action(cfg: DelayedJointPositionActionCfg, env: Any) -> Any:
    """Lazily instantiate ``DelayedJointPositionAction`` after ``SimulationApp`` starts."""
    from isaaclab.envs.mdp.actions import JointPositionAction

    class DelayedJointPositionAction(_ActionDelayMixin, JointPositionAction):
        """Joint position action with randomized per-episode control-step latency."""

        cfg: DelayedJointPositionActionCfg

        def __init__(self, term_cfg: DelayedJointPositionActionCfg, env_ref: Any) -> None:
            super().__init__(term_cfg, env_ref)
            self._init_delay()

        def process_actions(self, actions: torch.Tensor) -> None:
            super().process_actions(actions)
            self._processed_actions = self._apply_delay(self._processed_actions)

        def reset(self, env_ids: Sequence[int] | None = None) -> None:
            super().reset(env_ids)
            self._sample_delay(env_ids)

    return DelayedJointPositionAction(cfg, env)


def _make_delayed_joint_velocity_action(cfg: DelayedJointVelocityActionCfg, env: Any) -> Any:
    """Lazily instantiate ``DelayedJointVelocityAction`` after ``SimulationApp`` starts."""
    from isaaclab.envs.mdp.actions import JointVelocityAction

    class DelayedJointVelocityAction(_ActionDelayMixin, JointVelocityAction):
        """Joint velocity action with randomized per-episode control-step latency."""

        cfg: DelayedJointVelocityActionCfg

        def __init__(self, term_cfg: DelayedJointVelocityActionCfg, env_ref: Any) -> None:
            super().__init__(term_cfg, env_ref)
            self._init_delay()

        def process_actions(self, actions: torch.Tensor) -> None:
            super().process_actions(actions)
            self._processed_actions = self._apply_delay(self._processed_actions)

        def reset(self, env_ids: Sequence[int] | None = None) -> None:
            super().reset(env_ids)
            self._sample_delay(env_ids)

    return DelayedJointVelocityAction(cfg, env)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for delayed joint position actions."""

    class_type: Callable[..., Any] = _make_delayed_joint_position_action

    min_delay: int = 0
    """Minimum control-step delay applied to processed actions."""

    max_delay: int = 0
    """Maximum control-step delay applied to processed actions."""


@configclass
class DelayedJointVelocityActionCfg(JointVelocityActionCfg):
    """Configuration for delayed joint velocity actions."""

    class_type: Callable[..., Any] = _make_delayed_joint_velocity_action

    min_delay: int = 0
    """Minimum control-step delay applied to processed actions."""

    max_delay: int = 0
    """Maximum control-step delay applied to processed actions."""

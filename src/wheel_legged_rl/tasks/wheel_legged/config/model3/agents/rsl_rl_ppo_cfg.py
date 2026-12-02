# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO runner configuration for the model3 environment."""

from isaaclab.utils import configclass

from wheel_legged_rl.models import RslRlEncoderPpoAlgorithmCfg
from wheel_legged_rl.tasks.wheel_legged.config.test_model.agents.rsl_rl_ppo_cfg import (
    WheelLeggedJumpPPORunnerCfg,
    WheelLeggedPPORunnerCfg,
)


@configclass
class Model3PPORunnerCfg(WheelLeggedPPORunnerCfg):
    """Asymmetric actor-critic PPO runner configuration for ``model3``."""

    max_iterations = 2000
    experiment_name = "model3"


@configclass
class Model3JumpPPORunnerCfg(WheelLeggedJumpPPORunnerCfg):
    """Asymmetric actor-critic PPO runner configuration for ``model3`` jumping."""

    max_iterations = 2000
    experiment_name = "model3_jump"
    algorithm = RslRlEncoderPpoAlgorithmCfg(
        value_loss_coef=1.0,
        vel_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Model3RoughPPORunnerCfg(Model3JumpPPORunnerCfg):
    """Asymmetric actor-critic PPO runner configuration for ``model3`` rough-terrain fine-tuning."""

    max_iterations = 1000
    experiment_name = "model3_rough"


@configclass
class Model3FusionPPORunnerCfg(Model3JumpPPORunnerCfg):
    """Asymmetric actor-critic PPO runner configuration for ``model3`` fusion fine-tuning."""

    max_iterations = 800
    experiment_name = "model3_fusion"


@configclass
class Model3Sim2RealPPORunnerCfg(Model3JumpPPORunnerCfg):
    """Asymmetric actor-critic PPO runner configuration for ``model3`` Sim2Real fine-tuning."""

    max_iterations = 1000
    experiment_name = "model3_sim2real"

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gymnasium registration for the model3 closed-chain wheel-legged locomotion task."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="WheelLeggedRl-Wheel-Legged-Model3-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Model3EnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Model3PPORunnerCfg",
    },
)

gym.register(
    id="WheelLeggedRl-Wheel-Legged-Model3-Jump-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:Model3JumpEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Model3JumpPPORunnerCfg",
    },
)

gym.register(
    id="WheelLeggedRl-Wheel-Legged-Model3-Rough-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:Model3RoughEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Model3RoughPPORunnerCfg",
    },
)

gym.register(
    id="WheelLeggedRl-Wheel-Legged-Model3-Fusion-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.fusion_env_cfg:Model3FusionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Model3FusionPPORunnerCfg",
    },
)

gym.register(
    id="WheelLeggedRl-Wheel-Legged-Model3-Sim2Real-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.fusion_env_cfg:Model3Sim2RealEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Model3Sim2RealPPORunnerCfg",
    },
)

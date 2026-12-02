# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the registered tasks and asset paths."""

import math

import gymnasium as gym
import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.types import ArticulationActions
from isaaclab_physx.physics import PhysxCfg

import wheel_legged_rl.tasks  # noqa: F401
from wheel_legged_rl.assets import (
    GAIN_RANDOMIZATION_RANGE,
    HIP_DAMPING,
    HIP_EFFORT_LIMIT,
    HIP_JOINT_NAMES,
    HIP_PEAK_EFFORT_LIMIT,
    HIP_STIFFNESS,
    HIP_VELOCITY_LIMIT,
    MODEL3_BASE_HEIGHT_MAX,
    MODEL3_BASE_HEIGHT_MIN,
    MODEL3_CFG,
    MODEL3_CONTROL_DECIMATION,
    MODEL3_HIP_REF_POS_B,
    MODEL3_INITIAL_JOINT_POSITIONS,
    MODEL3_INITIAL_ROOT_HEIGHT_M,
    MODEL3_INITIAL_ROOT_QUAT_XYZW,
    MODEL3_LEG_DRIVE_JOINT_NAMES,
    MODEL3_LEG_PEAK_EFFORT_LIMIT,
    MODEL3_NAME,
    MODEL3_PARAMS_PATH,
    MODEL3_PASSIVE_KNEE_JOINT_NAMES,
    MODEL3_PHYSICS_DT,
    MODEL3_SPRING_JOINT_NAMES,
    MODEL3_USD_PATH,
    MODEL3_WHEEL_BODY_NAMES,
    MODEL3_WHEEL_JOINT_NAMES,
    MODEL_NAME,
    TEST_MODEL_CFG,
    TEST_MODEL_USD_PATH,
    WHEEL_DAMPING,
    WHEEL_EFFORT_LIMIT,
    WHEEL_GEAR_RATIO,
    WHEEL_JOINT_NAMES,
    WHEEL_MOTOR_CONT_TORQUE,
    WHEEL_MOTOR_NO_LOAD_RPM,
    WHEEL_VELOCITY_LIMIT,
    GasSpringActuator,
    GasSpringActuatorCfg,
)
from wheel_legged_rl.models import CRITIC_OBS_DIM
from wheel_legged_rl.tasks.wheel_legged import mdp
from wheel_legged_rl.tasks.wheel_legged.config.model3.agents.rsl_rl_ppo_cfg import (
    Model3FusionPPORunnerCfg,
    Model3JumpPPORunnerCfg,
    Model3PPORunnerCfg,
    Model3RoughPPORunnerCfg,
    Model3Sim2RealPPORunnerCfg,
)
from wheel_legged_rl.tasks.wheel_legged.config.model3.env_cfg import Model3EnvCfg
from wheel_legged_rl.tasks.wheel_legged.config.model3.fusion_env_cfg import (
    Model3FusionEnvCfg,
    Model3Sim2RealEnvCfg,
)
from wheel_legged_rl.tasks.wheel_legged.config.model3.jump_env_cfg import (
    MODEL3_JUMP_CMD_THRESHOLD,
    MODEL3_JUMP_HEIGHT_CMD,
    Model3JumpEnvCfg,
)
from wheel_legged_rl.tasks.wheel_legged.config.model3.rough_env_cfg import Model3RoughEnvCfg
from wheel_legged_rl.tasks.wheel_legged.config.test_model.agents.rsl_rl_ppo_cfg import (
    WheelLeggedJumpPPORunnerCfg,
    WheelLeggedPPORunnerCfg,
)
from wheel_legged_rl.tasks.wheel_legged.config.test_model.env_cfg import WheelLeggedEnvCfg
from wheel_legged_rl.tasks.wheel_legged.config.test_model.jump_env_cfg import WheelLeggedJumpEnvCfg


def test_task_registrations() -> None:
    """Verify that registered tasks expose valid environment and agent entry points."""
    assert MODEL_NAME == "test-model v1.0"
    assert TEST_MODEL_USD_PATH.is_file()

    expected = {
        "WheelLeggedRl-Wheel-Legged-TestModel-v1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wheel_legged_rl.tasks.wheel_legged.config.test_model.env_cfg:WheelLeggedEnvCfg",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.test_model.agents.rsl_rl_ppo_cfg:WheelLeggedPPORunnerCfg"
            ),
        },
        "WheelLeggedRl-Wheel-Legged-TestModel-Jump-v1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.test_model.jump_env_cfg:WheelLeggedJumpEnvCfg"
            ),
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.test_model.agents.rsl_rl_ppo_cfg:WheelLeggedJumpPPORunnerCfg"
            ),
        },
        "WheelLeggedRl-Wheel-Legged-Model3-v1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wheel_legged_rl.tasks.wheel_legged.config.model3.env_cfg:Model3EnvCfg",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.model3.agents.rsl_rl_ppo_cfg:Model3PPORunnerCfg"
            ),
        },
        "WheelLeggedRl-Wheel-Legged-Model3-Jump-v1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wheel_legged_rl.tasks.wheel_legged.config.model3.jump_env_cfg:Model3JumpEnvCfg",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.model3.agents.rsl_rl_ppo_cfg:Model3JumpPPORunnerCfg"
            ),
        },
        "WheelLeggedRl-Wheel-Legged-Model3-Rough-v1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wheel_legged_rl.tasks.wheel_legged.config.model3.rough_env_cfg:Model3RoughEnvCfg",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.model3.agents.rsl_rl_ppo_cfg:Model3RoughPPORunnerCfg"
            ),
        },
        "WheelLeggedRl-Wheel-Legged-Model3-Fusion-v1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wheel_legged_rl.tasks.wheel_legged.config.model3.fusion_env_cfg:Model3FusionEnvCfg",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.model3.agents.rsl_rl_ppo_cfg:Model3FusionPPORunnerCfg"
            ),
        },
        "WheelLeggedRl-Wheel-Legged-Model3-Sim2Real-v1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.model3.fusion_env_cfg:Model3Sim2RealEnvCfg"
            ),
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": (
                "wheel_legged_rl.tasks.wheel_legged.config.model3.agents.rsl_rl_ppo_cfg:Model3Sim2RealPPORunnerCfg"
            ),
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        assert spec.kwargs["default_agent"] == expected_values["default_agent"]
        assert spec.kwargs["rsl_rl_cfg_entry_point"] == expected_values["rsl_rl_cfg_entry_point"]


def test_actuator_specs_and_gain_randomization_cfg() -> None:
    """Verify actuator torque/speed limits, baseline gains, and kp/kd domain randomization terms."""
    assert math.isclose(WHEEL_GEAR_RATIO, 268.0 / 17.0, rel_tol=1e-9)
    assert math.isclose(WHEEL_EFFORT_LIMIT, 0.16 * (268.0 / 17.0), rel_tol=1e-9)
    assert math.isclose(WHEEL_VELOCITY_LIMIT, (9400.0 * 2.0 * math.pi / 60.0) / (268.0 / 17.0), rel_tol=1e-9)
    assert WHEEL_MOTOR_CONT_TORQUE == 0.16
    assert WHEEL_MOTOR_NO_LOAD_RPM == 9400.0

    hip_cfg = TEST_MODEL_CFG.actuators["hips"]
    assert hip_cfg.effort_limit_sim == HIP_EFFORT_LIMIT == 20.0
    assert math.isclose(hip_cfg.velocity_limit_sim, HIP_VELOCITY_LIMIT, rel_tol=1e-9)
    assert hip_cfg.stiffness == HIP_STIFFNESS == 30.0
    assert hip_cfg.damping == HIP_DAMPING == 1.0

    wheel_cfg = TEST_MODEL_CFG.actuators["wheels"]
    assert math.isclose(wheel_cfg.effort_limit_sim, WHEEL_EFFORT_LIMIT, rel_tol=1e-9)
    assert math.isclose(wheel_cfg.velocity_limit_sim, WHEEL_VELOCITY_LIMIT, rel_tol=1e-9)
    assert wheel_cfg.stiffness == 0.0
    assert wheel_cfg.damping == WHEEL_DAMPING == 0.5

    env_cfg = WheelLeggedEnvCfg()
    hip_event = env_cfg.events.randomize_hip_gains
    assert hip_event.mode == "reset"
    assert hip_event.params["asset_cfg"].joint_names == list(HIP_JOINT_NAMES)
    assert hip_event.params["stiffness_distribution_params"] == GAIN_RANDOMIZATION_RANGE
    assert hip_event.params["damping_distribution_params"] == GAIN_RANDOMIZATION_RANGE
    assert hip_event.params["operation"] == "scale"
    assert hip_event.params["distribution"] == "uniform"

    wheel_event = env_cfg.events.randomize_wheel_gains
    assert wheel_event.mode == "reset"
    assert wheel_event.params["asset_cfg"].joint_names == list(WHEEL_JOINT_NAMES)
    assert "stiffness_distribution_params" not in wheel_event.params
    assert wheel_event.params["damping_distribution_params"] == GAIN_RANDOMIZATION_RANGE
    assert wheel_event.params["operation"] == "scale"
    assert wheel_event.params["distribution"] == "uniform"


def test_walking_training_cfg_regularization_and_supervision() -> None:
    """Verify regularization rewards, sensor noise, push perturbations, and training scale settings."""
    env_cfg = WheelLeggedEnvCfg()
    assert env_cfg.scene.num_envs == 4096
    assert env_cfg.episode_length_s == 20.0

    # Proprioceptive sensor corruption enabled with component-wise uniform noise
    assert env_cfg.observations.policy.enable_corruption is True
    assert isinstance(env_cfg.observations.policy.proprio.noise, mdp.ProprioUniformNoiseCfg)

    # Push perturbation interval event
    push_event = env_cfg.events.push_robot
    assert push_event.mode == "interval"
    assert push_event.interval_range_s == (5.0, 10.0)
    assert push_event.params["velocity_range"] == {"x": (-0.5, 0.5), "y": (-0.3, 0.3)}

    # Tracking + regularization rewards
    rewards = env_cfg.rewards
    assert rewards.flat_orientation.weight == -5.0
    assert rewards.lin_vel_z.weight == -0.5
    assert rewards.ang_vel_xy.weight == -0.05
    assert rewards.leg_symmetry.weight == -1.0
    assert rewards.hip_coordination.weight == -0.5
    assert rewards.joint_torques.weight == -1.0e-4
    assert rewards.joint_acc.weight == -2.5e-7
    assert rewards.dof_pos_limits.weight == -2.0
    assert rewards.action_rate.weight == -0.01

    # PPO runner & encoder velocity supervision settings
    runner_cfg = WheelLeggedPPORunnerCfg()
    assert runner_cfg.max_iterations == 3000
    assert runner_cfg.save_interval == 100
    assert runner_cfg.algorithm.class_name == "wheel_legged_rl.models:EncoderPPO"
    assert runner_cfg.algorithm.vel_loss_coef == 1.0


def test_parallel_5bar_leg_kinematics() -> None:
    """Verify parallel 5-bar forward kinematics matches robot.usda zero pose, limits, and mirror signs."""
    l0_zero, theta0_zero = mdp.leg_kinematics(torch.zeros(1, 4))
    assert math.isclose(l0_zero[0, 0].item(), mdp.L0_DEFAULT, abs_tol=1e-3)
    assert math.isclose(l0_zero[0, 1].item(), mdp.L0_DEFAULT, abs_tol=1e-3)
    assert abs(theta0_zero[0, 0].item()) < 0.01
    assert abs(theta0_zero[0, 1].item()) < 0.01

    # Symmetric crouch with left/right mirror signs (+0.15, -0.15 vs -0.15, +0.15)
    q_crouch = torch.tensor([[0.15, -0.15, -0.15, 0.15]])
    l0_crouch = mdp.leg_length(q_crouch)
    assert math.isclose(l0_crouch[0, 0].item(), l0_crouch[0, 1].item(), rel_tol=1e-6)
    assert l0_crouch[0, 0].item() < mdp.L0_DEFAULT

    # Check stroke extrema
    delta_min = 0.3469
    delta_max = -0.4756
    q_extremes = torch.tensor(
        [
            [delta_min, -delta_min, -delta_min, delta_min],
            [delta_max, -delta_max, -delta_max, delta_max],
        ]
    )
    l0_ext = mdp.leg_length(q_extremes)
    assert math.isclose(l0_ext[0, 0].item(), mdp.L0_MIN, abs_tol=1e-3)
    assert math.isclose(l0_ext[1, 0].item(), mdp.L0_MAX, abs_tol=1e-3)


def test_jump_task_config_and_runner() -> None:
    """Verify jump task configuration, peak hip specs, terminations, and 2000-iteration runner."""
    env_cfg = WheelLeggedJumpEnvCfg()
    assert env_cfg.scene.num_envs == 4096
    assert env_cfg.scene.robot.spawn.activate_contact_sensors is True
    assert env_cfg.scene.robot.actuators["hips"].effort_limit_sim == HIP_PEAK_EFFORT_LIMIT == 40.0
    assert env_cfg.scene.robot.actuators["hips"].stiffness == 60.0
    assert env_cfg.scene.robot.actuators["hips"].damping == 1.5
    assert env_cfg.actions.hip_pos.scale == 0.5
    assert env_cfg.scene.contact_forces.prim_path == "{ENV_REGEX_NS}/Robot/.*"
    assert env_cfg.scene.contact_forces.track_air_time is True

    cmd_cfg = env_cfg.commands.base_command
    assert isinstance(cmd_cfg, mdp.WheelLeggedJumpCommandCfg)
    assert cmd_cfg.jump_height_cmd > mdp.JUMP_CMD_THRESHOLD > mdp.L0_MAX

    rewards = env_cfg.rewards
    assert rewards.lin_vel_z.weight == -1.5
    assert rewards.jump_upward_vel.weight == 2.5
    assert rewards.jump_takeoff_extension.weight == 1.0
    assert rewards.jump_flight.weight == 2.0
    assert rewards.uncommanded_flight.weight == -4.0
    assert rewards.jump_air_time.weight == 4.0
    assert rewards.jump_flight_height.weight == 6.0
    assert rewards.jump_leg_tuck.weight == 2.5
    assert rewards.undesired_contacts.weight == -2.0
    assert env_cfg.terminations.low_base_height.params["minimum_height"] == 0.18
    assert env_cfg.terminations.illegal_contact.params["threshold"] == 1.0

    runner_cfg = WheelLeggedJumpPPORunnerCfg()
    assert runner_cfg.num_steps_per_env == 48
    assert runner_cfg.max_iterations == 2000
    assert runner_cfg.experiment_name == "test_model_v1_0_jump"
    assert runner_cfg.algorithm.vel_loss_coef == 1.0
    assert runner_cfg.algorithm.entropy_coef == 0.01


def test_jump_command_and_reward_gating() -> None:
    """Verify jump pulse timing and stance/takeoff/flight reward gating."""

    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    class _FakeRobot:
        def __init__(self, num_envs: int) -> None:
            self.data = type("Data", (), {})()
            self.data.root_lin_vel_b = _TensorBox(torch.zeros(num_envs, 3))
            self.data.root_ang_vel_b = _TensorBox(torch.zeros(num_envs, 3))
            self.data.root_lin_vel_w = _TensorBox(torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]]))
            self.data.root_pos_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.58]]))
            self.data.joint_pos = _TensorBox(
                torch.tensor(
                    [
                        [-0.35, 0.35, 0.35, -0.35],
                        [0.25, -0.25, -0.25, 0.25],
                    ]
                )
            )

    class _FakeContactSensor:
        def __init__(self, forces: torch.Tensor, air_time: torch.Tensor) -> None:
            self.data = type("SensorData", (), {})()
            self.data.net_normal_forces_w_history = _TensorBox(forces)
            self.data.current_air_time = _TensorBox(air_time)

    class _FakeScene(dict):
        def __init__(self, robot: _FakeRobot, contact_sensor: _FakeContactSensor) -> None:
            super().__init__(robot=robot)
            self.sensors = {"contact_forces": contact_sensor}

    class _FakeEnv:
        def __init__(
            self,
            num_envs: int,
            commands: torch.Tensor,
            forces: torch.Tensor,
            air_time: torch.Tensor,
        ) -> None:
            self.num_envs = num_envs
            self.device = "cpu"
            self.robot = _FakeRobot(num_envs)
            self.contact_sensor = _FakeContactSensor(forces, air_time)
            self.scene = _FakeScene(self.robot, self.contact_sensor)
            self.command_manager = type(
                "CmdMgr",
                (),
                {"get_command": staticmethod(lambda _name: commands)},
            )()

    # Env 0: stance (h_cmd=0.30, wheel contact force > 1N); Env 1: jump airborne (h_cmd=0.55, zero force).
    cmds = torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.55]])
    forces = torch.zeros(2, 3, 2, 3)
    forces[0, :, :, 2] = 90.0
    air_time = torch.tensor([[0.0, 0.0], [0.25, 0.30]])
    fake_env = _FakeEnv(num_envs=2, commands=cmds, forces=forces, air_time=air_time)

    from isaaclab.managers import SceneEntityCfg

    hip_cfg = SceneEntityCfg("robot")
    hip_cfg.joint_ids = [0, 1, 2, 3]
    wheel_cfg = SceneEntityCfg("contact_forces")
    wheel_cfg.body_ids = [0, 1]

    assert torch.allclose(mdp.jump_flight(fake_env, "base_command", wheel_cfg), torch.tensor([0.0, 1.0]))
    assert torch.allclose(mdp.uncommanded_flight(fake_env, "base_command", wheel_cfg), torch.tensor([0.0, 0.0]))
    cmds.copy_(torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.30]]))
    assert torch.allclose(mdp.uncommanded_flight(fake_env, "base_command", wheel_cfg), torch.tensor([0.0, 1.0]))
    cmds.copy_(torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.55]]))
    assert torch.allclose(
        mdp.jump_air_time(fake_env, "base_command", max_air_time=0.5, sensor_cfg=wheel_cfg),
        torch.tensor([0.0, 0.25]),
    )
    assert mdp.lin_vel_z_stance_l2(fake_env, "base_command", hip_cfg, wheel_cfg).tolist() == [2.25, 0.0]
    assert mdp.track_leg_length_stance(fake_env, 0.05, "base_command", hip_cfg, wheel_cfg)[1].item() == 0.0
    assert mdp.jump_upward_vel(fake_env, "base_command", asset_cfg=hip_cfg).tolist() == [0.0, 1.5]
    assert math.isclose(
        mdp.jump_flight_height(fake_env, 0.58, 0.15, "base_command", 0.35, hip_cfg, wheel_cfg)[1].item(),
        1.0,
        rel_tol=1e-6,
    )
    assert mdp.jump_leg_tuck(fake_env, 0.20, 0.06, "base_command", hip_cfg, wheel_cfg)[0].item() == 0.0
    assert mdp.jump_leg_tuck(fake_env, 0.20, 0.06, "base_command", hip_cfg, wheel_cfg)[1].item() > 0.5

    # Test WheelLeggedJumpCommand single-jump landing latch and cooldown.
    cmd_cfg = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        jump_probability=1.0,
        jump_duration_s=0.5,
        cooldown_s=1.0,
        jump_height_cmd=0.55,
    )
    cmd_term = mdp.WheelLeggedJumpCommand(cmd_cfg, fake_env)
    cmd_term.reset()
    assert not torch.any(cmd_term.is_jump_active)
    assert torch.all(cmd_term.command[:, 2] < mdp.JUMP_CMD_THRESHOLD)

    cmd_term._resample([0, 1])
    cmd_term._update_command()
    assert torch.all(cmd_term.is_jump_active)
    assert torch.allclose(cmd_term.command[:, 2], torch.full((2,), 0.55))

    # Env 1 is airborne -> records flight; Env 0 remains grounded -> stays active.
    cmd_term.compute(dt=0.05)
    assert cmd_term.has_entered_flight.tolist() == [False, True]
    assert cmd_term.is_jump_active.tolist() == [True, True]

    # Env 1 touches down -> immediately clears jump pulse and enters cooldown.
    forces[1, :, :, 2] = 90.0
    cmd_term.compute(dt=0.05)
    assert cmd_term.is_jump_active.tolist() == [True, False]
    assert cmd_term.command[1, 2].item() < mdp.JUMP_CMD_THRESHOLD
    assert cmd_term.cooldown_left[1].item() > 0.9

    # Resampling Env 1 during cooldown does not trigger another jump.
    cmd_term._resample([1])
    cmd_term._update_command()
    assert cmd_term.is_jump_active[1].item() is False

    # Timeout expires remaining active Env 0 pulse.
    cmd_term.compute(dt=0.6)
    assert not torch.any(cmd_term.is_jump_active)
    assert torch.all(cmd_term.command[:, 2] < mdp.JUMP_CMD_THRESHOLD)


def test_model3_asset_and_env_config() -> None:
    """Verify model3 asset specs, 22-joint initial state, PhysX backend, and PPO runner cfg."""
    import json

    params = json.loads(MODEL3_PARAMS_PATH.read_text(encoding="utf-8"))
    assert MODEL3_NAME == "model3"
    assert MODEL3_USD_PATH.is_file()
    assert len(MODEL3_INITIAL_JOINT_POSITIONS) == 22
    assert len(MODEL3_LEG_DRIVE_JOINT_NAMES) == 4
    assert len(MODEL3_WHEEL_JOINT_NAMES) == 2
    assert len(MODEL3_SPRING_JOINT_NAMES) == 2
    assert len(MODEL3_PASSIVE_KNEE_JOINT_NAMES) == 4
    assert math.isclose(MODEL3_INITIAL_ROOT_HEIGHT_M, params["initial_root_height_m"], rel_tol=1e-9)
    assert MODEL3_INITIAL_ROOT_QUAT_XYZW == (0.0, 0.0, 0.0, 1.0)
    assert MODEL3_CFG.init_state.rot == (0.0, 0.0, 0.0, 1.0)
    assert MODEL3_CFG.spawn.activate_contact_sensors is True

    env_cfg = Model3EnvCfg()
    assert isinstance(env_cfg.sim.physics.default, PhysxCfg)
    assert math.isclose(env_cfg.sim.dt, MODEL3_PHYSICS_DT, rel_tol=1e-9)
    assert env_cfg.decimation == MODEL3_CONTROL_DECIMATION
    assert math.isclose(env_cfg.sim.dt * env_cfg.decimation, 0.01, rel_tol=1e-9)
    assert env_cfg.commands.base_command.forward_axis_idx == 0
    assert env_cfg.commands.base_command.height_bounds == (MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX)
    assert env_cfg.scene.contact_forces.prim_path == "{ENV_REGEX_NS}/Robot/.*"

    runner_cfg = Model3PPORunnerCfg()
    assert runner_cfg.experiment_name == "model3"
    assert runner_cfg.max_iterations == 2000
    assert runner_cfg.algorithm.vel_loss_coef == 1.0


def test_model3_jump_task_config_and_rewards() -> None:
    """Verify model3 jump task configuration, runner settings, and body-kinematics jump rewards."""
    env_cfg = Model3JumpEnvCfg()
    assert isinstance(env_cfg.sim.physics.default, PhysxCfg)
    assert env_cfg.scene.robot.actuators["leg_drives"].effort_limit_sim == MODEL3_LEG_PEAK_EFFORT_LIMIT == 40.0
    assert env_cfg.scene.robot.actuators["leg_drives"].stiffness == 60.0
    assert env_cfg.scene.robot.actuators["leg_drives"].damping == 2.0
    assert env_cfg.actions.leg_drives.scale == 0.5
    assert env_cfg.scene.ground is None
    assert env_cfg.scene.terrain is not None
    assert env_cfg.scene.terrain.terrain_type == "plane"
    assert env_cfg.scene.terrain.terrain_generator is None
    assert env_cfg.scene.height_scanner is not None
    assert env_cfg.curriculum is None
    assert env_cfg.terminations.low_base_height.func is mdp.root_height_below_minimum_terrain
    assert env_cfg.terminations.bad_orientation.params["limit_angle"] == math.radians(60.0)
    assert env_cfg.terminations.illegal_contact.params["threshold"] == 30.0

    cmd_cfg = env_cfg.commands.base_command
    assert isinstance(cmd_cfg, mdp.WheelLeggedJumpCommandCfg)
    assert cmd_cfg.forward_axis_idx == 0
    assert cmd_cfg.jump_height_cmd == MODEL3_JUMP_HEIGHT_CMD > MODEL3_JUMP_CMD_THRESHOLD > MODEL3_BASE_HEIGHT_MAX
    assert cmd_cfg.min_flight_time_s == 0.15
    assert cmd_cfg.min_flight_height_m == 0.21
    assert cmd_cfg.wheel_body_pattern == ".*_wheel_link"
    assert cmd_cfg.step_trigger_scanner_name is None
    assert cmd_cfg.step_trigger_initial_delay_s == 1.0

    rewards = env_cfg.rewards
    assert rewards.terminating.weight == -60.0
    assert rewards.flat_orientation.weight == -12.0
    assert rewards.track_lin_vel_x.weight == 2.0
    assert rewards.leg_symmetry.weight == -20.0
    assert rewards.leg_angle_symmetry.weight == -8.0
    assert rewards.leg_joint_mirror_symmetry.func is mdp.leg_joint_mirror_symmetry_l2
    assert rewards.leg_joint_mirror_symmetry.weight == -4.0
    assert not hasattr(rewards, "step_elevation_gain")
    assert rewards.wheel_air_spin.params["command_name"] == "base_command"
    assert rewards.track_base_height.func is mdp.track_base_height_stance
    assert rewards.track_base_height_fine.func is mdp.track_base_height_stance
    assert rewards.lin_vel_z.func is mdp.lin_vel_z_stance_l2
    assert rewards.encourage_jump.func is mdp.reference_encourage_jump
    assert rewards.encourage_jump.weight == 1.0
    assert rewards.jump_upward_vel.func is mdp.reference_line_z
    assert rewards.jump_upward_vel.weight == 6.0
    assert rewards.jump_upward_vel.params["allow_grounded_push"] is True
    assert rewards.jump_flight.weight == 0.15
    assert rewards.jump_flight.params["min_height"] == 0.18
    assert rewards.jump_air_time.params["min_height"] == 0.18
    assert rewards.jump_takeoff_extension.func is mdp.reference_takeoff_extend_body
    assert rewards.jump_takeoff_extension.weight == 0.5
    assert rewards.jump_leg_tuck.func is mdp.reference_leg_tuck_body
    assert rewards.jump_leg_tuck.weight == 1.7
    assert rewards.jump_leg_tuck.params["min_height"] == 0.18
    assert rewards.jump_flight_height.func is mdp.reference_base_height_flight
    assert rewards.jump_flight_height.weight == 6.0
    assert rewards.jump_flight_height.params["target_height"] == 0.42
    assert rewards.jump_flight_height.params["min_height"] == 0.18

    runner_cfg = Model3JumpPPORunnerCfg()
    assert runner_cfg.experiment_name == "model3_jump"
    assert runner_cfg.max_iterations == 2000
    assert runner_cfg.num_steps_per_env == 48
    assert runner_cfg.algorithm.vel_loss_coef == 1.0
    assert runner_cfg.algorithm.entropy_coef == 0.005
    assert runner_cfg.algorithm.desired_kl == 0.01

    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    hip_r = MODEL3_HIP_REF_POS_B[0]
    hip_l = MODEL3_HIP_REF_POS_B[1]
    # Env 0: stance on ground (h=0.17)
    # Env 1: grounded push-off under jump command (z_vel=0.5, wheel drop=0.22 m)
    # Env 2: airborne tucked under jump command (wheel drop=0.12 m)
    robot = type("Robot", (), {})()
    robot.data = type("Data", (), {})()
    robot.data.root_pos_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.17], [0.0, 0.0, 0.20], [0.0, 0.0, 0.35]]))
    robot.data.root_quat_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3))
    robot.data.root_lin_vel_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]]))
    robot.data.projected_gravity_b = _TensorBox(torch.tensor([[0.0, 0.0, -1.0]] * 3))
    robot.data.body_pos_w = _TensorBox(
        torch.tensor(
            [
                [
                    [hip_r[0], hip_r[1], 0.17 + hip_r[2] - 0.16],
                    [hip_l[0], hip_l[1], 0.17 + hip_l[2] - 0.16],
                ],
                [
                    [hip_r[0], hip_r[1], 0.20 + hip_r[2] - 0.22],
                    [hip_l[0], hip_l[1], 0.20 + hip_l[2] - 0.22],
                ],
                [
                    [hip_r[0], hip_r[1], 0.35 + hip_r[2] - 0.12],
                    [hip_l[0], hip_l[1], 0.35 + hip_l[2] - 0.12],
                ],
            ]
        )
    )
    forces = torch.zeros(3, 3, 2, 3)
    forces[0, :, :, 2] = 60.0
    forces[1, :, :, 2] = 60.0
    sensor = type("Sensor", (), {"data": type("SData", (), {"net_normal_forces_w_history": _TensorBox(forces)})()})()
    cmds = torch.tensor([[0.0, 0.0, 0.17], [0.0, 0.0, 0.35], [0.0, 0.0, 0.35]])

    fake_env = type("Env", (), {})()
    fake_env.num_envs = 3
    fake_env.device = "cpu"
    fake_env.scene = type("Scene", (dict,), {"sensors": {"contact_forces": sensor}})(robot=robot)
    fake_env.command_manager = type("CmdMgr", (), {"get_command": staticmethod(lambda _n: cmds)})()

    wheel_body_cfg = SceneEntityCfg("robot")
    wheel_body_cfg.body_ids = [0, 1]
    wheel_sensor_cfg = SceneEntityCfg("contact_forces")
    wheel_sensor_cfg.body_ids = [0, 1]

    stance_h = mdp.track_base_height_stance(
        fake_env,
        std=0.04,
        command_name="base_command",
        kernel="cauchy",
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        sensor_cfg=wheel_sensor_cfg,
    )
    assert stance_h.tolist() == [1.0, 0.0, 0.0]

    takeoff = mdp.jump_takeoff_extension_body(
        fake_env,
        target_l0=0.22,
        std=0.05,
        command_name="base_command",
        hip_ref_pos_b=MODEL3_HIP_REF_POS_B,
        wheel_asset_cfg=wheel_body_cfg,
        sensor_cfg=wheel_sensor_cfg,
        forward_axis_idx=0,
        min_vel_z=0.15,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
    )
    assert math.isclose(takeoff[0].item(), 0.0, abs_tol=1e-7)
    assert math.isclose(takeoff[1].item(), 1.0, rel_tol=1e-6)
    assert math.isclose(takeoff[2].item(), 0.0, abs_tol=1e-7)

    tuck = mdp.jump_leg_tuck_body(
        fake_env,
        target_l0=0.12,
        std=0.05,
        command_name="base_command",
        hip_ref_pos_b=MODEL3_HIP_REF_POS_B,
        wheel_asset_cfg=wheel_body_cfg,
        sensor_cfg=wheel_sensor_cfg,
        forward_axis_idx=0,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
    )
    assert math.isclose(tuck[0].item(), 0.0, abs_tol=1e-7)
    assert math.isclose(tuck[1].item(), 0.0, abs_tol=1e-7)
    assert math.isclose(tuck[2].item(), 1.0, rel_tol=1e-6)


def test_gas_spring_actuator_hookes_law() -> None:
    """Verify GasSpringActuator force law at full extension, initial pose, full compression, and disabled."""
    spring_cfg: GasSpringActuatorCfg = MODEL3_CFG.actuators["springs"]
    actuator = GasSpringActuator(
        cfg=spring_cfg,
        joint_names=list(MODEL3_SPRING_JOINT_NAMES),
        joint_ids=slice(None),
        num_envs=3,
        device="cpu",
    )
    # Row 0: full extension (-0.07) -> 0 N
    # Row 1: initial compression (-0.0108887) -> ~-124.22 N
    # Row 2: full compression (0.0) -> -147.09975 N
    q = torch.tensor([[-0.07, -0.07], [-0.0108887, -0.0108887], [0.0, 0.0]])
    qd = torch.zeros_like(q)
    out = actuator.compute(ArticulationActions(), q, qd)
    assert out.joint_efforts is not None
    assert torch.allclose(out.joint_efforts[0], torch.zeros(2), atol=1e-6)
    expected_init = -2101.425 * (-0.0108887 - (-0.07))
    assert torch.allclose(out.joint_efforts[1], torch.full((2,), expected_init), atol=1e-3)
    assert torch.allclose(out.joint_efforts[2], torch.full((2,), -147.09975), atol=1e-4)

    disabled_cfg = spring_cfg.replace(enabled=False)
    disabled_act = GasSpringActuator(
        cfg=disabled_cfg,
        joint_names=list(MODEL3_SPRING_JOINT_NAMES),
        joint_ids=slice(None),
        num_envs=1,
        device="cpu",
    )
    out_disabled = disabled_act.compute(ArticulationActions(), torch.zeros(1, 2), torch.zeros(1, 2))
    assert torch.allclose(out_disabled.joint_efforts, torch.zeros(1, 2))


def test_model_agnostic_rewards_and_critic_obs() -> None:
    """Verify geometry-agnostic virtual leg rewards, limits, stand-still, and 144D critic_obs."""

    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    class _FakeRobot:
        def __init__(self) -> None:
            self.data = type("Data", (), {})()
            # Env 0: upright, moving +X at 1.0 m/s, wheels symmetric at z=-0.10 below hip
            # Env 1: tilted (cos_tilt=0.35), asymmetric & scissored legs, over limits
            self.data.root_pos_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.17], [0.0, 0.0, 0.17]]))
            self.data.root_quat_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]))
            self.data.root_lin_vel_b = _TensorBox(torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.0, 0.0]]))
            self.data.root_ang_vel_b = _TensorBox(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]]))
            self.data.projected_gravity_b = _TensorBox(torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -0.35]]))
            # Body indices 0, 1: right wheel, left wheel
            hip_r = MODEL3_HIP_REF_POS_B[0]
            hip_l = MODEL3_HIP_REF_POS_B[1]
            self.data.body_pos_w = _TensorBox(
                torch.tensor(
                    [
                        [
                            [hip_r[0], hip_r[1], 0.17 + hip_r[2] - 0.12],
                            [hip_l[0], hip_l[1], 0.17 + hip_l[2] - 0.12],
                        ],
                        [
                            [hip_r[0] + 0.05, hip_r[1], 0.17 + hip_r[2] - 0.10],
                            [hip_l[0] - 0.05, hip_l[1], 0.17 + hip_l[2] - 0.15],
                        ],
                    ]
                )
            )
            # Joints 0..3: leg drives, 4..5: wheels, 6..9: passive knees
            self.data.joint_pos = _TensorBox(torch.zeros(2, 10))
            self.data.joint_pos.torch[1, 0] = 0.85  # within 0.01 of upper 0.86 (margin=0.06 -> violation 0.05)
            self.data.default_joint_pos = _TensorBox(torch.zeros(2, 10))
            self.data.joint_vel = _TensorBox(
                torch.tensor(
                    [
                        [0.0, 0.0, 0.0, 0.0, -10.0, 10.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, -20.0, 20.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                )
            )
            self.data.default_joint_vel = _TensorBox(torch.zeros(2, 10))
            self.data.joint_acc = _TensorBox(torch.zeros(2, 10))
            self.data.applied_torque = _TensorBox(
                torch.tensor(
                    [
                        [0.0, 0.0, 0.0, 0.0, -2.0, 2.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, -2.46, 2.46, 0.0, 0.0, 0.0, 0.0],
                    ]
                )
            )
            limits = torch.tensor([[-0.86, 0.86]] * 4 + [[-10.0, 10.0]] * 6)
            self.data.soft_joint_pos_limits = _TensorBox(limits.unsqueeze(0).expand(2, -1, -1))
            eff_limits = torch.tensor([20.0] * 4 + [2.46, 2.46] + [0.0] * 4)
            self.data.joint_effort_limits = _TensorBox(eff_limits.unsqueeze(0).expand(2, -1))

    class _FakeContactSensor:
        def __init__(self) -> None:
            forces = torch.zeros(2, 3, 2, 3)
            forces[0, :, :, 2] = 50.0  # Env 0 both wheels grounded
            forces[1, :, 0, 2] = 50.0  # Env 1 right wheel grounded, left wheel airborne
            self.data = type("SensorData", (), {"net_normal_forces_w_history": _TensorBox(forces)})()

    class _FakeScene(dict):
        def __init__(self, robot: _FakeRobot, contact_sensor: _FakeContactSensor) -> None:
            super().__init__(robot=robot)
            self.sensors = {"contact_forces": contact_sensor}

    robot = _FakeRobot()
    sensor = _FakeContactSensor()
    cmds = torch.tensor([[1.0, 0.0, 0.17], [0.0, 0.0, 0.17]])

    fake_env = type("Env", (), {})()
    fake_env.num_envs = 2
    fake_env.device = "cpu"
    fake_env.scene = _FakeScene(robot, sensor)
    fake_env.command_manager = type(
        "CmdMgr",
        (),
        {"active_terms": {"base_command"}, "get_command": staticmethod(lambda _name: cmds)},
    )()
    fake_env.action_manager = type("ActMgr", (), {"action": torch.zeros(2, 6)})()

    wheel_body_cfg = SceneEntityCfg("robot")
    wheel_body_cfg.body_ids = [0, 1]
    wheel_joint_cfg = SceneEntityCfg("robot")
    wheel_joint_cfg.joint_ids = [4, 5]
    leg_joint_cfg = SceneEntityCfg("robot")
    leg_joint_cfg.joint_ids = [0, 1, 2, 3]
    knee_joint_cfg = SceneEntityCfg("robot")
    knee_joint_cfg.joint_ids = [6, 7, 8, 9]
    act_joint_cfg = SceneEntityCfg("robot")
    act_joint_cfg.joint_ids = [0, 1, 2, 3, 4, 5]
    wheel_sensor_cfg = SceneEntityCfg("contact_forces")
    wheel_sensor_cfg.body_ids = [0, 1]

    # Forward vel along +X (forward_axis_idx=0)
    vel_rew = mdp.track_lin_vel_x(fake_env, std=0.5, command_name="base_command", forward_axis_idx=0)
    assert math.isclose(vel_rew[0].item(), 1.0, rel_tol=1e-6)

    # Upright-gated base height: Env 0 exact (1.0), Env 1 tilted (-0.35 / 0.7 = 0.5)
    h_rew = mdp.track_base_height_gated(fake_env, std=0.04, command_name="base_command", kernel="gaussian")
    assert math.isclose(h_rew[0].item(), 1.0, rel_tol=1e-6)
    assert math.isclose(h_rew[1].item(), 0.5, rel_tol=1e-6)

    # Symmetry & anti-scissoring
    sym = mdp.body_leg_symmetry_l2(fake_env, wheel_body_cfg, MODEL3_HIP_REF_POS_B, forward_axis_idx=0)
    ang_sym = mdp.body_leg_angle_symmetry_l2(fake_env, wheel_body_cfg, MODEL3_HIP_REF_POS_B, forward_axis_idx=0)
    assert math.isclose(sym[0].item(), 0.0, abs_tol=1e-8)
    assert sym[1].item() > 0.0
    assert math.isclose(ang_sym[0].item(), 0.0, abs_tol=1e-8)
    assert ang_sym[1].item() > 0.1

    # Stand-still penalty only fires on Env 1 (zero command)
    still = mdp.stand_still_vel_l2(fake_env, "base_command", wheel_joint_cfg, forward_axis_idx=0)
    assert still[0].item() == 0.0 and still[1].item() > 0.0

    # Wheel power & airborne spin
    power = mdp.wheel_power_l1(fake_env, wheel_joint_cfg)
    assert math.isclose(power[0].item(), 40.0, rel_tol=1e-5)
    air_spin = mdp.wheel_air_spin_l2(fake_env, wheel_joint_cfg, wheel_sensor_cfg)
    assert air_spin[0].item() == 0.0
    assert math.isclose(air_spin[1].item(), 400.0, rel_tol=1e-5)

    # Soft limits & torque limits
    pos_lim = mdp.soft_joint_pos_limits_l1(fake_env, leg_joint_cfg, margin=0.06)
    assert pos_lim[0].item() == 0.0
    assert math.isclose(pos_lim[1].item(), 0.05, rel_tol=1e-5)
    tau_lim = mdp.applied_torque_limits_l2(fake_env, wheel_joint_cfg, soft_ratio=0.85)
    assert tau_lim[0].item() < tau_lim[1].item()

    # Critic obs dimension remains 144 with geometry-agnostic wheel_asset_cfg
    c_obs = mdp.critic_obs(
        fake_env,
        command_name="base_command",
        hip_asset_cfg=leg_joint_cfg,
        passive_knee_asset_cfg=knee_joint_cfg,
        joint_vel_asset_cfg=act_joint_cfg,
        wheel_asset_cfg=wheel_body_cfg,
        hip_ref_pos_b=MODEL3_HIP_REF_POS_B,
        forward_axis_idx=0,
    )
    assert c_obs.shape == (2, CRITIC_OBS_DIM)
    assert list(MODEL3_WHEEL_BODY_NAMES) == ["right_wheel_link", "left_wheel_link"]


def test_step_jump_terrain_scanner_and_auto_trigger() -> None:
    """Verify terrain-relative height, 77D height_scan, step elevation reward, and auto jump trigger."""

    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    hip_r = MODEL3_HIP_REF_POS_B[0]
    hip_l = MODEL3_HIP_REF_POS_B[1]

    robot = type("Robot", (), {})()
    robot.data = type("Data", (), {})()
    # Env 0: wheel-grounded atop 0.28 m step (root_z = 0.28 + 0.17 = 0.45 m)
    # Env 1: airborne atop 0.30 m pit rim (root_z = 0.30 + 0.08 = 0.38 m)
    robot.data.root_pos_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.45], [0.0, 0.0, 0.38]]))
    robot.data.root_quat_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2))
    robot.data.root_lin_vel_b = _TensorBox(torch.zeros(2, 3))
    robot.data.root_ang_vel_b = _TensorBox(torch.zeros(2, 3))
    robot.data.projected_gravity_b = _TensorBox(torch.tensor([[0.0, 0.0, -1.0]] * 2))
    robot.data.body_pos_w = _TensorBox(
        torch.tensor(
            [
                [[hip_r[0], hip_r[1], 0.45 + hip_r[2] - 0.16], [hip_l[0], hip_l[1], 0.45 + hip_l[2] - 0.16]],
                [[hip_r[0], hip_r[1], 0.38 + hip_r[2] - 0.16], [hip_l[0], hip_l[1], 0.38 + hip_l[2] - 0.16]],
            ]
        )
    )
    robot.data.joint_pos = _TensorBox(torch.zeros(2, 10))
    robot.data.default_joint_pos = _TensorBox(torch.zeros(2, 10))
    robot.data.joint_vel = _TensorBox(torch.zeros(2, 10))
    robot.data.joint_vel.torch[1, 4:6] = torch.tensor([-15.0, 15.0])
    robot.data.default_joint_vel = _TensorBox(torch.zeros(2, 10))
    robot.data.joint_acc = _TensorBox(torch.zeros(2, 10))
    robot.data.applied_torque = _TensorBox(torch.zeros(2, 10))

    forces = torch.zeros(2, 3, 2, 3)
    forces[0, :, :, 2] = 60.0  # Env 0 grounded; Env 1 airborne
    contact_sensor = type(
        "ContactSensor", (), {"data": type("CData", (), {"net_normal_forces_w_history": _TensorBox(forces)})()}
    )()

    # Env 0 stands on flat 0.28 m terrain, Env 1 has center at 0.30 m and a +0.30 m step ahead
    ray_hits = torch.zeros(2, 77, 3)
    ray_hits[0, :, 2] = 0.28
    ray_hits[1, :, 2] = 0.30
    ray_hits[1, -5:, 2] = 0.60
    scanner_pos = torch.tensor([[0.0, 0.0, 0.45], [0.0, 0.0, 0.38]])
    height_scanner = type(
        "RayCaster",
        (),
        {"data": type("SData", (), {"ray_hits_w": _TensorBox(ray_hits), "pos_w": _TensorBox(scanner_pos)})()},
    )()

    scene = type("Scene", (dict,), {})(robot=robot)
    scene.sensors = {"contact_forces": contact_sensor, "height_scanner": height_scanner}
    scene.env_origins = torch.zeros(2, 3)

    cmds = torch.tensor([[0.5, 0.0, 0.17], [0.5, 0.0, 0.17]])
    fake_env = type("Env", (), {})()
    fake_env.num_envs = 2
    fake_env.device = "cpu"
    fake_env.scene = scene
    fake_env.command_manager = type(
        "CmdMgr",
        (),
        {"active_terms": {"base_command"}, "get_command": staticmethod(lambda _n: cmds)},
    )()
    fake_env.action_manager = type("ActMgr", (), {"action": torch.zeros(2, 6)})()

    wheel_joint_cfg = SceneEntityCfg("robot")
    wheel_joint_cfg.joint_ids = [4, 5]
    wheel_body_cfg = SceneEntityCfg("robot")
    wheel_body_cfg.body_ids = [0, 1]
    wheel_sensor_cfg = SceneEntityCfg("contact_forces")
    wheel_sensor_cfg.body_ids = [0, 1]
    scanner_cfg = SceneEntityCfg("height_scanner")
    leg_cfg = SceneEntityCfg("robot")
    leg_cfg.joint_ids = [0, 1, 2, 3]
    knee_cfg = SceneEntityCfg("robot")
    knee_cfg.joint_ids = [6, 7, 8, 9]
    act_cfg = SceneEntityCfg("robot")
    act_cfg.joint_ids = [0, 1, 2, 3, 4, 5]

    stance_h = mdp.track_base_height_stance(
        fake_env,
        std=0.04,
        command_name="base_command",
        kernel="cauchy",
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        sensor_cfg=wheel_sensor_cfg,
        height_scanner_cfg=scanner_cfg,
    )
    assert math.isclose(stance_h[0].item(), 1.0, rel_tol=1e-6)
    assert stance_h[1].item() == 0.0

    elev = mdp.step_elevation_gain(fake_env, height_scanner_cfg=scanner_cfg, sensor_cfg=wheel_sensor_cfg)
    assert math.isclose(elev[0].item(), 0.28, rel_tol=1e-6)
    assert elev[1].item() == 0.0

    # Airborne wheel spin is suppressed under jump command, active otherwise
    air_spin_no_jump = mdp.wheel_air_spin_l2(
        fake_env,
        wheel_joint_cfg,
        wheel_sensor_cfg,
        command_name="base_command",
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
    )
    assert air_spin_no_jump[1].item() > 0.0
    cmds[1, 2] = MODEL3_JUMP_HEIGHT_CMD
    air_spin_jump = mdp.wheel_air_spin_l2(
        fake_env,
        wheel_joint_cfg,
        wheel_sensor_cfg,
        command_name="base_command",
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
    )
    assert air_spin_jump[1].item() == 0.0
    cmds[1, 2] = 0.17

    low_term = mdp.root_height_below_minimum_terrain(fake_env, minimum_height=0.095, height_scanner_cfg=scanner_cfg)
    assert low_term.tolist() == [False, True]

    c_obs = mdp.critic_obs(
        fake_env,
        command_name="base_command",
        hip_asset_cfg=leg_cfg,
        passive_knee_asset_cfg=knee_cfg,
        joint_vel_asset_cfg=act_cfg,
        wheel_asset_cfg=wheel_body_cfg,
        hip_ref_pos_b=MODEL3_HIP_REF_POS_B,
        forward_axis_idx=0,
        height_scanner_cfg=scanner_cfg,
    )
    assert c_obs.shape == (2, CRITIC_OBS_DIM)
    assert torch.any(c_obs[:, 67:] != 0.0)

    # Step-edge auto trigger activates jump pulse for Env 1 (0.30 m step ahead) but not Env 0 (flat)
    cmd_cfg = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        jump_probability=0.0,
        jump_duration_s=0.6,
        cooldown_s=1.0,
        jump_height_cmd=MODEL3_JUMP_HEIGHT_CMD,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        step_trigger_scanner_name="height_scanner",
        step_trigger_height_m=0.04,
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(leg_length=(0.14, 0.20)),
    )
    cmd_term = mdp.WheelLeggedJumpCommand(cmd_cfg, fake_env)
    cmd_term.reset()
    cmd_term.compute(dt=0.01)
    assert cmd_term.is_jump_active.tolist() == [False, True]
    assert math.isclose(cmd_term.command[1, 2].item(), MODEL3_JUMP_HEIGHT_CMD, rel_tol=1e-6)


def test_jump_command_min_flight_time_prevents_microhop() -> None:
    """Verify brief micro-hops below min_flight_time_s cannot prematurely cancel jump pulses."""

    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    forces = torch.zeros(1, 3, 2, 3)
    forces[0, :, :, 2] = 60.0  # start grounded
    sensor = type(
        "ContactSensor", (), {"data": type("CData", (), {"net_normal_forces_w_history": _TensorBox(forces)})()}
    )()
    robot = type("Robot", (), {})()
    robot.data = type(
        "Data",
        (),
        {
            "root_lin_vel_b": _TensorBox(torch.zeros(1, 3)),
            "root_ang_vel_b": _TensorBox(torch.zeros(1, 3)),
        },
    )()
    fake_env = type("Env", (), {})()
    fake_env.num_envs = 1
    fake_env.device = "cpu"
    fake_env.scene = type("Scene", (dict,), {"sensors": {"contact_forces": sensor}})(robot=robot)

    cmd_cfg = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        jump_probability=1.0,
        jump_duration_s=1.0,
        cooldown_s=1.2,
        min_flight_time_s=0.15,
        jump_height_cmd=MODEL3_JUMP_HEIGHT_CMD,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(leg_length=(0.14, 0.20)),
    )
    cmd_term = mdp.WheelLeggedJumpCommand(cmd_cfg, fake_env)
    cmd_term.reset()
    cmd_term._resample([0])
    cmd_term._update_command()
    assert cmd_term.is_jump_active[0].item() is True

    # Brief 0.04s airborne micro-hop followed by touchdown must NOT clear jump pulse
    forces.zero_()
    cmd_term.compute(dt=0.04)
    assert cmd_term.has_entered_flight[0].item() is False
    forces[0, :, :, 2] = 60.0
    cmd_term.compute(dt=0.01)
    assert cmd_term.is_jump_active[0].item() is True
    assert cmd_term.flight_time[0].item() == 0.0

    # Sustained 0.16s flight followed by touchdown MUST clear jump pulse and enter cooldown
    forces.zero_()
    cmd_term.compute(dt=0.16)
    assert cmd_term.has_entered_flight[0].item() is True
    forces[0, :, :, 2] = 60.0
    cmd_term.compute(dt=0.01)
    assert cmd_term.is_jump_active[0].item() is False
    assert cmd_term.cooldown_left[0].item() > 1.0


def test_jump_belly_flop_gate_and_initial_step_delay() -> None:
    """Verify belly-flop height gating blocks suicide tuck rewards and initial delay prevents t=0 triggers."""

    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    hip_r = MODEL3_HIP_REF_POS_B[0]
    hip_l = MODEL3_HIP_REF_POS_B[1]

    # Env 0: airborne belly-flop (h_rel=0.12 m, tucked l0=0.135 m) -> must get 0.0
    # Env 1: genuine high jump (h_rel=0.26 m, tucked l0=0.135 m) -> must get positive reward
    robot = type("Robot", (), {})()
    robot.data = type("Data", (), {})()
    robot.data.root_pos_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.12], [0.0, 0.0, 0.36]]))
    robot.data.root_quat_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2))
    robot.data.root_lin_vel_b = _TensorBox(torch.zeros(2, 3))
    robot.data.root_ang_vel_b = _TensorBox(torch.zeros(2, 3))
    robot.data.body_pos_w = _TensorBox(
        torch.tensor(
            [
                [[hip_r[0], hip_r[1], 0.12 + hip_r[2] - 0.135], [hip_l[0], hip_l[1], 0.12 + hip_l[2] - 0.135]],
                [[hip_r[0], hip_r[1], 0.36 + hip_r[2] - 0.135], [hip_l[0], hip_l[1], 0.36 + hip_l[2] - 0.135]],
            ]
        )
    )

    forces = torch.zeros(2, 3, 2, 3)  # both airborne
    air_time = torch.tensor([[0.20, 0.20], [0.25, 0.25]])
    contact_sensor = type(
        "ContactSensor",
        (),
        {
            "data": type(
                "CData",
                (),
                {"net_normal_forces_w_history": _TensorBox(forces), "current_air_time": _TensorBox(air_time)},
            )()
        },
    )()

    # Env 0 on z=0.00 ground (h_rel=0.12 m), Env 1 on z=0.10 terrain with +0.20 m step ahead (h_rel=0.26 m)
    ray_hits = torch.zeros(2, 77, 3)
    ray_hits[1, :, 2] = 0.10
    ray_hits[1, -4:, 2] = 0.30
    height_scanner = type(
        "RayCaster",
        (),
        {"data": type("SData", (), {"ray_hits_w": _TensorBox(ray_hits)})()},
    )()

    scene = type("Scene", (dict,), {})(robot=robot)
    scene.sensors = {"contact_forces": contact_sensor, "height_scanner": height_scanner}
    cmds = torch.tensor([[0.0, 0.0, MODEL3_JUMP_HEIGHT_CMD], [0.0, 0.0, MODEL3_JUMP_HEIGHT_CMD]])

    fake_env = type("Env", (), {})()
    fake_env.num_envs = 2
    fake_env.device = "cpu"
    fake_env.scene = scene
    fake_env.command_manager = type("CmdMgr", (), {"get_command": staticmethod(lambda _n: cmds)})()

    wheel_body_cfg = SceneEntityCfg("robot")
    wheel_body_cfg.body_ids = [0, 1]
    wheel_sensor_cfg = SceneEntityCfg("contact_forces")
    wheel_sensor_cfg.body_ids = [0, 1]
    scanner_cfg = SceneEntityCfg("height_scanner")

    flt = mdp.jump_flight(
        fake_env,
        command_name="base_command",
        sensor_cfg=wheel_sensor_cfg,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        min_height=0.18,
        height_scanner_cfg=scanner_cfg,
    )
    air = mdp.jump_air_time(
        fake_env,
        command_name="base_command",
        max_air_time=0.50,
        sensor_cfg=wheel_sensor_cfg,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        min_height=0.18,
        height_scanner_cfg=scanner_cfg,
    )
    tuck = mdp.jump_leg_tuck_body(
        fake_env,
        target_l0=0.135,
        std=0.05,
        command_name="base_command",
        hip_ref_pos_b=MODEL3_HIP_REF_POS_B,
        wheel_asset_cfg=wheel_body_cfg,
        sensor_cfg=wheel_sensor_cfg,
        forward_axis_idx=0,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        min_height=0.20,
        height_scanner_cfg=scanner_cfg,
    )
    assert flt.tolist() == [0.0, 1.0]
    assert air.tolist() == [0.0, 0.25]
    assert tuck[0].item() == 0.0
    assert math.isclose(tuck[1].item(), 1.0, rel_tol=1e-6)

    # step_trigger_initial_delay_s=1.0 prevents step-edge trigger right after reset
    cmd_cfg = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        jump_probability=0.0,
        jump_duration_s=1.0,
        cooldown_s=1.2,
        jump_height_cmd=MODEL3_JUMP_HEIGHT_CMD,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        step_trigger_scanner_name="height_scanner",
        step_trigger_height_m=0.035,
        step_trigger_initial_delay_s=1.0,
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(leg_length=(0.14, 0.20)),
    )
    cmd_term = mdp.WheelLeggedJumpCommand(cmd_cfg, fake_env)
    cmd_term.reset()
    cmd_term.compute(dt=0.01)
    assert cmd_term.is_jump_active[1].item() is False

    cmd_term.compute(dt=1.00)
    assert cmd_term.is_jump_active[1].item() is True


def test_reference_jump_rewards() -> None:
    """Verify reference-aligned jump reward functions (encourage_jump, line_z, height, tuck, extend)."""

    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    hip_r = MODEL3_HIP_REF_POS_B[0]
    hip_l = MODEL3_HIP_REF_POS_B[1]

    robot = type("Robot", (), {})()
    robot.data = type("Data", (), {})()
    # Env 0: grounded stance (z=0.17, v_z=0.0)
    # Env 1: grounded push-off (z=0.20, v_z=0.5, extended l0=0.25)
    # Env 2: airborne apex (z=0.42, v_z=1.0, tucked l0=0.135)
    robot.data.root_pos_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.17], [0.0, 0.0, 0.20], [0.0, 0.0, 0.42]]))
    robot.data.root_quat_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3))
    robot.data.root_lin_vel_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]]))
    robot.data.body_pos_w = _TensorBox(
        torch.tensor(
            [
                [[hip_r[0], hip_r[1], 0.17 + hip_r[2] - 0.16], [hip_l[0], hip_l[1], 0.17 + hip_l[2] - 0.16]],
                [[hip_r[0], hip_r[1], 0.20 + hip_r[2] - 0.25], [hip_l[0], hip_l[1], 0.20 + hip_l[2] - 0.25]],
                [[hip_r[0], hip_r[1], 0.42 + hip_r[2] - 0.135], [hip_l[0], hip_l[1], 0.42 + hip_l[2] - 0.135]],
            ]
        )
    )
    forces = torch.zeros(3, 3, 2, 3)
    forces[0, :, :, 2] = 60.0
    forces[1, :, :, 2] = 60.0
    sensor = type("Sensor", (), {"data": type("SData", (), {"net_normal_forces_w_history": _TensorBox(forces)})()})()
    cmds = torch.tensor([[0.0, 0.0, 0.17], [0.0, 0.0, MODEL3_JUMP_HEIGHT_CMD], [0.0, 0.0, MODEL3_JUMP_HEIGHT_CMD]])

    fake_env = type("Env", (), {})()
    fake_env.num_envs = 3
    fake_env.device = "cpu"
    fake_env.step_dt = 0.01
    fake_env.episode_length_buf = torch.tensor([10, 10, 10])
    fake_env.scene = type("Scene", (dict,), {"sensors": {"contact_forces": sensor}})(robot=robot)
    fake_env.command_manager = type("CmdMgr", (), {"get_command": staticmethod(lambda _n: cmds)})()

    wheel_body_cfg = SceneEntityCfg("robot")
    wheel_body_cfg.body_ids = [0, 1]
    wheel_sensor_cfg = SceneEntityCfg("contact_forces")
    wheel_sensor_cfg.body_ids = [0, 1]

    enc = mdp.reference_encourage_jump(
        fake_env, command_name="base_command", sensor_cfg=wheel_sensor_cfg, jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD
    )
    assert enc[0].item() == 0.0
    assert math.isclose(enc[1].item(), 0.075, rel_tol=1e-6)
    assert math.isclose(enc[2].item(), 0.15, rel_tol=1e-6)

    # Touchdown on Env 2 triggers accumulated height-integral landing bonus
    forces[2, :, :, 2] = 60.0
    enc_land = mdp.reference_encourage_jump(
        fake_env, command_name="base_command", sensor_cfg=wheel_sensor_cfg, jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD
    )
    assert enc_land[2].item() > 0.15
    forces[2, :, :, 2] = 0.0

    line_z = mdp.reference_line_z(
        fake_env,
        command_name="base_command",
        sensor_cfg=wheel_sensor_cfg,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        min_height=0.18,
    )
    assert line_z.tolist() == [0.0, 0.0, 1.0]

    line_z_push = mdp.reference_line_z(
        fake_env,
        command_name="base_command",
        sensor_cfg=wheel_sensor_cfg,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        min_height=0.18,
        allow_grounded_push=True,
    )
    assert math.isclose(line_z_push[0].item(), 0.0, abs_tol=1e-7)
    assert math.isclose(line_z_push[1].item(), 0.2, rel_tol=1e-6)
    assert math.isclose(line_z_push[2].item(), 1.0, rel_tol=1e-6)

    h_flt = mdp.reference_base_height_flight(
        fake_env,
        target_height=0.42,
        exp_scale=6.0,
        command_name="base_command",
        min_height=0.18,
        sensor_cfg=wheel_sensor_cfg,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
    )
    assert h_flt[0].item() == 0.0 and h_flt[1].item() == 0.0
    assert math.isclose(h_flt[2].item(), 1.0, rel_tol=1e-6)

    ext = mdp.reference_takeoff_extend_body(
        fake_env,
        target_l0=0.25,
        exp_scale=4.0,
        command_name="base_command",
        hip_ref_pos_b=MODEL3_HIP_REF_POS_B,
        wheel_asset_cfg=wheel_body_cfg,
        sensor_cfg=wheel_sensor_cfg,
        forward_axis_idx=0,
        min_vel_z=0.15,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
    )
    assert ext[0].item() == 0.0 and ext[2].item() == 0.0
    assert math.isclose(ext[1].item(), 1.0, rel_tol=1e-6)

    tuck = mdp.reference_leg_tuck_body(
        fake_env,
        target_l0=0.135,
        exp_scale=4.0,
        command_name="base_command",
        hip_ref_pos_b=MODEL3_HIP_REF_POS_B,
        wheel_asset_cfg=wheel_body_cfg,
        sensor_cfg=wheel_sensor_cfg,
        forward_axis_idx=0,
        jump_cmd_threshold=MODEL3_JUMP_CMD_THRESHOLD,
        min_height=0.18,
    )
    assert tuck[0].item() == 0.0 and tuck[1].item() == 0.0
    assert math.isclose(tuck[2].item(), 1.0, rel_tol=1e-6)

    # Verify min_flight_height_m blocks low-height wheel retraction from clearing a jump pulse
    robot.data.root_lin_vel_b = _TensorBox(torch.zeros(3, 3))
    robot.data.root_ang_vel_b = _TensorBox(torch.zeros(3, 3))
    cmd_cfg_h = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        jump_probability=1.0,
        jump_duration_s=1.0,
        cooldown_s=1.2,
        min_flight_time_s=0.15,
        min_flight_height_m=0.21,
        jump_height_cmd=MODEL3_JUMP_HEIGHT_CMD,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(leg_length=(0.14, 0.20)),
    )
    cmd_term_h = mdp.WheelLeggedJumpCommand(cmd_cfg_h, fake_env)
    cmd_term_h.reset()
    cmd_term_h._resample([0, 1, 2])
    cmd_term_h._update_command()
    # Env 1 airborne at z=0.20 < 0.21 -> must NOT accumulate flight_time; Env 2 at z=0.42 >= 0.21 -> MUST accumulate
    forces[1, :, :, 2] = 0.0
    forces[2, :, :, 2] = 0.0
    cmd_term_h.compute(dt=0.16)
    assert cmd_term_h.has_entered_flight[1].item() is False
    assert cmd_term_h.has_entered_flight[2].item() is True
    forces[1, :, :, 2] = 60.0
    forces[2, :, :, 2] = 60.0
    cmd_term_h.compute(dt=0.01)
    assert cmd_term_h.is_jump_active[1].item() is True
    assert cmd_term_h.is_jump_active[2].item() is False

    # Verify leg_joint_mirror_symmetry_l2: Env 0 symmetric (0), Env 1 asymmetric (>0)
    robot.data.joint_pos = _TensorBox(torch.tensor([[0.2, -0.3, -0.2, 0.3], [0.2, -0.3, 0.1, 0.3]]))
    robot.data.default_joint_pos = _TensorBox(torch.zeros(2, 4))
    leg_drive_cfg = SceneEntityCfg("robot")
    leg_drive_cfg.joint_ids = [0, 1, 2, 3]
    mirror_err = mdp.leg_joint_mirror_symmetry_l2(fake_env, leg_drive_cfg)
    assert math.isclose(mirror_err[0].item(), 0.0, abs_tol=1e-7)
    assert math.isclose(mirror_err[1].item(), 0.09, rel_tol=1e-6)


def test_model3_rough_task_config() -> None:
    """Verify SCUTRobotLab-inspired rough-terrain task registration, terrain generator, and 1000-iter runner."""
    env_cfg = Model3RoughEnvCfg()
    assert env_cfg.scene.terrain is not None
    assert env_cfg.scene.terrain.terrain_type == "generator"
    assert env_cfg.scene.terrain.max_init_terrain_level == 1
    sub_terrains = env_cfg.scene.terrain.terrain_generator.sub_terrains
    assert set(sub_terrains.keys()) == {
        "plane",
        "random_uniform",
        "slope_pyramid",
        "inv_slope_pyramid",
        "stair_slope",
        "inv_stair_slope",
        "wave",
    }
    assert env_cfg.curriculum is not None
    assert env_cfg.curriculum.terrain_levels.func is mdp.terrain_levels_step_jump
    assert env_cfg.commands.base_command.jump_probability == 0.0
    assert env_cfg.rewards.leg_symmetry.weight == -8.0
    assert env_cfg.rewards.leg_angle_symmetry.weight == -6.0
    assert env_cfg.rewards.leg_joint_mirror_symmetry.weight == -1.5

    runner_cfg = Model3RoughPPORunnerCfg()
    assert runner_cfg.experiment_name == "model3_rough"
    assert runner_cfg.max_iterations == 1000


def test_model3_fusion_and_sim2real_task_configs() -> None:
    """Verify Fusion (flat-only jump gating) and Sim2Real DR configs, runners, and command gating."""
    fusion_cfg = Model3FusionEnvCfg()
    sub_terrains = fusion_cfg.scene.terrain.terrain_generator.sub_terrains
    assert math.isclose(sub_terrains["plane"].proportion, 0.30, rel_tol=1e-9)
    assert math.isclose(sum(t.proportion for t in sub_terrains.values()), 1.0, rel_tol=1e-9)
    assert fusion_cfg.scene.terrain.max_init_terrain_level == 2
    assert fusion_cfg.commands.base_command.flat_only_scanner_name == "height_scanner"
    assert fusion_cfg.commands.base_command.flat_only_max_roughness_m == 0.02
    assert fusion_cfg.commands.base_command.jump_probability == 0.65
    assert fusion_cfg.rewards.leg_symmetry.weight == -12.0
    assert fusion_cfg.rewards.leg_angle_symmetry.weight == -7.0
    assert fusion_cfg.rewards.leg_joint_mirror_symmetry.weight == -2.5

    fusion_runner = Model3FusionPPORunnerCfg()
    assert fusion_runner.experiment_name == "model3_fusion"
    assert fusion_runner.max_iterations == 800

    s2r_cfg = Model3Sim2RealEnvCfg()
    assert s2r_cfg.events.randomize_base_mass.params["mass_distribution_params"] == (-0.8, 1.5)
    assert s2r_cfg.events.randomize_base_com.params["com_range"] == {
        "x": (-0.03, 0.03),
        "y": (-0.02, 0.02),
        "z": (-0.02, 0.02),
    }
    assert s2r_cfg.events.randomize_wheel_material.params["static_friction_range"] == (0.4, 1.4)
    assert s2r_cfg.events.randomize_leg_gains.params["stiffness_distribution_params"] == (0.75, 1.25)
    assert s2r_cfg.events.randomize_wheel_gains.params["damping_distribution_params"] == (0.75, 1.25)
    assert s2r_cfg.events.push_robot.interval_range_s == (4.0, 8.0)
    assert s2r_cfg.events.push_robot.params["velocity_range"] == {"x": (-0.6, 0.6), "y": (-0.4, 0.4)}
    assert isinstance(s2r_cfg.actions.leg_drives, mdp.DelayedJointPositionActionCfg)
    assert isinstance(s2r_cfg.actions.wheel_vel, mdp.DelayedJointVelocityActionCfg)
    assert s2r_cfg.actions.leg_drives.min_delay == 0 and s2r_cfg.actions.leg_drives.max_delay == 2
    assert s2r_cfg.actions.wheel_vel.min_delay == 0 and s2r_cfg.actions.wheel_vel.max_delay == 2
    s2r_springs = s2r_cfg.scene.robot.actuators["springs"]
    assert s2r_springs.preload_scale_range == (0.80, 1.20)
    assert s2r_springs.stiffness_scale_range == (0.80, 1.20)
    assert s2r_springs.damping_scale_range == (0.75, 1.25)
    # Ensure shared MODEL3_CFG and fusion_cfg are NOT mutated.
    assert MODEL3_CFG.actuators["springs"].preload_scale_range == (1.0, 1.0)
    assert fusion_cfg.scene.robot.actuators["springs"].preload_scale_range == (1.0, 1.0)

    # Unit test GasSpringActuator randomization and reset()
    torch.manual_seed(0)
    spring_cfg = GasSpringActuatorCfg(
        joint_names_expr=list(MODEL3_SPRING_JOINT_NAMES),
        actuator_effort_limit=200.0,
        joint_effort_limit=200.0,
        joint_velocity_limit=10.0,
        preload_scale_range=(0.80, 1.20),
        stiffness_scale_range=(0.80, 1.20),
        damping_scale_range=(0.75, 1.25),
    )
    spring_act = GasSpringActuator(
        cfg=spring_cfg,
        joint_names=list(MODEL3_SPRING_JOINT_NAMES),
        joint_ids=[0, 1],
        num_envs=4,
        device="cpu",
    )
    q = torch.full((4, 2), float(spring_cfg.q_at_full_extension) - 0.02 * float(spring_cfg.extension_sign))
    qd = torch.zeros(4, 2)
    out1 = spring_act.compute(ArticulationActions(), q, qd).joint_efforts.clone()
    assert not torch.allclose(out1[0, 0], out1[0, 1])
    assert torch.all(out1.abs() >= 0.79 * float(spring_cfg.preload))
    spring_act.reset([0, 1])
    out2 = spring_act.compute(ArticulationActions(), q, qd).joint_efforts.clone()
    assert not torch.allclose(out1[:2], out2[:2])
    assert torch.allclose(out1[2:], out2[2:])

    # Unit test DelayBuffer lag behavior matching DelayedJointPositionAction / DelayedJointVelocityAction
    from isaaclab.utils.buffers import DelayBuffer

    buf = DelayBuffer(history_length=2, batch_size=2, device="cpu")
    buf.set_time_lag(torch.tensor([0, 2], dtype=torch.int))
    s0 = buf.compute(torch.tensor([[1.0], [1.0]]))
    s1 = buf.compute(torch.tensor([[2.0], [2.0]]))
    s2 = buf.compute(torch.tensor([[3.0], [3.0]]))
    assert s0[0, 0].item() == 1.0
    assert s1[0, 0].item() == 2.0
    assert s2[0, 0].item() == 3.0 and s2[1, 0].item() == 1.0

    s2r_runner = Model3Sim2RealPPORunnerCfg()
    assert s2r_runner.experiment_name == "model3_sim2real"
    assert s2r_runner.max_iterations == 1000

    # Unit test flat_only_scanner_name: Env 0 on flat rays (span=0.0) jumps; Env 1 on rough rays (span=0.08) does not.
    class _TensorBox:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.torch = tensor

    class _FakeRobot:
        def __init__(self) -> None:
            self.data = type("Data", (), {})()
            self.data.root_lin_vel_b = _TensorBox(torch.zeros(2, 3))
            self.data.root_ang_vel_b = _TensorBox(torch.zeros(2, 3))
            self.data.root_pos_w = _TensorBox(torch.tensor([[0.0, 0.0, 0.165], [0.0, 0.0, 0.165]]))

    class _FakeScanner:
        def __init__(self, ray_hits: torch.Tensor) -> None:
            self.data = type("ScannerData", (), {})()
            self.data.ray_hits_w = _TensorBox(ray_hits)

    ray_hits = torch.zeros(2, 9, 3)
    ray_hits[1, 0, 2] = 0.08  # rough span = 0.08 > 0.02
    fake_scene = type("Scene", (), {"robot": _FakeRobot(), "sensors": {"height_scanner": _FakeScanner(ray_hits)}})()
    fake_scene_dict = {"robot": fake_scene.robot}
    fake_scene_dict_obj = type("_S", (dict,), {"sensors": fake_scene.sensors})(fake_scene_dict)
    fake_env = type("Env", (), {"num_envs": 2, "device": "cpu", "scene": fake_scene_dict_obj})()

    cmd_cfg = mdp.WheelLeggedJumpCommandCfg(
        asset_name="robot",
        jump_probability=1.0,
        jump_duration_s=1.0,
        cooldown_s=1.2,
        flat_only_scanner_name="height_scanner",
        flat_only_max_roughness_m=0.02,
        jump_height_cmd=MODEL3_JUMP_HEIGHT_CMD,
        height_bounds=(MODEL3_BASE_HEIGHT_MIN, MODEL3_BASE_HEIGHT_MAX),
        ranges=mdp.WheelLeggedJumpCommandCfg.Ranges(leg_length=(0.14, 0.20)),
    )
    cmd_term = mdp.WheelLeggedJumpCommand(cmd_cfg, fake_env)
    cmd_term.reset()
    cmd_term._resample([0, 1])
    cmd_term._update_command()
    assert cmd_term.is_jump_active.tolist() == [True, False]

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unified RL playback entrypoint for ``wheel_legged_rl`` tasks."""

import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_play_cli

import wheel_legged_rl.tasks  # noqa: F401


def main(argv: list[str] | None = None) -> int:
    """Run the selected reinforcement learning playback backend."""
    return run_play_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())

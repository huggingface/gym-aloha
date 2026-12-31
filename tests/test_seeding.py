import gymnasium as gym
import numpy as np
import pytest

import gym_aloha  # noqa: F401
from gym_aloha.utils import sample_box_pose, sample_insertion_pose


@pytest.mark.parametrize(
    "env_task, expected_reset_layout",
    [
        ("AlohaTransferCube-v0", lambda: sample_box_pose(42)),
        ("AlohaInsertion-v0", lambda: np.concatenate(sample_insertion_pose(42))),
    ],
)
def test_unseeded_resets_follow_env_rng(env_task, expected_reset_layout):
    env = gym.make(
        f"gym_aloha/{env_task}",
        obs_type="pixels_agent_pos",
    )
    layouts = []
    for seed in (42, None, 42, None):
        env.reset(seed=seed)
        sim = env.unwrapped._env
        layouts.append(sim.task.get_env_state(sim.physics).copy())

    np.testing.assert_allclose(layouts[0], expected_reset_layout())
    np.testing.assert_allclose(layouts[0], layouts[2])
    np.testing.assert_allclose(layouts[1], layouts[3])
    env.close()

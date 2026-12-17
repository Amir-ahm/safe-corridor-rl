"""
Safety layer: a filter between the robot's decision and its motors.

Before each move it asks: if the robot makes this move now and then brakes at
the 3D robot's force limit, does it stay at least 0.55 m from everyone,
assuming they keep walking as they are? If not, it swaps the move for the closest safe one.
If no move is safe, it takes the one that keeps the most distance.

Braking uses the 3D robot's force limit in both worlds. It is a simple
model: the MuJoCo motors brake more gently at low speed, so from full speed
the robot needs about 0.1 m more to stop than predicted. In 2D the robot
changes speed instantly, so there the prediction is only approximate.

Filtering a learner's actions like this is known as shielding.
"""

import gymnasium as gym
import numpy as np

from corridor_env import ACTIONS, BODY_RADIUS, DT, HARD_LIMIT, WIDTH
from corridor_env_3d import MAX_FORCE, ROBOT_MASS

MAX_ACCEL = MAX_FORCE / ROBOT_MASS   # m/s^2, the hardest the 3D robot can brake
MARGIN = 0.05                        # extra distance on top of the 0.5 m limit
HORIZON = 10                         # steps to look ahead (1 s, enough to stop from full speed)
OVERRIDE_COST = 0.5                  # training penalty when the filter has to step in

_MOVES = np.array(ACTIONS, dtype=float)


def stopping_gaps(env):
    """For each move: the smallest distance to anyone (or to the emergency
    trolley) if the robot makes that move for one step and then brakes to a stop."""
    others, others_vel, extra = env.obstacles()
    pos = np.tile(env.robot, (len(_MOVES), 1))
    vel = np.tile(env.robot_vel, (len(_MOVES), 1))
    gap = np.full(len(_MOVES), np.inf)
    max_change = MAX_ACCEL * DT
    for k in range(1, HORIZON + 1):
        target = _MOVES if k == 1 else np.zeros_like(_MOVES)
        vel = vel + np.clip(target - vel, -max_change, max_change)
        pos = pos + vel * DT
        pos[:, 1] = np.clip(pos[:, 1], BODY_RADIUS, WIDTH - BODY_RADIUS)
        future = others + others_vel * k * DT
        dist = (np.linalg.norm(pos[:, None, :] - future[None, :, :], axis=2) - extra[None, :]).min(axis=1)
        gap = np.minimum(gap, dist)
    return gap


def safe_action(env, action):
    """Return the requested move if it is safe, otherwise the closest safe one."""
    action = int(action)
    gap = stopping_gaps(env)
    safe = gap >= HARD_LIMIT + MARGIN
    if safe[action]:
        return action
    if safe.any():
        difference = np.linalg.norm(_MOVES - _MOVES[action], axis=1)
        difference[~safe] = np.inf
        return int(np.argmin(difference))
    return int(np.argmax(gap))


class Shielded:
    """Any policy with its moves going through the safety layer.
    Counts how often the filter has to step in."""

    def __init__(self, policy):
        self.policy = policy
        self.overrides = 0

    def __call__(self, env, obs):
        requested = int(self.policy(env, obs))
        final = safe_action(env, requested)
        self.overrides += int(final != requested)
        return final


class ShieldWrapper(gym.Wrapper):
    """Puts the safety layer between the learner and the world during training.
    Each time the filter steps in, the learner pays a penalty, so that it learns
    to stay out of trouble itself instead of leaning on the filter."""

    def __init__(self, env, override_cost=OVERRIDE_COST):
        super().__init__(env)
        self.override_cost = override_cost

    def step(self, action):
        safe = safe_action(self.unwrapped, action)
        obs, reward, terminated, truncated, info = self.env.step(safe)
        info["shield_used"] = safe != int(action)
        if info["shield_used"]:
            reward -= self.override_cost
        return obs, reward, terminated, truncated, info

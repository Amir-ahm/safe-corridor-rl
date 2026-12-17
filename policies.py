"""
Hand-written robots (no learning), used as baselines.

Each policy takes the environment and the observation and returns a move.
They read true positions straight from the environment. A learned robot
won't do that: it only gets the observation.
"""

import numpy as np

from corridor_env import (ACTIONS, BODY_RADIUS, COMFORT_DIST, DT, HARD_LIMIT, PATH_AHEAD,
                          PATH_HALF_WIDTH, TROLLEY_HALF_LENGTH, WIDTH)


def policy_random(env, obs):
    return env.action_space.sample()


def policy_forward(env, obs):
    return 0  # always "forward": ignores people completely


def policy_cautious(env, obs):
    """Stop if someone is within 1 m in front, otherwise go forward."""
    for px, py in env.people:
        dx, dy = px - env.robot[0], py - env.robot[1]
        if 0.0 < dx < 1.0 and abs(dy) < 0.6:
            return 4
    return 0


# The avoiding robot plans two moves ahead: a first move for 0.5 s, then a
# second move for 1 s, so "step aside, then go forward" is one of its options.
FIRST, SECOND = 5, 10                                   # steps of 0.1 s
COMFORT_WEIGHT = 2.0                                    # cost of entering personal space
WALL_WEIGHT = 0.5                                       # cost of ending up close to a wall
PATH_WEIGHT = 3.0                                       # cost of staying in an emergency trolley's path
_MOVES = np.array(ACTIONS)                              # (7, 2)
_PLANS = np.array([(a, b) for a in range(len(ACTIONS)) for b in range(len(ACTIONS))])  # (49, 2)
_STEPS = np.arange(1, FIRST + SECOND + 1)
_TIMES = _STEPS * DT
# where each plan takes the robot after each step, relative to where it is now
_OFFSETS = (_MOVES[_PLANS[:, 0], None, :] * np.minimum(_STEPS, FIRST)[None, :, None]
            + _MOVES[_PLANS[:, 1], None, :] * np.maximum(_STEPS - FIRST, 0)[None, :, None]) * DT
_MEAN_SPEED = (_MOVES[_PLANS[:, 0], 0] * FIRST + _MOVES[_PLANS[:, 1], 0] * SECOND) / (FIRST + SECOND)
_MEAN_SIDE = (np.abs(_MOVES[_PLANS[:, 0], 1]) * FIRST
              + np.abs(_MOVES[_PLANS[:, 1], 1]) * SECOND) / (FIRST + SECOND)


def policy_avoid(env, obs):
    """Try all 49 two-move plans for the next 1.5 s, assuming people keep
    their current speed and direction. Pick the plan that makes the most
    progress while staying out of personal space, away from the walls and
    never inside the 0.5 m limit, then do its first move. Next step, plan again.

    It works like a very small dynamic window planner. It assumes the robot
    reaches the chosen speed at once, which is only true in the 2D world."""
    return _plan(env)


def policy_give_way(lead_time):
    """The avoiding robot that also keeps out of an emergency trolley's path,
    from the moment the trolley is `lead_time` seconds from reaching it.
    Trying different lead times asks how early the robot should decide."""
    def policy(env, obs):
        return _plan(env, path_lead=lead_time)
    return policy


def _plan(env, path_lead=0.0):
    """Score all 49 two-move plans and return the first move of the best one."""
    robot = env.robot + _OFFSETS                                                   # (plan, time, 2)
    robot[..., 1] = np.clip(robot[..., 1], BODY_RADIUS, WIDTH - BODY_RADIUS)
    others, others_vel, extra = env.obstacles()                                    # people (+ trolley)
    future = others[None] + others_vel[None] * _TIMES[:, None, None]               # (time, other, 2)
    gap = (np.linalg.norm(robot[:, :, None, :] - future[None], axis=-1) - extra).min(axis=(1, 2))
    end_y = robot[:, -1, 1]
    wall_gap = np.minimum(end_y, WIDTH - end_y)

    score = _MEAN_SPEED - 0.1 * _MEAN_SIDE                          # progress, rather straight
    score -= COMFORT_WEIGHT * np.clip(COMFORT_DIST - gap, 0.0, None)  # keep out of personal space
    score -= WALL_WEIGHT * np.clip(0.8 - wall_gap, 0.0, None)        # don't get trapped at a wall
    score -= 100.0 * (gap < HARD_LIMIT)                               # never plan into the limit

    # emergency: once the trolley is close enough in time, stay out of its path
    if path_lead > 0 and env.trolley_active:
        front = env.trolley[0] + env.trolley_dir * TROLLEY_HALF_LENGTH
        arrival = (env.robot[0] - front) * env.trolley_dir / max(abs(env.trolley_vel[0]), 0.5)
        if 0 < arrival <= path_lead:
            fronts = front + env.trolley_vel[0] * _TIMES                          # where its front will be
            ahead = (robot[..., 0] - fronts) * env.trolley_dir
            in_path = ((ahead > 0) & (ahead < PATH_AHEAD)
                       & (np.abs(robot[..., 1] - env.trolley_lane) < PATH_HALF_WIDTH))
            score -= PATH_WEIGHT * in_path.mean(axis=1)
    return int(_PLANS[np.argmax(score), 0])


POLICIES = {
    "random": policy_random,
    "forward": policy_forward,
    "cautious": policy_cautious,
    "avoid": policy_avoid,
    "giveway": policy_give_way(3.0),
}


def get_policy(name, seed=0):
    """A hand-written robot by name, or a trained one: "learned" or "shielded"."""
    if name in POLICIES:
        return POLICIES[name]
    if name == "filtered":                       # always forward, behind the safety filter
        from safety import Shielded
        return Shielded(policy_forward)
    if name not in ("learned", "shielded"):
        raise ValueError(f"unknown robot: {name}")

    from pathlib import Path

    from stable_baselines3 import PPO

    from safety import safe_action

    shield = name == "shielded"
    path = Path(__file__).parent / "models" / f"ppo_{'shield_c050' if shield else 'plain'}_seed{seed}"
    model = PPO.load(path, device="cpu")
    n_inputs = model.observation_space.shape[0]   # the trained robots were trained without the trolley, so they don't see it

    def policy(env, obs):
        action = int(model.predict(obs[:n_inputs], deterministic=True)[0])
        return safe_action(env, action) if shield else action

    return policy

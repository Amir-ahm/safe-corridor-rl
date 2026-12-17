"""Run episodes and summarise them. Shared by the demos and the training script."""

import numpy as np

from corridor_env import COMFORT_DIST, DT


def run_episode(env, policy, seed, record=False):
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    frames = [env.snapshot()] if record else []
    total, violation_steps, personal_steps, closest = 0.0, 0, 0, info["min_dist"]
    blocking_steps = trolley_brake_steps = 0
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(env, obs))
        total += reward
        violation_steps += info["hard_violation"]
        personal_steps += info["min_dist"] < COMFORT_DIST
        blocking_steps += info["blocking"]
        trolley_brake_steps += info["trolley_braking_for_robot"]
        closest = min(closest, info["min_dist"])
        if record:
            frames.append(env.snapshot())
        if terminated or truncated:
            break
    return {
        "reward": total,
        "reached": info["reached_goal"] and not info["collided"],   # a crash on the last step isn't a success
        "collided": info["collided"],
        "hit_trolley": info["hit_trolley"],
        "violation_steps": violation_steps,
        "personal_steps": personal_steps,
        "blocking_steps": blocking_steps,
        "trolley_brake_steps": trolley_brake_steps,
        "closest": closest,
        "time": env.steps * DT,
        "frames": frames,
    }


def stats(results):
    """The headline numbers for a list of episodes."""
    reached = [r for r in results if r["reached"]]
    return {
        "episodes": len(results),
        "reached_pct": 100.0 * len(reached) / len(results),
        "collided_pct": float(np.mean([r["collided"] for r in results]) * 100),
        "hit_trolley_pct": float(np.mean([r["hit_trolley"] for r in results]) * 100),
        "violated_pct": float(np.mean([r["violation_steps"] > 0 for r in results]) * 100),
        "time_to_goal": float(np.mean([r["time"] for r in reached])) if reached else float("nan"),
        "personal_s": float(np.mean([r["personal_steps"] for r in results]) * DT),
        "blocking_s": float(np.mean([r["blocking_steps"] for r in results]) * DT),
        "trolley_wait_s": float(np.mean([r["trolley_brake_steps"] for r in results]) * DT),
        "closest": float(np.mean([r["closest"] for r in results])),
    }


def summarise(name, results):
    s = stats(results)
    print(f"{name:24s} | reached goal {s['reached_pct']:5.1f}% | collided {s['collided_pct']:5.1f}% | "
          f"broke the 0.5 m limit in {s['violated_pct']:5.1f}% of episodes | "
          f"mean time to goal {s['time_to_goal']:4.1f} s   ({s['episodes']} episodes)")
    return s

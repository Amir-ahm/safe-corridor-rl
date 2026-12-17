r"""
Recompute two numbers that README.md quotes, from the saved models and the code.

    .\.venv\Scripts\python.exe check_extra.py

1. How often the learned robots ask to go straight forward (move 0) before the
   safety layer acts. Same 200 test episodes as compare.py, in 2D and 3D, one
   value per training run.
2. In the 2D emergency test (scenarios 0-199, as in demo_emergency.py): the
   unfiltered forward robot's time in the trolley's way, over all runs and over
   the runs where it didn't collide.

Saves results/extra_checks.md. Takes a few minutes.
"""

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from corridor_env import DT, CorridorEnv
from corridor_env_3d import CorridorEnv3D
from evaluate import run_episode
from policies import policy_forward
from safety import Shielded

ROOT = Path(__file__).parent
N_EPISODES = 200
TRAINED = [("shield_c005", "Learned + safety layer, penalty 0.05"),
           ("shield_c050", "Learned + safety layer, penalty 0.5")]


class Counting:
    """Passes a policy's moves through unchanged and counts how often it asks for 'forward'."""

    def __init__(self, policy):
        self.policy, self.asked, self.forward = policy, 0, 0

    def __call__(self, env, obs):
        move = int(self.policy(env, obs))
        self.asked += 1
        self.forward += move == 0
        return move


def trained_policy(path):
    model = PPO.load(path, device="cpu")
    return lambda env, obs: int(model.predict(obs, deterministic=True)[0])


def main():
    lines = ["# Extra checks", "",
             "## 1. How often the learned robots ask to go straight forward", "",
             "Share of steps where the robot asks for the 'forward' move, before the safety layer acts. "
             "Same 200 test episodes as `compare.py`. One value per training run (seeds 0, 1, 2).", "",
             "| Robot | World | Asks for 'forward' |", "|---|---|---|"]
    worlds = {"2D": CorridorEnv(), "3D": CorridorEnv3D()}
    for kind, name in TRAINED:
        paths = sorted((ROOT / "models").glob(f"ppo_{kind}_seed*.zip"))
        for label, world in worlds.items():
            shares = []
            for path in paths:
                counter = Counting(trained_policy(path))
                robot = Shielded(counter)
                for seed in range(N_EPISODES):
                    run_episode(world, robot, seed)
                shares.append(100 * counter.forward / counter.asked)
            lines.append(f"| {name} | {label} | " + ", ".join(f"{s:.1f}%" for s in shares) + " |")
            print("tested", name, label, flush=True)

    env = CorridorEnv(emergencies=True)
    runs = [run_episode(env, policy_forward, seed) for seed in range(N_EPISODES)]
    way = np.array([r["blocking_steps"] * DT for r in runs])
    clean = np.array([not r["collided"] for r in runs])
    lines += ["", "## 2. The unfiltered forward robot in the 2D emergency test", "",
              "Scenarios 0-199, as in `demo_emergency.py`. A collision ends the run.", "",
              f"- In the trolley's way, all {len(runs)} runs: {way.mean():.2f} s.",
              f"- In the trolley's way, the {clean.sum()} runs without a collision: {way[clean].mean():.2f} s.", ""]

    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "extra_checks.md").write_text(text, encoding="utf-8")
    print("saved results/extra_checks.md", flush=True)


if __name__ == "__main__":
    main()

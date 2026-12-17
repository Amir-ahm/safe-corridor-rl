r"""
Compare every robot on the same 200 test episodes, in 2D and 3D.

    .\.venv\Scripts\python.exe compare.py

Tests the hand-written robots and every trained robot in models/, prints a
table and saves it as results/comparison.md. Trained robots show the mean and
the standard deviation over their three training runs. Takes a few minutes.
"""

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from corridor_env import CorridorEnv
from corridor_env_3d import CorridorEnv3D
from evaluate import run_episode, stats
from policies import policy_avoid, policy_forward
from safety import Shielded

ROOT = Path(__file__).parent
N_EPISODES = 200
METRICS = [("reached_pct", "Reaches goal", "%"), ("collided_pct", "Collides", "%"),
           ("violated_pct", "Breaks 0.5 m limit", "%"), ("time_to_goal", "Time to goal", " s"),
           ("personal_s", "In personal space", " s"), ("overrides", "Filter steps in (per episode)", "")]
HAND_WRITTEN = [("Forward (ignores people)", policy_forward, False),
                ("Forward + safety layer", policy_forward, True),
                ("Avoid (hand-written planner)", policy_avoid, False)]
TRAINED = [("plain", "Learned, no safety layer", False),
           ("shield_c005", "Learned + safety layer, penalty 0.05", True),
           ("shield_c050", "Learned + safety layer, penalty 0.5", True)]


def test(world, policy, shield):
    """Test one robot on the test episodes."""
    robot = Shielded(policy) if shield else policy
    result = stats([run_episode(world, robot, seed) for seed in range(N_EPISODES)])
    result["overrides"] = robot.overrides / N_EPISODES if shield else float("nan")
    return result


def trained_policy(path):
    model = PPO.load(path, device="cpu")
    return lambda env, obs: int(model.predict(obs, deterministic=True)[0])


def cell(values, unit):
    values = [v for v in values if not np.isnan(v)]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.1f}{unit}"
    return f"{np.mean(values):.1f}{unit} ± {np.std(values, ddof=1):.1f}"


def main():
    worlds = {"2D": CorridorEnv(), "3D": CorridorEnv3D()}
    rows = []

    for name, policy, shield in HAND_WRITTEN:
        for label, world in worlds.items():
            result = test(world, policy, shield)
            rows.append((name, label, {key: [result[key]] for key, _, _ in METRICS}))

    for kind, name, shield in TRAINED:
        paths = sorted((ROOT / "models").glob(f"ppo_{kind}_seed*.zip"))
        for label, world in worlds.items():
            results = [test(world, trained_policy(p), shield) for p in paths]
            rows.append((f"{name}, {len(paths)} runs", label,
                         {key: [r[key] for r in results] for key, _, _ in METRICS}))
        print(f"tested {name}", flush=True)

    lines = ["| Robot | World | " + " | ".join(label for _, label, _ in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for name, world, values in rows:
        cells = [cell(values[key], unit) for key, _, unit in METRICS]
        lines.append(f"| {name} | {world} | " + " | ".join(cells) + " |")

    table = "\n".join(lines)
    print(table)
    (ROOT / "results" / "comparison.md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

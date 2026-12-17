r"""
Train the robot by trial and error, using PPO (a reinforcement learning method).

    .\.venv\Scripts\python.exe train.py                  # no safety layer
    .\.venv\Scripts\python.exe train.py --shield         # with the safety layer
    .\.venv\Scripts\python.exe train.py --shield --seed 1 --override-cost 0.05

The robot trains in the fast 2D world. When it finishes, it is tested on the
same 200 episodes as the hand-written robots, in 2D and in 3D. The trained
robot goes in models/, the learning curve and test results in results/.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from corridor_env import CorridorEnv
from corridor_env_3d import CorridorEnv3D
from evaluate import run_episode, summarise
from safety import OVERRIDE_COST, ShieldWrapper, safe_action

ROOT = Path(__file__).parent
N_ENVS = 8                  # corridors played side by side
N_TEST_EPISODES = 200
TRAIN_SEED_OFFSET = 10_000  # keeps training episodes apart from the test episodes (seeds 0-199)
INFO_KEYS = ("reached_goal", "collided", "violations", "overrides")


class EpisodeStats(gym.Wrapper):
    """Counts limit breaks and safety-layer overrides over each episode."""

    def reset(self, **kwargs):
        self.violations = self.overrides = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.violations += int(info["hard_violation"])
        self.overrides += int(info.get("shield_used", False))
        info["violations"], info["overrides"] = self.violations, self.overrides
        return obs, reward, terminated, truncated, info


def make_env(shield, override_cost):
    def build():
        env = CorridorEnv()
        if shield:
            env = ShieldWrapper(env, override_cost)
        return EpisodeStats(env)
    return build


class Progress(BaseCallback):
    """Every so often, records how the last 100 training episodes went."""

    HEADER = ["steps", "reward", "reached_pct", "collided_pct", "violated_pct", "overrides"]

    def __init__(self, path, every=25_000):
        super().__init__()
        self.path, self.every, self.next_report = path, every, every

    def _on_training_start(self):
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(self.HEADER)

    def _on_step(self):
        episodes = self.model.ep_info_buffer
        if self.num_timesteps >= self.next_report and len(episodes) > 0:
            self.next_report += self.every
            def mean(fn):
                return float(np.mean([fn(e) for e in episodes]))
            row = [self.num_timesteps, round(mean(lambda e: e["r"]), 2),
                   round(100 * mean(lambda e: e["reached_goal"]), 1),
                   round(100 * mean(lambda e: e["collided"]), 1),
                   round(100 * mean(lambda e: e["violations"] > 0), 1),
                   round(mean(lambda e: e["overrides"]), 1)]
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            print(dict(zip(self.HEADER, row)), flush=True)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shield", action="store_true", help="train behind the safety layer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--override-cost", type=float, default=OVERRIDE_COST,
                        help="penalty each time the safety layer has to step in")
    args = parser.parse_args()

    kind = f"shield_c{round(args.override_cost * 100):03d}" if args.shield else "plain"
    name = f"ppo_{kind}_seed{args.seed}"
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results" / "training").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)     # a small network runs fastest on one thread

    env = VecMonitor(DummyVecEnv([make_env(args.shield, args.override_cost)] * N_ENVS),
                     info_keywords=INFO_KEYS)
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=512, n_epochs=10, gamma=0.99,
                gae_lambda=0.95, ent_coef=0.01, learning_rate=3e-4,
                policy_kwargs={"net_arch": [128, 128]},
                seed=TRAIN_SEED_OFFSET + args.seed, device="cpu", verbose=0)

    start = time.perf_counter()
    model.learn(args.steps, callback=Progress(ROOT / "results" / "training" / f"{name}.csv"))
    seconds = time.perf_counter() - start
    model.save(ROOT / "models" / name)
    print(f"{name}: trained {args.steps} steps in {seconds:.0f} s", flush=True)

    # test on the same episodes as the hand-written robots
    def policy(world, obs):
        action = int(model.predict(obs, deterministic=True)[0])
        return safe_action(world, action) if args.shield else action

    test = {}
    for label, world in [("2D", CorridorEnv()), ("3D", CorridorEnv3D())]:
        results = [run_episode(world, policy, s) for s in range(N_TEST_EPISODES)]
        test[label] = summarise(f"{name}-{label}", results)

    with open(ROOT / "results" / "training" / f"{name}.json", "w") as f:
        json.dump({"name": name, "shield": args.shield, "override_cost": args.override_cost,
                   "seed": args.seed, "steps": args.steps, "train_seconds": seconds,
                   "test": test}, f, indent=2)


if __name__ == "__main__":
    main()

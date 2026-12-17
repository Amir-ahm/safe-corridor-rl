r"""
2D demo: run the hand-written robots in the busy corridor, print how often
they break the limit, and save an animation of the avoiding robot.

    .\.venv\Scripts\python.exe demo_2d.py

Outputs go to results/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from corridor_env import DT, CorridorEnv, draw
from evaluate import run_episode, summarise
from policies import POLICIES, policy_avoid

RESULTS = Path(__file__).parent / "results"
N_EPISODES = 200
FIG_SIZE = (8, 3.0)


def save_animation(frames, path, title):
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=80)
    anim = FuncAnimation(fig, lambda k: draw(ax, frames[k], title), frames=len(frames))
    anim.save(path, writer=PillowWriter(fps=int(1 / DT)))
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    env = CorridorEnv()

    for name, policy in POLICIES.items():
        summarise(name, [run_episode(env, policy, seed) for seed in range(N_EPISODES)])

    ep = run_episode(env, policy_avoid, seed=0, record=True)
    save_animation(ep["frames"], RESULTS / "2d_avoid.gif", "avoiding robot")
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=100)
    closest = min(range(len(ep["frames"])), key=lambda k: ep["frames"][k]["min_dist"])
    draw(ax, ep["frames"][closest], "avoiding robot")
    fig.savefig(RESULTS / "2d_avoid_closest.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {RESULTS / '2d_avoid.gif'} and 2d_avoid_closest.png")


if __name__ == "__main__":
    main()

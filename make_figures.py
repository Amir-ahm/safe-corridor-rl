r"""
The README's figures, all from MuJoCo:

- results/scenario15_give_way.gif: the planner giving way 3 s ahead in
  scenario 15, with an emergency trolley.
- results/scenario15_frames.png: scenario 15, 7.6 s in, for three robots
  (always forward behind the filter, giving way 3 s ahead, and the planner
  with no give-way rule).
- results/give_way_tradeoff.png: how early the planner decides to give way,
  against its time in the trolley's way and the runs that break the 0.5 m
  limit. The numbers are read from the MuJoCo rows of results/emergency.md
  (200 scenarios each), so run this script again after demo_emergency.py
  rewrites that file.

    .\.venv\Scripts\python.exe make_figures.py
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from corridor_env_3d import CorridorEnv3D  # noqa: E402
from demo_3d import record_3d  # noqa: E402
from policies import policy_avoid, policy_forward, policy_give_way  # noqa: E402
from safety import Shielded  # noqa: E402

RESULTS = Path(__file__).parent / "results"
SCENARIO = 15
STEP = 76                          # 7.6 s in: the trolley is just behind the robot
CROP = (0, 135, 1280, 545)         # the corridor and the people, without most of the empty floor
NAVY, INK, GREY, AXIS, REF = "#1F3864", "#222222", "#555555", "#8A8A8A", "#A8A8A8"


def video():
    env = CorridorEnv3D(emergencies=True)
    record_3d(env, policy_give_way(3.0), SCENARIO, RESULTS / "scenario15_give_way.gif",
              f"give way, decides 3 s ahead, 3D, scenario {SCENARIO}")
    env.close()


def frame(policy):
    """Run one robot as in evaluate.run_episode and return the picture and info after STEP steps."""
    env = CorridorEnv3D(emergencies=True)
    obs, info = env.reset(seed=SCENARIO)
    env.action_space.seed(SCENARIO)
    for _ in range(STEP):
        obs, reward, terminated, truncated, info = env.step(policy(env, obs))
        assert not (terminated or truncated), "the run ended before the chosen moment"
    picture = env.render_frame(1280, 720)[CROP[1]:CROP[3], CROP[0]:CROP[2]]
    position = env.robot.copy()
    env.close()
    return picture, info, position


def frames():
    robots = [("Always forward, behind the safety filter", Shielded(policy_forward)),
              ("Planner giving way 3 s ahead", policy_give_way(3.0)),
              ("Planner with no give-way rule", policy_avoid)]
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 8.4), dpi=160)
    for ax, letter, (name, policy) in zip(axes, "abc", robots):
        picture, info, position = frame(policy)
        where = "in the trolley's way" if info["blocking"] else "out of the trolley's way"
        ax.imshow(picture)
        ax.set_axis_off()
        ax.set_title(f"({letter}) {name}: {where}",
                     fontsize=11, color=INK, loc="left", pad=4)
        print(f"({letter}) {name}: {where}, nearest person at this moment {info['min_dist']:.2f} m, "
              f"robot at ({position[0]:.2f}, {position[1]:.2f})")
    fig.suptitle(f"Scenario {SCENARIO} in MuJoCo, {STEP / 10:.1f} s in", fontsize=12.5,
                 fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.0)
    fig.savefig(RESULTS / "scenario15_frames.png", metadata={"Software": None})
    plt.close(fig)


def tradeoff():
    rows = {}
    for line in (RESULTS / "emergency.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 9 and cells[1] == "3D":
            rows[cells[0]] = cells
    number = lambda text: float(re.match(r"[\d.]+", text).group())  # noqa: E731
    leads = (1, 2, 3, 4, 6)
    no_rule = rows["Avoid (no emergency rule)"]
    with_rule = [rows[f"Avoid + give way, decides {t} s ahead"] for t in leads]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), dpi=150)
    panels = ((axes[0], 7, "Time in the trolley's way", "seconds per run, lower is better",
               (0, 2.45), [0, 1, 2], "{:.1f} s", "above"),
              (axes[1], 5, "Runs breaking the 0.5 m limit", "% of runs, lower is better",
               (0, 29), [0, 10, 20], "{:g}%", "below"))
    for ax, column, title, unit, ylim, yticks, fmt, side in panels:
        base = number(no_rule[column])
        values = [number(r[column]) for r in with_rule]
        ax.axhline(base, color=REF, lw=1.2, zorder=1)
        ax.annotate(f"no give-way rule: {fmt.format(base)}", (6.45, base),
                    xytext=(0, 3 if side == "above" else -3), textcoords="offset points", ha="right",
                    va="bottom" if side == "above" else "top", fontsize=10, color=GREY)
        ax.plot(leads, values, "-o", color=NAVY, lw=2, ms=6, zorder=3, clip_on=False)
        ax.annotate(fmt.format(values[-1]), (leads[-1], values[-1]), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom", fontsize=10.5, color=INK)
        ax.set_title(title, fontsize=12, fontweight="bold", color=INK, pad=20)
        ax.text(0.5, 1.03, unit, transform=ax.transAxes, ha="center", va="bottom", fontsize=10, color=GREY)
        ax.set_xticks(leads, [f"{t} s" for t in leads])
        ax.set_xlim(0.5, 6.5)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=GREY, labelsize=10)
    fig.supxlabel("Give-way rule: the planner starts giving way once the trolley is this many seconds away",
                  fontsize=10.5, color=INK)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(RESULTS / "give_way_tradeoff.png", metadata={"Software": None})
    plt.close(fig)
    print("chart from results/emergency.md:", [r[7] for r in with_rule], [r[5] for r in with_rule])


if __name__ == "__main__":
    video()
    frames()
    tradeoff()
    print("saved scenario15_give_way.gif, scenario15_frames.png and give_way_tradeoff.png in", RESULTS)

r"""
Check the emergency results on 1,000 new scenarios.

    .\.venv\Scripts\python.exe check_new_scenarios.py        # 2D world
    .\.venv\Scripts\python.exe check_new_scenarios.py 3d     # MuJoCo world

The main emergency test (demo_emergency.py) uses scenarios 0-199, and the
hand-written planners were tuned while watching those. This script runs three
robots in the 2D world (or, with "3d", in MuJoCo) on 1,000 scenarios they have
never seen (1000-1999):
  - forward + safety layer;
  - avoid, with no emergency rule;
  - avoid + give way, deciding 3 s ahead.
It also re-runs scenarios 0-199 for the same robots, as a check against
results/emergency.md.

Every robot faces the same scenarios, so the give-way robot is also compared
with the plain avoiding robot run by run: in how many runs only one of them
broke the 0.5 m limit (or collided), and how likely a split at least that
uneven would be by chance (exact two-sided sign test).

Saves results/new_scenarios.md and results/new_scenarios_episodes.csv
(one row per run), or new_scenarios_3d.md and new_scenarios_3d_episodes.csv
for MuJoCo. Takes about 5 minutes.
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

from corridor_env import DT, CorridorEnv
from evaluate import run_episode
from policies import policy_avoid, policy_forward, policy_give_way
from safety import Shielded

ROOT = Path(__file__).parent
SETS = {"0-199 (as in demo_emergency.py)": range(0, 200), "1000-1999 (new)": range(1000, 2000)}
FILTERED, AVOID, GIVE_WAY = ("Forward + safety layer", "Avoid (no emergency rule)",
                             "Avoid + give way, decides 3 s ahead")


def robots():
    return {FILTERED: Shielded(policy_forward), AVOID: policy_avoid, GIVE_WAY: policy_give_way(3)}


def sign_test(b, c):
    """Exact two-sided sign test for a split of b runs against c runs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def p_text(p):
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def summary(runs):
    way = np.array([r["blocking_steps"] * DT for r in runs])
    half = 1.96 * way.std(ddof=1) / math.sqrt(len(runs))     # rough 95% interval for the mean
    return (f"{100 * np.mean([r['reached'] for r in runs]):.1f}% | "
            f"{sum(r['collided'] for r in runs)} ({100 * np.mean([r['collided'] for r in runs]):.1f}%) | "
            f"{sum(r['violation_steps'] > 0 for r in runs)} "
            f"({100 * np.mean([r['violation_steps'] > 0 for r in runs]):.1f}%) | "
            f"{way.mean():.2f} s ({way.mean() - half:.2f} to {way.mean() + half:.2f}) | "
            f"{np.mean([r['trolley_brake_steps'] * DT for r in runs]):.2f} s")


def run_by_run(a, b, test):
    """Runs where only the give-way robot (a) or only the plain one (b) did `test`."""
    only_a = sum(test(x) and not test(y) for x, y in zip(a, b))
    only_b = sum(test(y) and not test(x) for x, y in zip(a, b))
    return only_a, only_b, sign_test(only_a, only_b)


def main():
    mujoco_world = len(sys.argv) > 1 and sys.argv[1].lower() == "3d"
    if mujoco_world:
        from corridor_env_3d import CorridorEnv3D
        env, world, suffix = CorridorEnv3D(emergencies=True), "MuJoCo (3D) world", "_3d"
    else:
        env, world, suffix = CorridorEnv(emergencies=True), "2D world", ""
    results = {}                                    # (set, robot) -> list of runs
    for set_name, seeds in SETS.items():
        for name, policy in robots().items():
            runs = []
            for s in seeds:
                r = run_episode(env, policy, s)
                r.pop("frames")
                r["seed"] = s
                runs.append(r)
            results[set_name, name] = runs
            print("tested", name, "on scenarios", set_name, flush=True)

    lines = [f"# Emergency results on new scenarios ({world})", "",
             "Same robots and trolley as `demo_emergency.py`. The 95% range for time in the "
             "trolley's way is a rough interval for the mean (mean ± 1.96 standard errors).", ""]
    for set_name in SETS:
        n = len(SETS[set_name])
        lines += [f"## Scenarios {set_name}: {n} runs per robot", "",
                  "| Robot | Reaches goal | Collides | Breaks 0.5 m limit | "
                  "In the trolley's way (95% range) | Trolley slowed for robot |",
                  "|---|---|---|---|---|---|"]
        for name in (FILTERED, AVOID, GIVE_WAY):
            lines.append(f"| {name} | {summary(results[set_name, name])} |")
        gw, av = results[set_name, GIVE_WAY], results[set_name, AVOID]
        v = run_by_run(gw, av, lambda r: r["violation_steps"] > 0)
        c = run_by_run(gw, av, lambda r: r["collided"])
        lines += ["", "Give way (3 s) against avoid (no rule), run by run:",
                  f"- 0.5 m limit broken by only the give-way robot in {v[0]} runs, by only the "
                  f"plain one in {v[1]} runs (exact sign test, {p_text(v[2])}).",
                  f"- Collided: only the give-way robot in {c[0]} runs, only the plain one in "
                  f"{c[1]} runs ({p_text(c[2])}).", ""]
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / f"new_scenarios{suffix}.md").write_text(text, encoding="utf-8")

    keys = ["seed", "reached", "collided", "hit_trolley", "violation_steps", "personal_steps",
            "blocking_steps", "trolley_brake_steps", "closest", "time"]
    with open(ROOT / "results" / f"new_scenarios{suffix}_episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenarios", "robot"] + keys)
        for (set_name, name), runs in results.items():
            for r in runs:
                w.writerow([set_name, name] + [r[k] for k in keys])
    if hasattr(env, "close"):
        env.close()
    print(f"saved results/new_scenarios{suffix}.md and results/new_scenarios{suffix}_episodes.csv", flush=True)


if __name__ == "__main__":
    main()

r"""
Emergencies: at a random moment, a patient is rushed through on a trolley.

    .\.venv\Scripts\python.exe demo_emergency.py

Tests each robot on 200 emergency episodes, in 2D and 3D, and measures how long
it stood in the trolley's way and how long the trolley had to slow down for it.
The give-way robots are the avoiding planner plus a cost for being in the
trolley's path, switched on a set number of seconds before the trolley arrives.
Trying different numbers of seconds asks: when should the robot decide?
Saves results/emergency.md and three videos. Takes about 15 minutes.
"""

from pathlib import Path

from compare import cell
from corridor_env import CorridorEnv
from corridor_env_3d import CorridorEnv3D
from demo_2d import save_animation
from demo_3d import record_3d
from evaluate import run_episode, stats
from policies import get_policy, policy_avoid, policy_forward, policy_give_way
from safety import Shielded

ROOT = Path(__file__).parent
N_EPISODES = 200
LEAD_TIMES = [1, 2, 3, 4, 6]
VIDEO_LEAD_TIME = 3
METRICS = [("reached_pct", "Reaches goal", "%"), ("collided_pct", "Collides", "%"),
           ("hit_trolley_pct", "Hits the trolley", "%"), ("violated_pct", "Breaks 0.5 m limit", "%"),
           ("time_to_goal", "Time to goal", " s"), ("blocking_s", "In the trolley's way", " s"),
           ("trolley_wait_s", "Trolley slowed for robot", " s")]


def robots():
    """Each robot as (name, [one policy per run])."""
    yield "Forward (ignores people)", [policy_forward]
    yield "Forward + safety layer", [Shielded(policy_forward)]
    yield "Avoid (no emergency rule)", [policy_avoid]
    for t in LEAD_TIMES:
        yield f"Avoid + give way, decides {t} s ahead", [policy_give_way(t)]
    yield ("Learned + safety layer (0.5), trained without emergencies, 3 runs",
           [get_policy("shielded", seed) for seed in (0, 1, 2)])


def main():
    worlds = {"2D": CorridorEnv(emergencies=True), "3D": CorridorEnv3D(emergencies=True)}
    rows = []
    for name, runs in robots():
        for label, world in worlds.items():
            results = [stats([run_episode(world, p, s) for s in range(N_EPISODES)]) for p in runs]
            rows.append((name, label, {key: [r[key] for r in results] for key, _, _ in METRICS}))
        print("tested", name, flush=True)

    lines = ["| Robot | World | " + " | ".join(label for _, label, _ in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for name, world, values in rows:
        lines.append(f"| {name} | {world} | " + " | ".join(cell(values[k], u) for k, _, u in METRICS) + " |")
    table = "\n".join(lines)
    print(table)
    (ROOT / "results" / "emergency.md").write_text(table + "\n", encoding="utf-8")

    # videos of one episode where the plain avoiding robot gets in the way and the give-way one doesn't
    env2d, give_way = worlds["2D"], policy_give_way(VIDEO_LEAD_TIME)
    seed = 0
    for s in range(100):
        plain, early = run_episode(env2d, policy_avoid, s), run_episode(env2d, give_way, s)
        if plain["blocking_steps"] >= 15 and early["blocking_steps"] <= 3 and not early["collided"]:
            seed = s
            break
    for policy, title, filename in [(policy_avoid, "avoid, no emergency rule", "emergency_avoid.gif"),
                                    (give_way, f"give way, decides {VIDEO_LEAD_TIME} s ahead",
                                     "emergency_give_way.gif")]:
        save_animation(run_episode(env2d, policy, seed, record=True)["frames"],
                       ROOT / "results" / filename, title)
    record_3d(worlds["3D"], give_way, seed, ROOT / "results" / "3d_emergency_give_way.gif",
              f"give way, decides {VIDEO_LEAD_TIME} s ahead, 3D")
    worlds["3D"].close()
    print(f"saved emergency videos (episode {seed})", flush=True)


if __name__ == "__main__":
    main()

r"""
2D vs 3D: run the same hand-written robots in both worlds and compare.

The 3D robot has mass and limited motor force, so it cannot stop instantly.
A robot that is safe in 2D may not be safe in 3D. That difference is a
small part of the gap between simulation and a real robot.

    .\.venv\Scripts\python.exe demo_3d.py

Outputs go to results/.
"""

from pathlib import Path

from PIL import Image, ImageDraw

from corridor_env import DT, HARD_LIMIT, CorridorEnv
from corridor_env_3d import CorridorEnv3D
from evaluate import run_episode, summarise
from policies import policy_avoid, policy_cautious, policy_forward

RESULTS = Path(__file__).parent / "results"
N_EPISODES = 200


def record_3d(env, policy, seed, path, title):
    """Run one 3D episode and save it as a GIF with a caption on each frame."""
    obs, info = env.reset(seed=seed)
    frames, dists = [], []
    while True:
        dists.append(info["min_dist"])
        img = Image.fromarray(env.render_frame(480, 270))
        draw = ImageDraw.Draw(img)
        broken = info["min_dist"] < HARD_LIMIT
        text = f"{title}   t = {env.steps * DT:4.1f} s   closest = {info['min_dist']:.2f} m"
        draw.text((8, 6), text + ("   LIMIT BROKEN" if broken else ""),
                  fill=(200, 0, 0) if broken else (0, 0, 0))
        frames.append(img)
        obs, reward, terminated, truncated, info = env.step(policy(env, obs))
        if terminated or truncated:
            break
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    return frames, dists


def main():
    RESULTS.mkdir(exist_ok=True)
    worlds = {"2D": CorridorEnv(), "3D": CorridorEnv3D()}
    policies = {"forward": policy_forward, "cautious": policy_cautious, "avoid": policy_avoid}

    results = {}
    for pname, policy in policies.items():
        for wname, env in worlds.items():
            results[pname, wname] = [run_episode(env, policy, s) for s in range(N_EPISODES)]
            summarise(f"{pname}-{wname}", results[pname, wname])

    for pname in policies:
        gap = [s for s in range(N_EPISODES)
               if results[pname, "2D"][s]["violation_steps"] == 0
               and results[pname, "3D"][s]["violation_steps"] > 0]
        print(f"{pname}: safe in 2D but broke the limit in 3D in {len(gap)} of {N_EPISODES} episodes")

    # film the avoiding robot in 3D, in an episode that shows the gap if there is one
    gap = [s for s in range(N_EPISODES)
           if results["avoid", "2D"][s]["violation_steps"] == 0
           and results["avoid", "3D"][s]["violation_steps"] > 0]
    seed = gap[0] if gap else 0
    frames, dists = record_3d(worlds["3D"], policy_avoid, seed, RESULTS / "3d_avoid.gif",
                              "avoiding robot, 3D")
    frames[dists.index(min(dists))].save(RESULTS / "3d_frame.png")   # the closest moment
    print(f"saved {RESULTS / '3d_avoid.gif'} (episode {seed}) and 3d_frame.png")
    worlds["3D"].close()


if __name__ == "__main__":
    main()

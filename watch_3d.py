r"""
Watch the 3D corridor live in MuJoCo's viewer.

    .\.venv\Scripts\python.exe watch_3d.py               # avoiding robot
    .\.venv\Scripts\python.exe watch_3d.py forward       # always-forward robot
    .\.venv\Scripts\python.exe watch_3d.py cautious 12   # cautious robot, from episode 12
    .\.venv\Scripts\python.exe watch_3d.py learned       # trained robot, no safety layer
    .\.venv\Scripts\python.exe watch_3d.py shielded      # trained robot + safety layer
    .\.venv\Scripts\python.exe watch_3d.py giveway emergency   # with an emergency trolley

People: grey walk towards the robot, blue-grey walk the same way (slower),
white stands by a wall.

In the window: drag to rotate, right-drag to move, scroll to zoom.
The red ring turns solid whenever the 0.5 m limit is broken.
A new episode starts by itself. Close the window to stop.
"""

import sys
import time

import mujoco
import mujoco.viewer

from corridor_env import DT, WIDTH
from corridor_env_3d import CorridorEnv3D
from policies import get_policy

RING_OK = (1.0, 0.0, 0.0, 0.3)
RING_BROKEN = (1.0, 0.0, 0.0, 0.9)


def main():
    args = [a for a in sys.argv[1:] if a != "emergency"]
    name = args[0] if args else "avoid"
    seed = int(args[1]) if len(args) > 1 else 0
    policy = get_policy(name)

    env = CorridorEnv3D(emergencies="emergency" in sys.argv)
    ring = env.model.geom("limit_ring").id
    obs, info = env.reset(seed=seed)
    closest, broken_steps = info["min_dist"], 0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        # the viewer draws from its own thread, so change the scene only under its lock
        with viewer.lock():
            viewer.cam.lookat[:] = (5.0, WIDTH / 2, 0.0)   # roughly the same view as the videos
            viewer.cam.distance = 10.0
            viewer.cam.azimuth = 90.0
            viewer.cam.elevation = -45.0
        print(f"robot: {name}, starting at episode {seed}. Close the window to stop.")

        while viewer.is_running():
            tick = time.time()
            with viewer.lock():
                obs, reward, terminated, truncated, info = env.step(policy(env, obs))
                env.model.geom_rgba[ring] = RING_BROKEN if info["hard_violation"] else RING_OK
            closest = min(closest, info["min_dist"])
            broken_steps += info["hard_violation"]
            viewer.sync()

            if terminated or truncated:
                outcome = "collided" if info["collided"] else (
                    "reached the goal" if info["reached_goal"] else "ran out of time")
                print(f"episode {seed}: {outcome} in {env.steps * DT:.1f} s, closest person "
                      f"{closest:.2f} m, limit broken for {broken_steps * DT:.1f} s")
                time.sleep(1.0)   # short pause so the end is visible
                seed += 1
                with viewer.lock():
                    obs, info = env.reset(seed=seed)
                    env.model.geom_rgba[ring] = RING_OK
                closest, broken_steps = info["min_dist"], 0

            time.sleep(max(0.0, DT - (time.time() - tick)))   # play in real time


if __name__ == "__main__":
    main()

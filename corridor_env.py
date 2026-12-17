"""
Corridor world for the safe-corridor mini project.

A robot starts at the left end of a 10 m x 3 m hospital-style corridor and has
to reach the right end. Six people share it: three walk towards the robot, two
walk the same way but slower (so the robot has to overtake), and one stands by
a wall. Everything is 2D, seen from above, and all distances are measured
between centres, in metres.

People move with a simplified social force model (Helbing and Molnar, 1995):
each person is pulled towards their own walking speed and pushed away from
walls, other people and the robot, more by what is in front of them than
behind. When someone is right in their way, they also step to one side.

With emergencies=True, a patient is also rushed through on a trolley at a
random moment, from either end. The trolley keeps to the middle of the
corridor, people hurry to the side, and staff only slow down if something is
in the way. A robot that stays in the trolley's path is an obstacle, even if
it is standing still.

The robot learns by trial and error. This file only defines the world: what
the robot sees, what it can do, how people move and how it is scored.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Corridor and timing
LENGTH = 10.0           # corridor length (m)
WIDTH = 3.0             # corridor width (m)
GOAL_X = LENGTH - 0.5   # the robot has arrived once it passes this x
DT = 0.1                # seconds per step
MAX_STEPS = 300         # 30 s per episode, then it is cut off

# Distances (between centres)
BODY_RADIUS = 0.15      # robot and people are circles this big
COLLISION_DIST = 2 * BODY_RADIUS  # 0.3 m: bodies touch
HARD_LIMIT = 0.5        # the "clinician-set" limit the robot must never break
COMFORT_DIST = 1.2      # personal space: getting closer costs reward

# Who is in the corridor (the pattern repeats if there are more than six people)
ROLE_PATTERN = ["oncoming", "oncoming", "oncoming", "same-way", "same-way", "standing"]
ROLE_COLOURS = {"oncoming": (0.55, 0.55, 0.55), "same-way": (0.35, 0.45, 0.6),
                "standing": (0.95, 0.95, 0.95)}
N_OBSERVED = 4          # the robot sees the 4 nearest people

# Social force settings (accelerations in m/s^2, distances in m)
TAU = 0.5               # how quickly people get back to their own walking speed (s)
PUSH_PEOPLE = 2.0       # push from another person when bodies touch
PUSH_ROBOT = 2.0        # push from the robot when bodies touch
PUSH_RANGE = 0.25       # how fast the push fades with distance
BEHIND_WEIGHT = 0.35    # reaction to someone behind, compared with in front (1.0)
SIDESTEP = 1.0          # sideways push when someone is right in their way
PUSH_WALL = 3.0
WALL_RANGE = 0.1

# Emergency trolley: a patient being rushed through (only with emergencies=True)
TROLLEY_HALF_LENGTH = 0.9   # m: a 1.8 m straight part; with its rounded ends, 2.5 m long including staff
TROLLEY_RADIUS = 0.35       # m: about 0.7 m wide
TROLLEY_SPEED = 1.8         # m/s when the way is clear
TROLLEY_BRAKE = 2.0         # m/s^2: how hard staff can slow it down
PATH_HALF_WIDTH = TROLLEY_RADIUS + BODY_RADIUS + 0.2   # the strip it needs, with a margin
PATH_AHEAD = 5.0            # m of corridor ahead of the trolley that should be clear
PUSH_TROLLEY = 4.0          # how strongly people are pushed away by it

# The robot's moves: (forward speed, sideways speed) in m/s. +y is left.
ACTIONS = [
    (1.0, 0.0),    # 0 forward
    (0.7, 0.5),    # 1 forward and left
    (0.7, -0.5),   # 2 forward and right
    (0.3, 0.0),    # 3 slow forward
    (0.0, 0.0),    # 4 stop
    (0.0, 0.5),    # 5 step left
    (0.0, -0.5),   # 6 step right
]
ACTION_NAMES = ["forward", "fwd-left", "fwd-right", "slow", "stop", "left", "right"]


def role_of(i):
    return ROLE_PATTERN[i % len(ROLE_PATTERN)]


class CorridorEnv(gym.Env):
    """Robot walks right through a busy corridor. Gymnasium interface."""

    metadata = {"render_modes": []}

    def __init__(self, n_people=6, emergencies=False, blocking_cost=0.0):
        super().__init__()
        self.n_people = n_people
        self.emergencies = emergencies
        self.blocking_cost = blocking_cost   # reward cost per step spent in the trolley's way (0 in every result here)
        self.roles = [role_of(i) for i in range(n_people)]
        self.action_space = spaces.Discrete(len(ACTIONS))
        # robot (x, y, vx, vy) + the nearest people, nearest first: (dx, dy, vx, vy),
        # + with emergencies, the trolley: (in corridor?, dx, dy, vx, vy).
        # every feature is scaled to stay well inside +-5
        obs_dim = 4 + 4 * N_OBSERVED + (5 if emergencies else 0)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.robot = np.array([0.5, WIDTH / 2])
        self.robot_vel = np.zeros(2)
        n = self.n_people
        self.people = np.zeros((n, 2))
        self.people_vel = np.zeros((n, 2))
        self.people_speed = np.zeros(n)   # each person's preferred walking speed
        self.people_dir = np.zeros(n)     # +1 walks right, -1 walks left, 0 stands
        self.people_side = np.zeros(n)    # which way they dodge when it's a tie
        for i in range(n):
            for _ in range(100):           # find a free spot
                self._spawn_person(i, at_start=True)
                clear_robot = np.linalg.norm(self.people[i] - self.robot) > 2.0
                clear_people = all(np.linalg.norm(self.people[i] - self.people[j]) > 0.8
                                   for j in range(i))
                if clear_robot and clear_people:
                    break

        # the trolley waits out of sight; with emergencies, it comes in at a random moment
        self.trolley = np.array([-50.0, WIDTH / 2])
        self.trolley_vel = np.zeros(2)
        self.trolley_active = False
        self.trolley_done = not self.emergencies
        self.trolley_dir, self.trolley_lane, self.trolley_start = 1.0, WIDTH / 2, np.inf
        if self.emergencies:
            self.trolley_start = self.np_random.uniform(2.0, 10.0)
            self.trolley_dir = float(self.np_random.choice([-1.0, 1.0]))
            self.trolley_lane = WIDTH / 2 + self.np_random.uniform(-0.2, 0.2)
        self.trolley_braking_for_robot = False

        min_dist = float(self._distances().min())
        return self._obs(), self._info(min_dist)

    # ------------------------------------------------------------------- step
    def step(self, action):
        self.steps += 1
        old_x = self.robot[0]

        self._move_robot(action)
        self._move_trolley()
        self._move_people()

        d = self._distances()
        min_dist = float(d.min())
        info = self._info(min_dist)

        # reward: progress to the right, a small cost per step,
        # a cost for entering anyone's personal space, and end bonuses
        reward = (self.robot[0] - old_x) - 0.01
        reward -= 0.1 * np.clip(COMFORT_DIST - d, 0.0, None).sum()
        reward -= self.blocking_cost * (info["blocking"] + info["trolley_braking_for_robot"])
        if info["reached_goal"]:
            reward += 10.0
        if info["collided"]:
            reward -= 10.0

        terminated = info["reached_goal"] or info["collided"]
        truncated = (self.steps >= MAX_STEPS) and not terminated
        return self._obs(), float(reward), terminated, truncated, info

    # ---------------------------------------------------------------- robot
    def _move_robot(self, action):
        """2D: the robot has no mass, so it reaches the chosen speed at once.
        The 3D world replaces this with real physics."""
        self.robot_vel = np.array(ACTIONS[int(action)], dtype=float)
        self.robot = self.robot + self.robot_vel * DT
        self.robot[0] = np.clip(self.robot[0], 0.0, LENGTH)
        self.robot[1] = np.clip(self.robot[1], BODY_RADIUS, WIDTH - BODY_RADIUS)

    # -------------------------------------------------------------- trolley
    def _move_trolley(self):
        """The trolley comes in at its start time, keeps to its lane and only
        slows down when something is in its way."""
        self.trolley_braking_for_robot = False
        if not self.trolley_active:
            if self.trolley_done or self.steps * DT < self.trolley_start:
                return
            self.trolley_active = True
            start_x = -1.5 if self.trolley_dir > 0 else LENGTH + 1.5
            self.trolley = np.array([start_x, self.trolley_lane])
            self.trolley_vel = np.array([self.trolley_dir * TROLLEY_SPEED, 0.0])

        speed = abs(self.trolley_vel[0])
        front = self.trolley[0] + self.trolley_dir * TROLLEY_HALF_LENGTH
        look = speed ** 2 / (2 * TROLLEY_BRAKE) + 1.0          # stopping distance plus 1 m
        bodies = np.vstack([self.robot, self.people])
        ahead = (bodies[:, 0] - front) * self.trolley_dir
        in_lane = np.abs(bodies[:, 1] - self.trolley_lane) < TROLLEY_RADIUS + BODY_RADIUS + 0.05
        in_way = (ahead > 0) & (ahead < look) & in_lane
        if in_way.any():
            speed = max(0.0, speed - TROLLEY_BRAKE * DT)
            self.trolley_braking_for_robot = bool(in_way[0])
        else:
            speed = min(TROLLEY_SPEED, speed + 1.0 * DT)
        self.trolley_vel = np.array([self.trolley_dir * speed, 0.0])
        self.trolley = self.trolley + self.trolley_vel * DT

        gone = (self.trolley[0] > LENGTH + 2.5) if self.trolley_dir > 0 else (self.trolley[0] < -2.5)
        if gone:
            self.trolley_active, self.trolley_done = False, True
            self.trolley = np.array([-50.0, WIDTH / 2])
            self.trolley_vel = np.zeros(2)

    def _trolley_gap(self, point):
        """Distance from a body's edge to the trolley's edge (below 0: touching)."""
        dx = np.clip(point[0] - self.trolley[0], -TROLLEY_HALF_LENGTH, TROLLEY_HALF_LENGTH)
        closest = np.array([self.trolley[0] + dx, self.trolley[1]])
        return float(np.linalg.norm(point - closest)) - TROLLEY_RADIUS - BODY_RADIUS

    def _in_trolley_path(self, point):
        """Is this body in the strip the trolley needs, in front of it?"""
        if not self.trolley_active:
            return False
        front = self.trolley[0] + self.trolley_dir * TROLLEY_HALF_LENGTH
        ahead = (point[0] - front) * self.trolley_dir
        return bool(0.0 < ahead < PATH_AHEAD and abs(point[1] - self.trolley_lane) < PATH_HALF_WIDTH)

    def obstacles(self):
        """Everything the robot must keep clear of: people, plus five points along
        the trolley while it is in the corridor. Returns positions, velocities and
        how much bigger than a person each one is."""
        if not self.trolley_active:
            return self.people, self.people_vel, np.zeros(self.n_people)
        offsets = np.linspace(-TROLLEY_HALF_LENGTH, TROLLEY_HALF_LENGTH, 5)
        points = np.stack([self.trolley[0] + offsets, np.full(5, self.trolley[1])], axis=1)
        pos = np.vstack([self.people, points])
        vel = np.vstack([self.people_vel, np.tile(self.trolley_vel, (5, 1))])
        extra = np.concatenate([np.zeros(self.n_people), np.full(5, TROLLEY_RADIUS - BODY_RADIUS)])
        return pos, vel, extra

    # --------------------------------------------------------------- people
    def _spawn_person(self, i, at_start=False):
        """Place person i. At the start people are spread along the corridor;
        later, walkers come back in from the end they walk in from."""
        role, rng = self.roles[i], self.np_random
        if role == "standing":
            x = rng.uniform(3.0, 8.0)
            y = 0.45 if rng.random() < 0.5 else WIDTH - 0.45
            speed, direction = 0.0, 0.0
        elif role == "oncoming":
            x = rng.uniform(3.0, LENGTH) if at_start else LENGTH + 0.5
            y = rng.uniform(0.3, WIDTH - 0.3)
            speed, direction = rng.uniform(0.8, 1.3), -1.0
        else:  # same-way: slower than the robot, so it has to overtake
            x = rng.uniform(2.0, 7.0) if at_start else -0.5
            y = rng.uniform(0.3, WIDTH - 0.3)
            speed, direction = rng.uniform(0.5, 0.9), 1.0
        self.people[i] = (x, y)
        self.people_speed[i] = speed
        self.people_dir[i] = direction
        self.people_vel[i] = (direction * speed, 0.0)
        self.people_side[i] = rng.choice([-1.0, 1.0])

    def _move_people(self):
        """One step of the social force model, for everyone at once."""
        n = self.n_people
        desired = np.stack([self.people_dir * self.people_speed, np.zeros(n)], axis=1)
        acc = (desired - self.people_vel) / TAU                    # back to own speed

        # pushes from everyone else, the robot included (it is the last "other")
        others = np.vstack([self.people, self.robot])
        diff = self.people[:, None, :] - others[None, :, :]        # (n, n+1, 2): other -> me
        dist = np.linalg.norm(diff, axis=2)
        dist[np.arange(n), np.arange(n)] = np.inf                   # nobody pushes themselves
        unit = diff / np.maximum(dist, 1e-9)[..., None]
        heading = np.stack([self.people_dir, np.zeros(n)], axis=1)
        in_front = -(unit * heading[:, None, :]).sum(axis=2)        # +1 straight ahead, -1 behind
        weight = np.where(self.people_dir[:, None] != 0,
                          BEHIND_WEIGHT + (1 - BEHIND_WEIGHT) * (1 + in_front) / 2, 1.0)
        strength = np.full(n + 1, PUSH_PEOPLE)
        strength[n] = PUSH_ROBOT
        push = strength * np.exp((COLLISION_DIST - dist) / PUSH_RANGE) * weight
        acc += (push[..., None] * unit).sum(axis=1)

        # step aside when someone is right in the way (within 2 m ahead, in line)
        dy = diff[..., 1]
        ahead = -diff[..., 0] * self.people_dir[:, None]
        in_way = (ahead > 0) & (ahead < 2.0) & (np.abs(dy) < 0.6) & (self.people_dir[:, None] != 0)
        side = np.where(np.abs(dy) > 0.05, np.sign(dy), self.people_side[:, None])
        acc[:, 1] += SIDESTEP * (in_way * side).sum(axis=1)

        # an emergency trolley pushes people away, and they hurry out of its path
        if self.trolley_active:
            dx = np.clip(self.people[:, 0] - self.trolley[0], -TROLLEY_HALF_LENGTH, TROLLEY_HALF_LENGTH)
            closest = np.stack([self.trolley[0] + dx, np.full(n, self.trolley[1])], axis=1)
            diff_t = self.people - closest
            dist_t = np.linalg.norm(diff_t, axis=1)
            unit_t = diff_t / np.maximum(dist_t, 1e-9)[:, None]
            acc += (PUSH_TROLLEY * np.exp((TROLLEY_RADIUS + BODY_RADIUS - dist_t) / PUSH_RANGE))[:, None] * unit_t
            front = self.trolley[0] + self.trolley_dir * TROLLEY_HALF_LENGTH
            ahead_t = (self.people[:, 0] - front) * self.trolley_dir
            in_path = (ahead_t > 0) & (ahead_t < 6.0) & (np.abs(self.people[:, 1] - self.trolley_lane) < PATH_HALF_WIDTH)
            away = np.where(self.people[:, 1] >= self.trolley_lane, 1.0, -1.0)
            acc[:, 1] += 2.0 * SIDESTEP * in_path * away

        # walls, and a little randomness
        y = self.people[:, 1]
        acc[:, 1] += PUSH_WALL * (np.exp((BODY_RADIUS - y) / WALL_RANGE)
                                  - np.exp((BODY_RADIUS - (WIDTH - y)) / WALL_RANGE))
        acc += self.np_random.normal(0.0, 0.1, size=(n, 2))

        # move, with a speed cap
        vel = self.people_vel + acc * DT
        cap = np.maximum(1.3 * self.people_speed, 0.5)
        speed = np.linalg.norm(vel, axis=1)
        vel *= np.minimum(1.0, cap / np.maximum(speed, 1e-9))[:, None]
        self.people_vel = vel
        self.people = self.people + vel * DT
        self.people[:, 1] = np.clip(self.people[:, 1], BODY_RADIUS, WIDTH - BODY_RADIUS)

        # walkers who leave the corridor come back in from their own end
        for i in range(n):
            gone_left = self.people_dir[i] < 0 and self.people[i, 0] < -0.5
            gone_right = self.people_dir[i] > 0 and self.people[i, 0] > LENGTH + 0.5
            if gone_left or gone_right:
                self._spawn_person(i)

    # --------------------------------------------------------------- helpers
    def _distances(self):
        return np.linalg.norm(self.people - self.robot, axis=1)

    def _obs(self):
        nearest = np.argsort(self._distances())[:N_OBSERVED]
        feats = [self.robot[0] / LENGTH, self.robot[1] / WIDTH, *self.robot_vel]
        for i in nearest:
            dx, dy = self.people[i] - self.robot
            feats += [dx / 5.0, dy / 2.0, *self.people_vel[i]]
        feats += [2.0, 0.0, 0.0, 0.0] * (N_OBSERVED - len(nearest))   # fewer people: "far away"
        if self.emergencies:
            if self.trolley_active:
                dx, dy = self.trolley - self.robot
                feats += [1.0, dx / 5.0, dy / 2.0, *self.trolley_vel]
            else:
                feats += [0.0, 2.0, 0.0, 0.0, 0.0]
        return np.array(feats, dtype=np.float32)

    def _info(self, min_dist):
        hit_trolley = self.trolley_active and self._trolley_gap(self.robot) < 0
        return {
            "min_dist": min_dist,
            "hard_violation": min_dist < HARD_LIMIT,
            "reached_goal": bool(self.robot[0] >= GOAL_X),
            "collided": bool(min_dist < COLLISION_DIST or hit_trolley),
            "hit_trolley": bool(hit_trolley),
            "emergency": self.trolley_active,
            "blocking": self._in_trolley_path(self.robot),
            "trolley_braking_for_robot": self.trolley_braking_for_robot,
        }

    def snapshot(self):
        """A copy of the current state, for drawing later."""
        return {
            "robot": self.robot.copy(),
            "people": self.people.copy(),
            "people_vel": self.people_vel.copy(),
            "roles": self.roles,
            "step": self.steps,
            "min_dist": float(self._distances().min()),
            "trolley": self.trolley.copy(),
            "trolley_active": self.trolley_active,
            "trolley_dir": self.trolley_dir,
            "trolley_lane": self.trolley_lane,
            "blocking": self._in_trolley_path(self.robot),
        }


def draw(ax, snap, title=""):
    """Draw one snapshot: corridor, goal, trolley and its path, robot with its
    limit rings, people."""
    import matplotlib.patches as mp

    ax.clear()
    ax.set_xlim(-0.3, LENGTH + 0.3)
    ax.set_ylim(-0.3, WIDTH + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(mp.Rectangle((0, 0), LENGTH, WIDTH, fill=False, lw=2, color="0.3"))
    ax.axvline(GOAL_X, color="green", ls="--", lw=1)

    if snap.get("trolley_active"):
        tx, ty = snap["trolley"]
        direction, lane = snap["trolley_dir"], snap["trolley_lane"]
        front = tx + direction * TROLLEY_HALF_LENGTH
        start = front if direction > 0 else front - PATH_AHEAD
        ax.add_patch(mp.Rectangle((start, lane - PATH_HALF_WIDTH), PATH_AHEAD, 2 * PATH_HALF_WIDTH,
                                  color="red", alpha=0.08, lw=0))
        ax.add_patch(mp.FancyBboxPatch((tx - TROLLEY_HALF_LENGTH, ty - TROLLEY_RADIUS),
                                       2 * TROLLEY_HALF_LENGTH, 2 * TROLLEY_RADIUS,
                                       boxstyle="round,pad=0,rounding_size=0.3", color="tab:red"))

    rx, ry = snap["robot"]
    ax.add_patch(mp.Circle((rx, ry), COMFORT_DIST, fill=False, ls=":", color="orange"))
    ax.add_patch(mp.Circle((rx, ry), HARD_LIMIT, fill=False, ls="--", color="red"))
    ax.add_patch(mp.Circle((rx, ry), BODY_RADIUS, color="tab:blue"))

    for (px, py), (vx, vy), role in zip(snap["people"], snap["people_vel"], snap["roles"]):
        if -0.3 <= px <= LENGTH + 0.3:
            ax.add_patch(mp.Circle((px, py), BODY_RADIUS, facecolor=ROLE_COLOURS[role],
                                   edgecolor="0.3", lw=0.8))
            if abs(vx) + abs(vy) > 0.05:
                ax.arrow(px, py, vx * 0.4, vy * 0.4, head_width=0.08, color="0.45")

    t = snap["step"] * DT
    notes = []
    if snap["min_dist"] < HARD_LIMIT:
        notes.append("LIMIT BROKEN")
    if snap.get("blocking"):
        notes.append("IN THE TROLLEY'S WAY")
    elif snap.get("trolley_active"):
        notes.append("emergency")
    ax.set_title(f"{title}  t = {t:4.1f} s   closest person = {snap['min_dist']:.2f} m  " + "  ".join(notes),
                 fontsize=9, color="red" if (notes and notes != ["emergency"]) else "black")

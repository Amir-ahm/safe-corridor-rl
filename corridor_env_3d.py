"""
3D version of the corridor, in MuJoCo.

Same corridor, same people, same scoring and the same interface as the 2D
world: it reuses all of it. The one real difference is the robot. Here it is
a 30 kg body pushed by motors with limited force, so it cannot start or stop
instantly. A robot trained in 2D can be tested here to see how much that gap
matters, which is a small version of the sim-to-real step.
"""

import mujoco
import numpy as np

from corridor_env import (ACTIONS, BODY_RADIUS, COMFORT_DIST, DT, GOAL_X, HARD_LIMIT,
                          LENGTH, PATH_AHEAD, PATH_HALF_WIDTH, ROLE_COLOURS, TROLLEY_HALF_LENGTH,
                          TROLLEY_RADIUS, WIDTH, CorridorEnv, role_of)

ROBOT_MASS = 30.0      # kg
MAX_FORCE = 45.0       # N per direction, so at most 1.5 m/s^2 of acceleration
PHYSICS_DT = 0.005     # MuJoCo's own time step
SUBSTEPS = round(DT / PHYSICS_DT)   # 20 physics steps per environment step
PERSON_HEIGHT = 1.7    # m


def build_xml(n_people, emergencies=False):
    """The scene: floor, two low walls, a goal line, the robot and the people,
    plus the emergency trolley and the strip ahead of it that should be clear."""
    def rgba(i):
        r, g, b = ROLE_COLOURS[role_of(i)]
        return f"{r} {g} {b} 1"

    people = "\n".join(
        f'<body name="person{i}" mocap="true" pos="{LENGTH + 1} 1 0">'
        f'<geom type="capsule" fromto="0 0 {BODY_RADIUS} 0 0 {PERSON_HEIGHT - BODY_RADIUS}" '
        f'size="{BODY_RADIUS}" rgba="{rgba(i)}" contype="0" conaffinity="0"/></body>'
        for i in range(n_people))
    no_contact = 'contype="0" conaffinity="0"'
    trolley = ""
    if emergencies:
        trolley = (
            f'<body name="trolley" mocap="true" pos="-50 {WIDTH / 2} 0">'
            f'<geom type="box" pos="0 0 0.45" size="{TROLLEY_HALF_LENGTH + TROLLEY_RADIUS} {TROLLEY_RADIUS} 0.45" '
            f'rgba=".85 .2 .2 1" {no_contact}/></body>\n'
            f'    <body name="trolley_path" mocap="true" pos="-50 {WIDTH / 2} 0">'
            f'<geom type="box" pos="0 0 0.004" size="{PATH_AHEAD / 2} {PATH_HALF_WIDTH} 0.002" '
            f'rgba="1 0 0 .15" {no_contact}/></body>')
    return f"""
<mujoco model="corridor">
  <option timestep="{PHYSICS_DT}"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient=".35 .35 .35" diffuse=".35 .35 .35"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".97 .97 1" rgb2=".8 .84 .92" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".88 .88 .88" rgb2=".78 .78 .78"
             width="300" height="300"/>
    <material name="floor" texture="grid" texrepeat="{LENGTH:.0f} {WIDTH:.0f}" specular="0.05"/>
  </asset>
  <worldbody>
    <light pos="{LENGTH / 2} {WIDTH / 2} 6" dir="0.3 0.3 -1" diffuse=".35 .35 .35" directional="true"
           castshadow="false"/>
    <camera name="overview" pos="{LENGTH / 2} {WIDTH / 2 - 6.5} 6.5" xyaxes="1 0 0 0 0.707 0.707" fovy="42"/>
    <geom type="plane" pos="{LENGTH / 2} {WIDTH / 2} 0" size="{LENGTH / 2 + 1} {WIDTH / 2 + 1} .1"
          material="floor" {no_contact}/>
    <geom name="wall_near" type="box" pos="{LENGTH / 2} -0.05 0.15" size="{LENGTH / 2} 0.05 0.15"
          rgba=".4 .4 .45 1"/>
    <geom name="wall_far" type="box" pos="{LENGTH / 2} {WIDTH + 0.05} 0.15" size="{LENGTH / 2} 0.05 0.15"
          rgba=".4 .4 .45 1"/>
    <geom name="goal" type="box" pos="{GOAL_X} {WIDTH / 2} 0.004" size="0.02 {WIDTH / 2} 0.004"
          rgba="0 .6 0 1" {no_contact}/>
    <body name="robot" pos="0 0 0">
      <joint name="x" type="slide" axis="1 0 0" range="0 {LENGTH}" limited="true" damping="1"/>
      <joint name="y" type="slide" axis="0 1 0" damping="1"/>
      <geom name="robot" type="cylinder" pos="0 0 0.36" size="{BODY_RADIUS} 0.35"
            mass="{ROBOT_MASS}" rgba=".1 .4 .9 1"/>
      <geom name="limit_ring" type="cylinder" pos="0 0 0.003" size="{HARD_LIMIT} 0.002" mass="0"
            rgba="1 0 0 .3" {no_contact}/>
      <geom name="comfort_ring" type="cylinder" pos="0 0 0.002" size="{COMFORT_DIST} 0.001" mass="0"
            rgba="1 .6 0 .15" {no_contact}/>
    </body>
    {people}
    {trolley}
  </worldbody>
  <actuator>
    <velocity name="vx" joint="x" kv="100" ctrllimited="true" ctrlrange="-1.5 1.5"
              forcelimited="true" forcerange="-{MAX_FORCE} {MAX_FORCE}"/>
    <velocity name="vy" joint="y" kv="100" ctrllimited="true" ctrlrange="-1.5 1.5"
              forcelimited="true" forcerange="-{MAX_FORCE} {MAX_FORCE}"/>
  </actuator>
</mujoco>"""


class CorridorEnv3D(CorridorEnv):
    """The 2D corridor with a physical robot. People are moved by the same
    code as in 2D and only shown in MuJoCo (they have no physical contact)."""

    def __init__(self, n_people=6, emergencies=False, blocking_cost=0.0):
        super().__init__(n_people, emergencies, blocking_cost)
        self.model = mujoco.MjModel.from_xml_string(build_xml(n_people, emergencies))
        self.data = mujoco.MjData(self.model)
        self._renderer = None
        if emergencies:
            self._trolley_id = self.model.body("trolley").mocapid[0]
            self._path_id = self.model.body("trolley_path").mocapid[0]

    def reset(self, seed=None, options=None):
        mujoco.mj_resetData(self.model, self.data)
        obs, info = super().reset(seed=seed, options=options)
        self.data.qpos[:2] = self.robot
        mujoco.mj_forward(self.model, self.data)
        self._sync_people()
        return obs, info

    def _move_robot(self, action):
        """3D: ask the motors for the chosen speed. Mass and the force limit
        decide how quickly the robot actually gets there."""
        self.data.ctrl[:] = ACTIONS[int(action)]
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.robot = self.data.qpos[:2].copy()
        self.robot_vel = self.data.qvel[:2].copy()   # the real speed, not the request

    def _move_people(self):
        super()._move_people()
        self._sync_people()

    def _sync_people(self):
        for i, (x, y) in enumerate(self.people):
            self.data.mocap_pos[i] = (x, y, 0.0)
        if self.emergencies:
            self.data.mocap_pos[self._trolley_id] = (self.trolley[0], self.trolley[1], 0.0)
            if self.trolley_active:
                front = self.trolley[0] + self.trolley_dir * TROLLEY_HALF_LENGTH
                self.data.mocap_pos[self._path_id] = (front + self.trolley_dir * PATH_AHEAD / 2,
                                                      self.trolley_lane, 0.0)
            else:
                self.data.mocap_pos[self._path_id] = (-50.0, WIDTH / 2, 0.0)

    def render_frame(self, width=640, height=360):
        """An RGB image from the overview camera."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height, width)
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera="overview")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

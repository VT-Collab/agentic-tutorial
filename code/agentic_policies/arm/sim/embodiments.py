"""Robots for the MuJoCo world, from MuJoCo Menagerie (public/mujoco/<dir>/, see scripts/vendor_menagerie.py).

A robot file is attached into the scene under a prefix, so two copies can share one scene (bimanual).
Names in Arm (joints, actuators, bodies) are as in the robot's own XML; the world adds the prefix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Robot:
    dir: str                       # public/mujoco/<dir>
    xml: str                       # robot file inside it
    root: str                      # root body to attach
    prefix: str                    # e.g. "panda/"
    pos: tuple = (0.0, 0.0, 0.0)
    rpy: tuple = (0.0, 0.0, 0.0)
    key: str | None = "home"       # keyframe with the start pose


@dataclass
class Arm:
    name: str
    robot: int                     # index into Embodiment.robots
    joints: list[str]
    actuators: list[str]
    hand: str                      # body the tool point and held objects hang from
    tcp: tuple                     # tool point in the hand frame
    fingers: list[str]             # finger bodies: both must touch to hold
    gripper_actuator: str
    open_ctrl: float
    closed_ctrl: float
    finger_joints: list[str] = field(default_factory=list)
    finger_open: float = 0.04      # finger joint value when open / closed
    finger_closed: float = 0.0
    down_rpy: tuple = (math.pi, 0.0, 0.0)    # hand orientation that points the tool straight down
    home: tuple | None = None      # joint values; None: the robot file's keyframe
    gripper: str = "parallel"
    orient: bool = True
    max_width: float = 0.08


@dataclass
class Embodiment:
    name: str
    label: str
    robots: list[Robot]
    arms: list[Arm]
    tabletop: bool = True
    kind: str = "arm"
    tint: str | None = None
    table_front: float = -0.6      # x of the table edge nearest the robot
    floor_z: float = -0.75
    scene_offset: tuple = (0.0, 0.0)
    extra: dict = field(default_factory=dict)


def _panda(prefix="panda/", pos=(-0.45, 0.0, 0.0), name="arm", rpy=(0.0, 0.0, 0.0)):
    return Robot("franka_emika_panda", "panda.xml", "link0", prefix, pos, rpy), Arm(
        name=name, robot=0, joints=[f"joint{i}" for i in range(1, 8)], actuators=[f"actuator{i}" for i in range(1, 8)],
        hand="hand", tcp=(0.0, 0.0, 0.1034), fingers=["left_finger", "right_finger"],
        gripper_actuator="actuator8", open_ctrl=255.0, closed_ctrl=0.0, finger_joints=["finger_joint1", "finger_joint2"],
        home=(0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785))       # same as the PyBullet showcase


_r, _a = _panda()
EMBODIMENTS = {
    "panda": Embodiment("panda", "Franka Panda", robots=[_r], arms=[_a]),
}

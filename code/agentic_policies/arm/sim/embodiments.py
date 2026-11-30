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


def _piper(side: str, robot: int, home=None) -> Arm:
    return Arm(name=side, robot=robot, joints=[f"joint{i}" for i in range(1, 7)], actuators=[f"joint{i}" for i in range(1, 7)],
               hand="link6", tcp=(0.0, 0.0, 0.12), fingers=["link7", "link8"], gripper_actuator="gripper",
               open_ctrl=0.035, closed_ctrl=0.0, finger_joints=["joint7"], finger_open=0.035, finger_closed=0.0,
               max_width=0.07, home=home)


def _yam(side: str, robot: int, home=None) -> Arm:
    return Arm(name=side, robot=robot, joints=[f"joint{i}" for i in range(1, 7)], actuators=[f"joint{i}" for i in range(1, 7)],
               hand="link_6", tcp=(0.0, -0.042, 0.14), fingers=["lf_down", "rf_down"],
               gripper_actuator="gripper", open_ctrl=0.038, closed_ctrl=0.0, finger_joints=["left_finger"],
               finger_open=0.038, finger_closed=0.0, max_width=0.076, home=home)


def _aloha(side: str, robot: int, home=None) -> Arm:
    n = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
    return Arm(name=side, robot=robot, joints=[f"{side}/{j}" for j in n], actuators=[f"{side}/{j}" for j in n],
               hand=f"{side}/gripper_base", tcp=(0.0, 0.0, 0.096),
               fingers=[f"{side}/left_finger_link", f"{side}/right_finger_link"], gripper_actuator=f"{side}/gripper",
               open_ctrl=0.037, closed_ctrl=0.002, finger_joints=[f"{side}/left_finger"], finger_open=0.037,
               finger_closed=0.002, max_width=0.074, home=home)


# tool point 0.2-0.25 m from the base toward the table centre, 0.15-0.18 m up, pointing down (IK, random starts)
HOMES: dict[str, dict[str, tuple]] = {
    "piper": {"left": (-0.754, 1.433, -1.06, 0.0, 1.22, 0.0), "right": (0.731, 1.423, -1.065, 0.017, 1.22, 0.0)},
    "yam": {"left": (-0.811, 1.316, 1.347, -1.571, -0.027, 1.568), "right": (0.794, 1.329, 1.358, -1.571, 0.0, 1.571)},
    "aloha": {"left": (0.037, -0.51, 0.702, -0.001, 1.379, -1.571), "right": (-0.045, -0.51, 0.702, -0.001, 1.379, -1.571)},
}

_r, _a = _panda()
EMBODIMENTS = {
    "panda": Embodiment("panda", "Franka Panda", robots=[_r], arms=[_a]),
    "piper": Embodiment(
        "piper", "AgileX Piper (bimanual)", kind="bimanual",
        robots=[Robot("agilex_piper", "piper.xml", "base_link", "left/", (-0.25, 0.28, 0.0)),
                Robot("agilex_piper", "piper.xml", "base_link", "right/", (-0.25, -0.28, 0.0))],
        arms=[_piper("left", 0, HOMES.get("piper", {}).get("left")), _piper("right", 1, HOMES.get("piper", {}).get("right"))]),
    "yam": Embodiment(
        "yam", "I2RT YAM (bimanual)", kind="bimanual",
        robots=[Robot("i2rt_yam", "yam.xml", "arm", "left/", (-0.25, 0.305, 0.0)),
                Robot("i2rt_yam", "yam.xml", "arm", "right/", (-0.25, -0.305, 0.0))],
        arms=[_yam("left", 0, HOMES.get("yam", {}).get("left")), _yam("right", 1, HOMES.get("yam", {}).get("right"))]),
    "aloha": Embodiment(       # ALOHA's own layout: the two arms face each other across the table
        "aloha", "ALOHA (bimanual)", kind="bimanual",
        robots=[Robot("aloha", "aloha.xml", "left/base_link", "aL/", key=None),
                Robot("aloha", "aloha.xml", "right/base_link", "aR/", key=None)],
        arms=[_aloha("left", 0, HOMES.get("aloha", {}).get("left")), _aloha("right", 1, HOMES.get("aloha", {}).get("right"))]),
}

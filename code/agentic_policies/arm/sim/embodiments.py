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
    riser: tuple | None = None     # (body, height): mount that body higher, on a column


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
    gripper: str = "parallel"      # "parallel", or "hand": fingers curl and the object attaches (no finger contact)
    orient: bool = True            # False: position-only IK (the hand keeps a natural orientation)
    max_width: float = 0.08
    hand_actuators: list[str] = field(default_factory=list)   # a hand: every finger actuator, with these poses
    hand_open: tuple = ()
    hand_closed: tuple = ()
    no_collide: str | None = None  # body whose subtree passes through objects (a hand grasps by attaching)
    base_body: str | None = None   # where the arm starts, for "the nearest arm" (default: the robot's root)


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
    fixed_base: bool = False       # drop the root's free joint (a humanoid standing without a balance controller)
    base_joints: tuple = ()        # x, y, yaw joints of a base that drives (in the kitchen); added to fixed_base robots
    footprint: float = 0.3         # base radius for path planning
    base_height: float = 1.6       # planning ignores what is higher (a low base drives under a counter's overhang)
    standoff: float = 0.5          # base to target when parking to work on something
    gait: bool = False             # swing the legs while the base slides (cosmetic)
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


# tool point 0.2-0.25 m from the base toward the table center, 0.15-0.18 m up, pointing down (IK, random starts)
def _g1(side: str) -> Arm:
    s = 1 if side == "left" else -1
    hand = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
    return Arm(name=side, robot=0, joints=[f"{side}_{j}_joint" for j in (
                   "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")],
               actuators=[f"{side}_{j}_joint" for j in (
                   "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")],
               hand=f"{side}_wrist_yaw_link", tcp=(0.1, -0.03 * s, 0.0), fingers=[f"{side}_hand_thumb_2_link", f"{side}_hand_index_1_link"],
               gripper_actuator=f"{side}_hand_thumb_0_joint", open_ctrl=0.0, closed_ctrl=0.0, gripper="hand", orient=False,
               hand_actuators=[f"{side}_hand_{j}_joint" for j in hand], hand_open=(0.0,) * 7,
               hand_closed=(0.0, 0.6 * s, 1.0 * s, -1.0 * s, -1.0 * s, -1.0 * s, -1.0 * s),
               no_collide=f"{side}_wrist_roll_link", home=(0.2, 0.2 * s, 0.0, 1.28, 0.0, 0.0, 0.0), max_width=0.1,
               base_body=f"{side}_shoulder_pitch_link")


def _tidybot() -> Arm:
    return Arm(name="arm", robot=0, joints=[f"joint_{i}" for i in range(1, 8)], actuators=[f"joint_{i}" for i in range(1, 8)],
               hand="bracelet_link", tcp=(0.0, 0.0, -0.181525), fingers=["left_pad", "right_pad"],
               gripper_actuator="fingers_actuator", open_ctrl=0.0, closed_ctrl=255.0,
               finger_joints=["right_driver_joint", "left_driver_joint"], finger_open=0.0, finger_closed=0.8,
               down_rpy=(0.0, 0.0, 0.0), max_width=0.085, home=(0.0, 0.172, 3.142, -1.885, 0.0, -1.085, 1.571))   # tool 0.35 m ahead, 1 m up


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
    "g1": Embodiment(          # pelvis fixed at the table, sliding on the floor in the kitchen; the hands attach what they close on
        "g1", "Unitree G1 (humanoid)", kind="humanoid", fixed_base=True, table_front=-0.2, floor_z=-0.85,
        base_joints=("base_x", "base_y", "base_yaw"), footprint=0.2, standoff=0.25, gait=True,
        scene_offset=(-0.12, 0.0),     # its arms are short: the objects move toward it, the table is counter height
        robots=[Robot("unitree_g1", "g1_with_hands.xml", "pelvis", "g1/", (-0.36, 0.0, -0.85), key=None)],
        arms=[_g1("left"), _g1("right")]),
    "tidybot": Embodiment(     # Stanford TidyBot: a Kinova Gen3 with a Robotiq 2F-85 on a holonomic base
        "tidybot", "TidyBot (mobile)", kind="mobile", tabletop=False, footprint=0.38, standoff=0.5, base_height=0.4,
        base_joints=("joint_x", "joint_y", "joint_th"),
        # the arm on a riser: from the stock 0.335 m mount it can't point down at counter height (0.9 m)
        robots=[Robot("stanford_tidybot", "tidybot.xml", "base_link", "tb/", key=None, riser=("gen3/base_link", 0.4))],
        arms=[_tidybot()]),
}

"""Robot registry. Add an embodiment by adding an entry; the frontend needs no changes.

URDFs starting with "robots/" are in backend/assets (see scripts/vendor_robot.py); others are
relative to pybullet_data. Joints and links are referenced by name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

PI = math.pi


@dataclass(frozen=True)
class Body:
    urdf: str
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stand_on_floor: bool = False    # shift down so the lowest link touches the floor (humanoids)


@dataclass(frozen=True)
class Arm:
    name: str                        # "arm" for single-arm robots, else "left"/"right"
    joints: tuple[str, ...]
    ee_link: str
    body: int = 0                    # index into Embodiment.bodies
    home: tuple[float, ...] | None = None          # joint values, or solve IK to `ready`
    ready: tuple[float, float, float] | None = None
    gripper: str = "parallel"        # parallel | suction | hand
    fingers: tuple[tuple[str, float, float], ...] = ()   # (joint, open value, closed value)
    max_width: float = 0.08
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)   # grasp point in the ee link frame
    down_rpy: tuple[float, float, float] = (PI, 0.0, 0.0)       # ee orientation for a top grasp
    orient: bool = True              # False: IK on position only, posture pulled toward `home` (humanoid arms)
    contact_grasp: bool = True       # parallel grippers: hold only when both fingers touch the object.
                                     # False for models whose fingers have no collision geometry (YAM)
    ghost_links: tuple[str, ...] = ()   # links that don't collide (dexterous hands; grasps attach directly)


@dataclass(frozen=True)
class Embodiment:
    name: str
    label: str
    kind: str                        # arm | bimanual | humanoid
    bodies: tuple[Body, ...]
    arms: tuple[Arm, ...]
    nullspace_ik: bool = False       # pybullet's null-space IK keeps Panda/iiwa elbows tidy but misses targets on most arms
    table_front: float = -0.6        # x of the table edge nearest the robot
    floor_z: float = -0.75
    scene_offset: tuple[float, float] = (0.0, 0.0)   # shift scene objects toward short-reach robots
    mobile: bool = False             # base can drive (move_base / go_to)
    tabletop: bool = True            # offered in the tabletop scenes
    footprint: float = 0.3           # base radius for path planning
    standoff: float = 0.5            # base-to-target distance when parking to work on something
    tint: str | None = None          # one color for every robot mesh (CAD exports often carry debug colors)
    hide_links: tuple[str, ...] = ()  # links not drawn (e.g. a camera whose mount isn't modeled)
    extra: dict = field(default_factory=dict)


def _fingers(names, open_, closed):
    return tuple((n, open_, closed) for n in names)


def _g1_hand(side: str):
    s = 1 if side == "left" else -1
    j = f"{side}_hand_"
    return ((j + "thumb_0_joint", 0.0, 0.0), (j + "thumb_1_joint", 0.0, 0.6 * s),
            (j + "thumb_2_joint", 0.0, 1.2 * s), (j + "index_0_joint", 0.0, -1.2 * s),
            (j + "index_1_joint", 0.0, -1.2 * s), (j + "middle_0_joint", 0.0, -1.2 * s),
            (j + "middle_1_joint", 0.0, -1.2 * s))


def _g1_arm(side: str) -> Arm:
    s = 1 if side == "left" else -1
    j = f"{side}_"
    return Arm(
        name=side, ee_link=f"{side}_hand_palm_link", gripper="hand", fingers=_g1_hand(side),
        joints=tuple(j + n for n in ("shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint",
                                     "elbow_joint", "wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint")),
        # upper arm slightly out, forearm forward, palm turned down
        home=(0.0, 0.2 * s, 0.0, 0.2, 1.4 * s, 0.0, 0.0), orient=False,
        tcp_offset=(0.095, -0.05 * s, 0.0),
        ghost_links=tuple(f"{side}_hand_{n}_link" for n in ("palm", "thumb_0", "thumb_1", "thumb_2", "index_0",
                                                             "index_1", "middle_0", "middle_1"))
        + tuple(f"{side}_{n}_link" for n in ("wrist_roll", "wrist_pitch", "wrist_yaw", "elbow",
                                             "shoulder_yaw", "shoulder_roll")),
    )


EMBODIMENTS = {
    e.name: e
    for e in [
        Embodiment(
            name="panda", label="Franka Panda", kind="arm", nullspace_ik=True,
            bodies=(Body("franka_panda/panda.urdf", pos=(-0.45, 0, 0)),),
            arms=(Arm("arm", joints=tuple(f"panda_joint{i}" for i in range(1, 8)), ee_link="panda_grasptarget",
                      home=(0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785),
                      fingers=_fingers(("panda_finger_joint1", "panda_finger_joint2"), 0.04, 0.0)),),
        ),
        Embodiment(
            name="xarm6", label="UFactory xArm6", kind="arm",
            bodies=(Body("xarm/xarm6_with_gripper.urdf", pos=(-0.45, 0, 0)),),
            arms=(Arm("arm", joints=tuple(f"joint{i}" for i in range(1, 7)), ee_link="xarm_gripper_base_link",
                      home=(0.0, -0.4, -0.6, 0.0, 1.0, 0.0), tcp_offset=(0.0, 0.0, 0.172),
                      fingers=_fingers(("drive_joint", "left_finger_joint", "left_inner_knuckle_joint",
                                        "right_outer_knuckle_joint", "right_finger_joint",
                                        "right_inner_knuckle_joint"), 0.0, 0.85)),),
        ),
        Embodiment(
            name="iiwa", label="KUKA iiwa (suction)", kind="arm", nullspace_ik=True,
            bodies=(Body("kuka_iiwa/model.urdf", pos=(-0.55, 0, 0)),),
            arms=(Arm("arm", joints=tuple(f"lbr_iiwa_joint_{i}" for i in range(1, 8)), ee_link="lbr_iiwa_link_7",
                      home=(0.0, 0.5, 0.0, -1.5, 0.0, 1.1, 0.0), gripper="suction", tcp_offset=(0.0, 0.0, 0.045)),),
        ),
        Embodiment(
            name="yam", label="I2RT YAM (bimanual)", kind="bimanual", tint="#3d4045", hide_links=("top_camera",),
            # station URDF: left arm at its origin, right arm 0.61 m to its right
            bodies=(Body("robots/yam_bimanual/yam_bimanual.urdf", pos=(-0.25, 0.305, 0)),),
            arms=tuple(
                Arm(side, joints=tuple(f"{side}_joint{i}" for i in range(1, 7)), ee_link=f"{side}_gripper",
                    fingers=_fingers((f"{side}_joint7", f"{side}_joint8"), 0.047, 0.0), max_width=0.094,
                    tcp_offset=(0.0, 0.0, 0.09), ready=(-0.05, 0.2 * s, 0.2), contact_grasp=False,
                    down_rpy=(PI, 0.0, PI if side == "left" else 0.0))   # mirror the wrist cameras
                for side, s in (("left", 1), ("right", -1))),
        ),
        Embodiment(
            name="piper", label="AgileX Piper (bimanual)", kind="bimanual", tint="#3d4045",
            bodies=(Body("robots/piper/piper.urdf", pos=(-0.25, 0.28, 0)),
                    Body("robots/piper/piper.urdf", pos=(-0.25, -0.28, 0))),
            arms=tuple(
                Arm(side, body=b, joints=tuple(f"joint{i}" for i in range(1, 7)), ee_link="gripper_base",
                    fingers=(("joint7", 0.035, 0.0), ("joint8", -0.035, 0.0)), max_width=0.07,
                    tcp_offset=(0.0, 0.0, 0.12), ready=(-0.05, 0.2 * s, 0.12))
                for b, (side, s) in enumerate((("left", 1), ("right", -1)))),
        ),
        Embodiment(
            name="g1", label="Unitree G1 (humanoid)", kind="humanoid", mobile=True, footprint=0.2, standoff=0.22, floor_z=-0.724, table_front=-0.2, scene_offset=(-0.12, 0.0),
            bodies=(Body("robots/g1/g1.urdf", pos=(-0.36, 0, 0), stand_on_floor=True),),
            arms=(_g1_arm("left"), _g1_arm("right")),
        ),
        Embodiment(
            name="mobile_panda", label="Mobile Panda", kind="mobile", mobile=True, tabletop=False,
            footprint=0.38, standoff=0.62, tint=None,
            bodies=(Body("robots/mobile_base/mobile_base.urdf"), Body("franka_panda/panda.urdf", pos=(0.12, 0, 0.61))),
            arms=(Arm("arm", body=1, joints=tuple(f"panda_joint{i}" for i in range(1, 8)), ee_link="panda_grasptarget",
                      home=(0.0, -0.3, 0.0, -2.3, 0.0, 2.0, 0.785),
                      fingers=_fingers(("panda_finger_joint1", "panda_finger_joint2"), 0.04, 0.0)),),
            nullspace_ik=True,
        ),
    ]
}

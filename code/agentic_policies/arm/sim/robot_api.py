"""The API that LLM-written code calls. Same functions on every embodiment.

(Browser copy of site/backend/app/sim/robot_api.py, on the MuJoCo world.)

Every motion/gripper call takes an optional `arm`. Without it: the arm holding something
keeps going; otherwise move_to picks the arm whose base is nearest the target, and
grasp/release use the arm that moved last.
"""

from __future__ import annotations

import math

import numpy as np

from .robot_doc import ARTICULATED_DOC, MOBILE_DOC
from .world import ArmState, World

API_DOC = """\
Robot API (call as `robot.<fn>`). World frame: +x forward (away from the robot's start), +y left, +z up, {zero}. Units: meters, radians.
- robot.arms() -> arm names, e.g. ["arm"] or ["left", "right"].
- robot.best_arm(points) -> the arm whose base is nearest the given [x, y, z] points (e.g. pick and place positions).
- robot.can_reach(xyz, arm=None) -> True if that arm (default: best_arm) can reach xyz pointing down, and the point 10 cm above it.
  On two-armed robots each arm reaches mostly its own side: to move an object across, set it down in the middle and use the other arm.
- robot.objects() -> list of object names in the scene.
- robot.get_object(name) -> {name, position [x,y,z] (center; for containers the bottom center), yaw, dimensions [dx,dy,dz], top_z,
  grasp_point [x,y,z] (where to close the fingers: the center, or near the top of a tall object), grasp_yaw, container}.
- robot.get_state(arm=None) -> {arm, tcp_position, holding, gripper, arms: {name: {tcp_position, holding}}}.
- robot.move_to(xyz, arm=None): move the tool point in a straight line to [x, y, z], keeping orientation. Returns True if reached.
- robot.top_grasp(yaw=0.0, arm=None): point the tool straight down, fingers closing along world direction `yaw`.
  get_object(name)["grasp_yaw"] is the direction across the object's narrow side.
- robot.open_gripper(arm=None): release whatever is held.
- robot.close_gripper(arm=None): grasp the object at the tool point. Returns its name, or None.
- robot.home(arm=None): return one arm (or all) to the start pose.
`arm` is optional: without it the arm holding something keeps going, otherwise the arm nearest the target is used.
The tool point must be at the object's grasp_point (or its top for suction) to grasp it.
Place objects by moving above the target, lowering until the held object is just above the surface, then opening.
`math` and `np` are available. Use print() to report what you observe.
"""


class RobotAPI:
    def __init__(self, world: World):
        self._w = world
        self._active = next(iter(world.arms))
        self._yaw: float | None = None      # last requested top-grasp yaw, applied to whichever arm moves

    # --- arm selection -------------------------------------------------------------
    def _arm(self, arm: str | None, target=None) -> ArmState:
        arms = self._w.arms
        if arm is not None:
            if arm not in arms:
                raise ValueError(f"unknown arm {arm!r}; arms: {list(arms)}")
            return self._use(arms[arm])
        holder = arms[self._active] if arms[self._active].attached else next(
            (a for a in arms.values() if a.attached), None)
        if holder or target is None or len(arms) == 1:
            return self._use(holder or arms[self._active])
        free = [a for a in arms.values() if not a.attached]
        return self._use(min(free, key=lambda a: float(np.linalg.norm(self._w.arm_base_xy(a) - np.array(target[:2])))))

    def _use(self, arm: ArmState) -> ArmState:
        prev = self._w.arms[self._active]
        if arm is not prev and not prev.attached and len(self._w.arms) > 1:
            self._w.move_joints(prev, prev.home)   # park the other arm out of the way
        self._active = arm.spec.name
        return arm

    # --- queries ---------------------------------------------------------------------
    def doc(self) -> str:
        """The API text for this robot and scene."""
        w = self._w
        zero = "the floor at z=0 (counters and the island top out at z=0.9)" if w.kind == "kitchen" else "table top at z=0"
        text = API_DOC.replace("{zero}", zero)
        if w.mobile:
            text += MOBILE_DOC.replace("{reach}", "0.7" if w.emb.kind == "mobile" else "0.45")
        if w.units:
            text += ARTICULATED_DOC
        return text

    def arms(self) -> list[str]:
        return list(self._w.arms)

    def can_reach(self, xyz, arm: str | None = None) -> bool:
        a = self._w.arms[arm or self.best_arm([xyz])]
        for dz in (0.0, 0.1):
            p = [float(xyz[0]), float(xyz[1]), float(xyz[2]) + dz]
            if self._w._ik(a, p, self._w.best_down_quat(a, p, self._w.ee_yaw(a, self._yaw or 0.0)), full=True)[1] > 0.01:
                return False
        return True

    def best_arm(self, points) -> str:
        c = np.mean([np.array(p[:2], dtype=float) for p in points], axis=0)
        return min(self._w.arms.values(), key=lambda a: float(np.linalg.norm(self._w.arm_base_xy(a) - c))).spec.name

    def objects(self) -> list[str]:
        return list(self._w.objects)

    def get_object(self, name: str) -> dict:
        return self._w.object_info(name)

    def get_state(self, arm: str | None = None) -> dict:
        w = self._w
        a = w.arms[arm] if arm else w.arms[self._active]
        per = {k: {"tcp_position": [round(x, 3) for x in w.tcp_pose(v)[0]],
                   "holding": v.attached[0] if v.attached else None} for k, v in w.arms.items()}
        out = {"arm": a.spec.name, **per[a.spec.name], "gripper": a.spec.gripper, "arms": per, "mobile": w.mobile}
        if w.mobile:
            out["base"] = [round(v, 3) for v in w.base_pose]
        return out

    # --- motion ----------------------------------------------------------------------
    def move_to(self, xyz, arm: str | None = None) -> bool:
        xyz = [float(v) for v in xyz]
        if len(xyz) != 3:
            raise ValueError("move_to expects [x, y, z]")
        xyz[2] = max(xyz[2], 0.005)
        a = self._arm(arm, xyz)
        self._w.publish({"type": "target", "pos": xyz, "arm": a.spec.name})
        quat = self._w.best_down_quat(a, xyz, self._w.ee_yaw(a, self._yaw)) if self._yaw is not None and not a.attached else None
        ok = self._w.move_tcp(a, xyz, quat)
        if not ok:
            got = [round(v, 3) for v in self._w.tcp_pose(a)[0]]
            print(f"move_to: WARNING {a.spec.name} did not reach {[round(v, 3) for v in xyz]}; stopped at {got}")
        return ok

    def top_grasp(self, yaw: float = 0.0, arm: str | None = None) -> bool:
        self._yaw = float(yaw)
        a = self._arm(arm)
        pos = self._w.tcp_pose(a)[0]
        quat = self._w.best_down_quat(a, pos, self._w.ee_yaw(a, self._yaw))
        return True if quat is None else self._w.move_tcp(a, pos, quat)

    def side_grasp(self, yaw: float = 0.0, arm: str | None = None, pitch: float = 0.0) -> bool:
        a = self._arm(arm)
        if not a.spec.orient:
            return True
        quat = self._w.side_quat(a, float(yaw), float(pitch))
        self._yaw = None
        return self._w.move_tcp(a, self._w.tcp_pose(a)[0], quat)

    def move_base(self, x: float, y: float, yaw: float = 0.0) -> bool:
        ok, why = self._w.move_base(float(x), float(y), float(yaw))
        if not ok:
            print(f"move_base: WARNING {why}")
        return ok

    def go_to(self, name: str, standoff: float | None = None) -> bool:
        if not self._w.mobile:
            return True
        w = self._w
        pose = w.stand_point(name, standoff)
        if pose is None:
            print(f"go_to: WARNING no free spot in front of {name}")
            return False
        for a in w.arms.values():          # tuck free arms before driving
            if not a.attached:
                w.move_joints(a, a.home)
        holder = next((a for a in w.arms.values() if a.attached), None)
        if holder is not None and len(w.arms) > 1:     # step aside so the arm holding something faces the target
            bx, by, byaw = w.base_pose
            dx, dy = w.arm_base_xy(holder) - np.array([bx, by])
            side = -math.sin(byaw) * dx + math.cos(byaw) * dy
            x, y, yaw = pose
            shifted = (x + math.sin(yaw) * side, y - math.cos(yaw) * side, yaw)
            if w.move_base(*shifted)[0]:
                return True
        return self.move_base(*pose)

    def open_gripper(self, arm: str | None = None) -> None:
        self._w.grip(self._arm(arm), False)

    def close_gripper(self, arm: str | None = None) -> str | None:
        a = self._arm(arm)
        name = self._w.grip(a, True)
        print(f"close_gripper: {a.spec.name} holding {name}" if name else
              f"close_gripper: WARNING {a.spec.name} grasped nothing")
        return name

    def home(self, arm: str | None = None) -> bool:
        targets = [self._w.arms[arm]] if arm else list(self._w.arms.values())
        for a in targets:
            self._w.move_joints(a, a.home)
        return True


def pick_and_place(robot: RobotAPI, obj: str, target: str) -> bool:
    """Reference skill used by the scripted policy. Mirrors the mock LLM's code (llm/client.py)."""
    if robot.get_state()["mobile"]:      # drive to each; the arm nearest the object once there
        return _move(robot, obj, target, None)
    o, t = robot.get_object(obj), robot.get_object(target)
    first, second = robot.best_arm([o["position"]]), robot.best_arm([t["position"]])
    if first == second:
        return _move(robot, obj, target, first)
    # each arm works its own side: set it down mid-table and let the other arm finish
    mid = _free_spot(robot, (o["position"][0] + t["position"][0]) / 2, o["position"][2] - o["dimensions"][2] / 2)
    return _move(robot, obj, mid, first) and _move(robot, obj, target, second)


def _free_spot(robot: RobotAPI, x: float, z: float = 0.0) -> list[float]:
    """A clear spot at y=0 on the surface at height z (the table, or a counter in the kitchen)."""
    others = [robot.get_object(n)["position"] for n in robot.objects() if robot.get_object(n)["kind"] in ("object", "container")]
    for dx in (0.0, 0.06, -0.06, 0.12):
        spot = [x + dx, 0.0, z]
        if all(np.hypot(p[0] - spot[0], p[1]) > 0.08 for p in others):
            return spot
    return [x, 0.0, z]


def _move(robot: RobotAPI, obj: str, target, arm: str | None) -> bool:
    """Pick obj and put it on target (an object name, or a table point [x, y, 0])."""
    if robot.get_state()["mobile"]:
        robot.go_to(obj)
    o = robot.get_object(obj)
    arm = arm or robot.best_arm([o["position"]])
    x, y, z = o["grasp_point"]
    robot.move_to([x, y, z + 0.1], arm=arm)
    robot.open_gripper(arm=arm)
    robot.top_grasp(o["grasp_yaw"], arm=arm)
    suction = robot.get_state(arm)["gripper"] == "suction"
    robot.move_to([x, y, o["top_z"] if suction else z], arm=arm)
    if not robot.close_gripper(arm=arm):
        return False
    robot.move_to([x, y, z + 0.1], arm=arm)
    if isinstance(target, str):
        if robot.get_state()["mobile"]:
            robot.go_to(target)
        t = robot.get_object(target)
        tx, ty, _ = t["position"]
        if t["kind"] == "surface" and robot.get_state()["mobile"]:    # a counter: the spot in front of the robot
            b, half = robot.get_state()["base"], [d / 2 - 0.15 for d in t["dimensions"][:2]]
            tx, ty = (min(max(b[k], t["position"][k] - half[k]), t["position"][k] + half[k]) for k in (0, 1))
        base = t["position"][2] + 0.02 if t["container"] else t["top_z"] + 0.01
    else:
        tx, ty, base = target[0], target[1], target[2] + 0.005
    place_z = base + (o["dimensions"][2] if suction else z - (o["top_z"] - o["dimensions"][2]))   # held this high above its bottom
    robot.move_to([tx, ty, place_z + 0.08], arm=arm)
    robot.move_to([tx, ty, place_z], arm=arm)
    robot.open_gripper(arm=arm)
    robot.move_to([tx, ty, place_z + 0.08], arm=arm)
    return True


def open_unit(robot: RobotAPI, name: str, fraction: float | None = None) -> bool:
    """Reference skill: grab the handle, pull a drawer straight out or swing a door around its hinge.
    The grasp holds the handle at a point, so the door can turn while the gripper keeps its orientation."""
    if robot.get_state()["mobile"]:
        robot.go_to(name)
    o = robot.get_object(name)
    h, n = np.array(o["handle"]), np.array(o["front_normal"])
    arm = robot.best_arm([o["handle"]])
    yaw = math.atan2(-n[1], -n[0])
    if robot.get_state()["mobile"]:     # point along the line from the base, up to 60 deg off the front: easier to reach
        b = robot.get_state()["base"]
        off = (math.atan2(h[1] - b[1], h[0] - b[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        yaw += max(-1.05, min(1.05, off))
    d = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
    robot.open_gripper(arm=arm)
    robot.side_grasp(yaw, arm=arm)    # turn the gripper first: pointing down it can't get close
    robot.move_to(list(h + d * 0.15), arm=arm)
    robot.move_to(list(h), arm=arm)
    if robot.close_gripper(arm=arm) != name:
        return False
    q = o["open_limit"] * (fraction or (0.8 if o["joint"] == "prismatic" else 0.6))   # doors: far enough to reach inside
    if o["joint"] == "prismatic":
        path = [h + n * abs(q) * k / 4 for k in range(1, 5)]
    else:
        c, axis = np.array(o["hinge"]), np.array(o["axis"]) / np.linalg.norm(o["axis"])
        turn = lambda v, a: v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))
        path = [c + turn(h - c, q * k / 8) for k in range(1, 9)]
    if o["joint"] == "prismatic" and robot.get_state()["mobile"]:    # back the base up, pulling the drawer along
        b = robot.get_state()["base"]
        robot.move_base(b[0] + n[0] * abs(q), b[1] + n[1] * abs(q), b[2])
    else:
        for p in path:
            robot.move_to(list(p), arm=arm)
    robot.open_gripper(arm=arm)
    return robot.get_object(name)["open_fraction"] >= 0.45

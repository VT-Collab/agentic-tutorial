"""MuJoCo world: robots at a table with scene objects, or a mobile robot in a kitchen.

Runs in the browser (Pyodide; the host is site/frontend/src/mj/sim_host.js on MuJoCo's WASM build) and locally
(the host is sim/host.py on the mujoco package). Tight loops (stepping, IK, contacts) live in the host; this
file keeps the logic. It calls `publish(msg)` with scene/frame messages and `on_step()` while running.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Callable

import sys
from pathlib import Path

import numpy as np

try:
    from pyodide.ffi import to_js
except ImportError:          # local: the host takes Python values
    def to_js(x):
        return x

from . import kitchen
from .embodiments import EMBODIMENTS, Arm, Embodiment
from .scenes import SCENES

# robot files: in the browser the loader copies them into Pyodide's file system; locally they ship with the package
ROBOTS = "/mujoco" if sys.platform == "emscripten" else str(Path(__file__).resolve().parents[1] / "assets" / "mujoco")
FRAME_HZ = 30
APPROACH_SPEED = 0.1            # m/s, straight down onto an object
STIFF_KP = 1500                 # arm joints' position gain (N m / rad)
MAX_QDOT = 2.4                  # rad/s: joint targets are rate-limited so an IK branch flip can't swing the arm
TABLE_BACK, TABLE_HALF_Y, TABLE_T = 0.6, 0.5, 0.04
WOOD, TILE = "0.62 0.52 0.40 1", "0.86 0.85 0.83 1"


def J(x):
    return to_js(x)


def _inline_includes(root: ET.Element, folder: str) -> None:
    """Replace <include file="..."/> with the included file's elements (MuJoCo's file system holds only meshes)."""
    for parent in list(root.iter()):
        for k, child in reversed(list(enumerate(parent))):
            if child.tag == "include":
                inc = ET.parse(f"{folder}/{child.get('file')}").getroot()
                _inline_includes(inc, folder)
                parent.remove(child)
                for j, e in enumerate(list(inc)):
                    parent.insert(k + j, e)


@dataclass
class ArmState:
    spec: Arm
    joints: list                 # host joint records
    qadr: list[int]
    acts: list[int]
    grip_acts: list[int]
    site: int
    hand: int
    fingers: set[int]
    base_xy: np.ndarray
    base_id: int = -1            # body whose position is the arm's base (moves with a mobile base)
    home: list[float] = field(default_factory=list)
    finger_qadr: list[int] = field(default_factory=list)
    finger_frac: float = 0.0     # 0 open, 1 closed
    attached: tuple | None = None   # (object name, weld name)
    close_dir: tuple = (0.0, 1.0, 0.0)
    cmd: list | None = None      # current joint targets


class World:
    def __init__(self, embodiment: str = "panda", scene: str = "cubes",
                 publish: Callable[[dict], None] | None = None, on_step: Callable[[], None] | None = None,
                 realtime: bool = True, speed: float = 1.0, host=None):
        if host is None and sys.platform == "emscripten":
            import js
            host = js.simHost
        elif host is None:
            from .host import SimHost
            host = SimHost(ROBOTS)
        self.h = host
        self.emb: Embodiment = EMBODIMENTS[embodiment]
        self.scene_name = scene
        self.publish = publish or (lambda msg: None)
        self.on_step = on_step or (lambda: None)
        self.speed = speed
        spec = SCENES[scene]
        self.kind = spec.get("kind", "tabletop")
        self.start = list(spec.get("robot_start", (0.0, 0.0, 0.0)))
        self._base_cmd = list(self.start)
        self._gait = 0.0
        self._legs: dict[str, int] = {}
        self.objects: dict[str, int] = {}        # name -> body id
        self.static: set[str] = set()
        self.kinds: dict[str, str] = {}
        self.dims: dict[str, list[float]] = {}
        self.units: dict[str, dict] = {}
        self.owner: dict[int, str] = {}         # body id -> object, furniture or unit name
        self.grasp_local: dict[str, list] = {}
        self.arms: dict[str, ArmState] = {}
        self.steps = 0
        self._build()

    # --- construction -----------------------------------------------------------------------------
    def _build(self) -> None:
        h = self.h
        for i, r in enumerate(self.emb.robots):
            h.addFile(f"robot{i}.xml", self._robot_xml(i).encode())
        h.addFile("scene.xml", self._scene_xml().encode())
        info = h.compile("scene.xml")
        self.hz = round(1 / info.timestep)
        self._frame_every = max(1, round(self.hz / FRAME_HZ))
        for o in self._scene_objects:
            self.objects[o["name"]] = h.id("body", o["name"])
        if self.kind == "kitchen":
            for name, kind in self._kitchen["furniture"].items():
                self.objects[name], self.kinds[name] = h.id("body", name), kind
                self.static.add(name)
                lo, hi = (v.to_py() for v in h.bodyAabb(self.objects[name]))
                self.dims[name] = [round(b - a, 3) for a, b in zip(lo, hi)]
            for name, u in self._kitchen["units"].items():
                u.update(body=h.id("body", name), front=h.id("body", f"{name}/front"),
                         qadr=int(h.joint(f"{name}/joint").qadr), handle=h.id("geom", f"{name}/handle"))
                self.objects[name], self.kinds[name], self.units[name] = u["body"], "articulated", u
                self.static.add(name)
                self.owner[u["front"]] = name
        else:
            self.objects["table"] = h.id("body", "table")
            self.kinds["table"], self.dims["table"] = "surface", self._table_dims
            self.static.add("table")
        self.owner.update({b: n for n, b in self.objects.items()})
        if self.mobile:
            prefix = self.emb.robots[0].prefix
            self.base_qadr = [int(h.joint(prefix + n).qadr) for n in self.emb.base_joints]
            self.base_acts = [h.actuator(prefix + n) for n in self.emb.base_joints]
            self._legs = {f"{s}_{n}": h.actuator(f"{prefix}{s}_{n}_joint") for s in ("left", "right")
                          for n in ("hip_pitch", "knee", "ankle_pitch")} if self.emb.gait else {}
        for a in self.emb.arms:
            self.arms[a.name] = self._make_arm(a)
        for arm in self.arms.values():
            h.setQ(J(arm.qadr), J(arm.home))
            self._drive(arm, arm.home)
        self._settle(int(0.3 * self.hz))
        geoms = h.sceneGeoms()
        self._geoms = geoms
        self._geom_ids = J([g.id for g in geoms])

    def _robot_xml(self, i: int) -> str:
        """The robot file with gravity compensation (like a real arm's controller) and a tool-point site."""
        r = self.emb.robots[i]
        root = ET.parse(f"{ROBOTS}/{r.dir}/{r.xml}").getroot()
        _inline_includes(root, f"{ROBOTS}/{r.dir}")
        comp = root.find("compiler")
        if comp is not None and comp.get("meshdir"):
            comp.set("meshdir", f"robots/{r.dir}/{comp.get('meshdir')}")
        # stiff joint tracking, like a real arm's controller (some Menagerie arms ship kp ~10-80, which lags by cm)
        arm_joints = {j for a in self.emb.arms if a.robot == i for j in a.joints}
        for act in root.iter("position"):
            if act.get("joint") in arm_joints:
                for k in ("kv", "forcerange"):
                    act.attrib.pop(k, None)
                act.set("kp", str(STIFF_KP))
                act.set("dampratio", "1")
                act.set("forcelimited", "false")
        if self.emb.fixed_base:      # its keyframes would have the free joint's 7 values too many
            for k in root.findall("keyframe"):
                root.remove(k)
            for parent in root.iter("body"):
                for k, j in reversed(list(enumerate(parent))):
                    if j.tag == "freejoint" or (j.tag == "joint" and j.get("type") == "free"):
                        parent.remove(j)
                        if self.mobile:      # it slides on the floor instead: x, y, yaw, driven like a mobile base
                            axes = (("slide", "1 0 0"), ("slide", "0 1 0"), ("hinge", "0 0 1"))
                            for n, (kind, axis) in reversed(list(zip(self.emb.base_joints, axes))):
                                parent.insert(k, ET.Element("joint", name=n, type=kind, axis=axis, armature="0", frictionloss="0"))
            if self.mobile:
                acts = root.find("actuator")
                if acts is None:
                    acts = ET.SubElement(root, "actuator")
                for n, kp, kv in zip(self.emb.base_joints, (1e6, 1e6, 5e4), (5e4, 5e4, 1e3)):
                    ET.SubElement(acts, "position", name=n, joint=n, kp=str(kp), kv=str(kv))
        if r.riser:
            body, dz = r.riser
            b = next(b for b in root.iter("body") if b.get("name") == body)
            x, y, z = (float(v) for v in (b.get("pos") or "0 0 0").split())
            b.set("pos", f"{x} {y} {z + dz}")
            parent = next(p for p in root.iter("body") if b in list(p))
            ET.SubElement(parent, "geom", type="box", size=f"0.07 0.07 {dz / 2}", pos=f"{x} {y} {z + dz / 2}",
                          rgba="0.3 0.3 0.32 1", group="2", mass="0")
        for a in self.emb.arms:
            if a.robot == i and a.no_collide:
                sub = next((b for b in root.iter("body") if b.get("name") == a.no_collide), None)
                for g in (sub.iter("geom") if sub is not None else []):
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
        for b in root.iter("body"):
            b.set("gravcomp", "1")
            for a in self.emb.arms:
                if a.robot == i and b.get("name") == a.hand:
                    ET.SubElement(b, "site", name=f"tcp_{a.name}", pos=" ".join(map(str, a.tcp)), size="0.005")
        return ET.tostring(root, encoding="unicode")

    def _scene_xml(self) -> str:
        if self.kind == "kitchen":
            return self._kitchen_xml()
        e = self.emb
        front = e.table_front
        hx, hy, ht = (TABLE_BACK - front) / 2, TABLE_HALF_Y, TABLE_T / 2
        leg_h = -e.floor_z - TABLE_T
        self._table_dims = [2 * hx, 2 * hy, TABLE_T]
        legs = "".join(f'<geom type="box" size="0.025 0.025 {leg_h / 2}" pos="{sx * (hx - 0.05)} {sy * (hy - 0.05)} {-ht - leg_h / 2}" rgba="{WOOD}" contype="0" conaffinity="0"/>'
                       for sx in (-1, 1) for sy in (-1, 1))
        robots = "".join(f'<model name="robot{i}" file="robot{i}.xml"/>' for i in range(len(e.robots)))
        attach = "".join(f'<frame pos="{" ".join(map(str, r.pos))}" euler="{" ".join(map(str, r.rpy))}">'
                         f'<attach model="robot{i}" body="{r.root}" prefix="{r.prefix}"/></frame>' for i, r in enumerate(e.robots))
        self._scene_objects = [dict(o) for o in SCENES[self.scene_name]["objects"]]
        objects = "".join(self._object_xml(o) for o in self._scene_objects)
        welds = "".join(f'<weld name="hold/{a.name}/{o["name"]}" body1="{e.robots[a.robot].prefix}{a.hand}" body2="{o["name"]}" active="false"/>'
                        for a in e.arms for o in self._scene_objects if not o.get("static"))
        return f"""<mujoco model="{self.scene_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <asset>{robots}</asset>
  <worldbody>
    <light pos="0.3 -0.5 2.5" dir="-0.1 0.2 -1" directional="true"/>
    <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 {e.floor_z}" rgba="{TILE}"/>
    <body name="table" pos="{front + hx} 0 {-ht}">
      <geom name="table" type="box" size="{hx} {hy} {ht}" rgba="{WOOD}" friction="0.8 0.005 0.0001"/>{legs}
    </body>
    {attach}
    {objects}
  </worldbody>
  <equality>{welds}</equality>
</mujoco>"""

    def _kitchen_xml(self) -> str:
        e = self.emb
        body, self._kitchen = kitchen.build()
        sx, sy, syaw = self.start
        attach = "".join(f'<frame pos="{sx} {sy} 0" euler="0 0 {syaw}"><attach model="robot{i}" body="{r.root}" prefix="{r.prefix}"/></frame>'
                         for i, r in enumerate(e.robots))
        robots = "".join(f'<model name="robot{i}" file="robot{i}.xml"/>' for i in range(len(e.robots)))
        self._scene_objects = [dict(o) for o in self._kitchen["objects"]]
        objects = "".join(self._object_xml(o) for o in self._scene_objects)
        hands = [(a.name, e.robots[a.robot].prefix + a.hand) for a in e.arms]
        welds = "".join(f'<weld name="hold/{a}/{o["name"]}" body1="{hb}" body2="{o["name"]}" active="false"/>'
                        for a, hb in hands for o in self._scene_objects if o["shape"] != "bowl")
        welds += "".join(f'<connect name="hold/{a}/{u}" body1="{hb}" body2="{u}/front" anchor="0 0 0" active="false"/>'
                         for a, hb in hands for u in self._kitchen["units"])
        # the base slides above the floor (its joints carry it); its own contact would drag on the floor
        exclude = "".join(f'<exclude body1="world" body2="{r.prefix}{r.root}"/>' for r in e.robots)
        return f"""<mujoco model="kitchen">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <asset>{robots}</asset>
  <worldbody>
    <light pos="0 -1 3.5" dir="0.1 0.3 -1" directional="true"/>
    {body}
    {attach}
    {objects}
  </worldbody>
  <contact>{exclude}</contact>
  <equality>{welds}</equality>
</mujoco>"""

    def _object_xml(self, o: dict) -> str:
        x, y, z = o["pos"]
        if self.kind == "tabletop":
            x, y = x + self.emb.scene_offset[0], y + self.emb.scene_offset[1]
        rgba = " ".join(map(str, o.get("rgba", [0.7, 0.7, 0.7, 1])))
        name, mass = o["name"], o.get("mass", 0.1)
        grip = 'friction="1.0 0.005 0.0001" condim="4"'
        if o["shape"] == "box":
            sx, sy, sz = [s / 2 for s in o["size"]]
            self.dims[name], self.kinds[name] = list(o["size"]), o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + sz}" euler="0 0 {o.get("yaw", 0.0)}"><freejoint/>'
                    f'<geom name="{name}" type="box" size="{sx} {sy} {sz}" rgba="{rgba}" mass="{mass}" {grip}/></body>')
        if o["shape"] == "cylinder":
            r, hgt = o["radius"], o["height"]
            self.dims[name], self.kinds[name] = [2 * r, 2 * r, hgt], o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + hgt / 2}"><freejoint/>'
                    f'<geom name="{name}" type="cylinder" size="{r} {hgt / 2}" rgba="{rgba}" mass="{mass}" {grip}/></body>')
        if o["shape"] == "sphere":
            r = o["radius"]
            self.dims[name], self.kinds[name] = [2 * r] * 3, o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + r}"><freejoint/>'      # rolling friction: it stays put
                    f'<geom name="{name}" type="sphere" size="{r}" rgba="{rgba}" mass="{mass}" friction="1.0 0.005 0.002" condim="6"/></body>')
        if o["shape"] == "bowl":          # static open container: a thin disk and a ring of walls
            r, hgt, n, t = o["radius"], o["height"], 24, 0.006
            self.dims[name], self.kinds[name] = [2 * r, 2 * r, hgt], "container"
            self.static.add(name)
            half = r * math.tan(math.pi / n) + t / 2
            walls = "".join(f'<geom type="box" size="{t / 2} {half} {hgt / 2}" pos="{r * math.cos(a)} {r * math.sin(a)} {hgt / 2}" '
                            f'euler="0 0 {a}" rgba="{rgba}"/>' for a in (2 * math.pi * i / n for i in range(n)))
            return (f'<body name="{name}" pos="{x} {y} {z}"><geom name="{name}" type="cylinder" size="{r} {t / 2}" '
                    f'pos="0 0 {t / 2}" rgba="{rgba}"/>{walls}</body>')
        raise ValueError(f"unknown shape {o['shape']}")

    def _make_arm(self, a: Arm) -> ArmState:
        h, prefix = self.h, self.emb.robots[a.robot].prefix
        joints = [h.joint(prefix + n) for n in a.joints]
        arm = ArmState(
            spec=a, joints=joints, qadr=[int(j.qadr) for j in joints], acts=[h.actuator(prefix + n) for n in a.actuators],
            grip_acts=[h.actuator(prefix + n) for n in (a.hand_actuators or [a.gripper_actuator])],
            site=h.id("site", f"{prefix}tcp_{a.name}"),
            hand=h.id("body", prefix + a.hand), fingers={h.id("body", prefix + f) for f in a.fingers},
            base_xy=np.array(h.body(h.id("body", prefix + (a.base_body or self.emb.robots[a.robot].root))).pos.to_py()[:2],
                             dtype=float),
            base_id=h.id("body", prefix + (a.base_body or self.emb.robots[a.robot].root)))
        arm.finger_qadr = [int(h.joint(prefix + n).qadr) for n in a.finger_joints]
        arm.home = list(a.home) if a.home else list(h.getQ(J(arm.qadr)).to_py())
        h.setQ(J(arm.qadr), J(arm.home))
        if len(a.fingers) >= 2:      # finger closing direction, in the tool frame
            pos, quat = self.tcp_pose(arm)
            fa, fb = (np.array(h.body(h.id("body", prefix + f)).pos.to_py()) for f in (a.fingers[0], a.fingers[-1]))
            d = rotate(conj(quat), fb - fa)
            if np.linalg.norm(d) > 1e-6:
                arm.close_dir = tuple(d / np.linalg.norm(d))
        return arm

    # --- messages to the browser ---------------------------------------------------------------------
    def camera(self) -> dict:
        if self.kind == "kitchen":
            return {"pos": [-2.6, -2.4, 2.4], "target": [0.3, 0.0, 0.6], "extent": 3.0}
        return {"pos": [0.9, -0.9, 0.75], "target": [0.0, 0.0, 0.1], "extent": 1.0}

    def scene_msg(self) -> dict:
        return {"type": "scene", "engine": "mujoco", "embodiment": self.emb.name, "scene": self.scene_name,
                "tint": self.emb.tint, "camera": self.camera(), "robots": [r.prefix for r in self.emb.robots],
                "geoms": self._geoms, "frame": self.h.poses(self._geom_ids)}

    def frame_msg(self) -> dict:
        return {"type": "frame", "t": round(self.steps / self.hz, 3), "poses": self.h.poses(self._geom_ids)}

    # --- stepping ----------------------------------------------------------------------------------
    def _advance(self, n: int) -> None:
        """n physics steps, publishing a frame at FRAME_HZ of sim time."""
        while n > 0:
            k = min(n, self._frame_every - self.steps % self._frame_every)
            self.h.step(k)
            self.steps += k
            n -= k
            if self.steps % self._frame_every == 0:
                self.publish(self.frame_msg())
            self.on_step()

    def step(self) -> None:
        self._advance(1)

    def _settle(self, n: int) -> None:
        self.h.step(n)
        self.steps += n

    def idle(self, seconds: float) -> None:
        self._advance(max(1, int(seconds * self.hz)))

    # --- arms --------------------------------------------------------------------------------------
    def joints(self, arm: ArmState) -> list[float]:
        return list(self.h.getQ(J(arm.qadr)).to_py())

    def _drive(self, arm: ArmState, q=None) -> None:
        q = list(q) if q is not None else self.joints(arm)
        s = arm.spec
        f = arm.finger_frac
        grip = ([o + (c - o) * f for o, c in zip(s.hand_open, s.hand_closed)] if s.hand_actuators
                else [s.open_ctrl + (s.closed_ctrl - s.open_ctrl) * f])
        self.h.setCtrl(J(arm.acts + arm.grip_acts), J([float(v) for v in q] + [float(v) for v in grip]))
        arm.cmd = q

    def hold(self) -> None:
        """Freeze every arm where it is (after an interrupt)."""
        for arm in self.arms.values():
            self._drive(arm)

    def tcp_pose(self, arm: ArmState):
        s = self.h.site(arm.site)
        return list(s.pos.to_py()), list(s.quat.to_py())

    def down_quat(self, arm: ArmState, yaw: float = 0.0):
        return mulq(quat_from_euler([0, 0, yaw]), quat_from_euler(arm.spec.down_rpy))

    def side_quat(self, arm: ArmState, yaw: float, pitch: float = 0.0):
        """The tool pointing horizontally along world direction yaw, tilted down by pitch."""
        return mulq(quat_from_euler([0, 0, yaw]), mulq(quat_from_euler([0, pitch - math.pi / 2, 0]), quat_from_euler(arm.spec.down_rpy)))

    def ee_yaw(self, arm: ArmState, closing_yaw: float) -> float:
        """The tool yaw (for down_quat) that makes the fingers close along world direction closing_yaw."""
        d = rotate(self.down_quat(arm, 0.0), np.array(arm.close_dir))
        return closing_yaw - math.atan2(d[1], d[0])

    def best_down_quat(self, arm: ArmState, pos, yaw: float = 0.0):
        """Top-grasp orientation at pos; a parallel gripper flipped 180 deg grips the same, so take the reachable one."""
        if not arm.spec.orient:
            return None
        cands = [self.down_quat(arm, yaw)]
        if arm.spec.gripper != "hand":
            cands.append(self.down_quat(arm, yaw + math.pi))
        # when both flips reach, keep the one nearest the current orientation: the other turns the wrist half a turn
        now = np.array(self.tcp_pose(arm)[1])
        return min(cands, key=lambda q: (round(self._ik(arm, pos, q, full=True)[1] / 0.005), -abs(float(np.dot(now, q)))))

    def _ik(self, arm: ArmState, pos, quat, seed=None, nullspace=None, full: bool = False, iters: int = 80,
            search: bool = True):
        """Joint targets for the tool point at pos/quat. If the first start gets stuck in a local minimum,
        retry from home, a neutral pose and the other arm's mirror."""
        q, err = self._ik_once(arm, pos, quat, seed, iters)
        if search and err > 0.005:
            for sd in self._seeds(arm):
                q2, e2 = self._ik_once(arm, pos, quat, sd, iters)
                if e2 < err:
                    q, err = q2, e2
                if err < 0.002:
                    break
        return (q, err) if full else q

    def _ik_once(self, arm, pos, quat, seed, iters):
        r = self.h.ik(arm.site, J(arm.joints), J([float(v) for v in pos]),
                      J([float(v) for v in quat]) if (quat is not None and arm.spec.orient) else None,
                      J([float(v) for v in seed]) if seed is not None else None, iters)
        return list(r.q.to_py()), float(r.err)

    def _ik_path(self, arm: ArmState, pos, quat, seed):
        """IK for the next point of a path: continue from the current joints, and only search other starts when
        the point is really out of reach (a distant solution would swing the arm through other poses)."""
        q, err = self._ik(arm, pos, quat, seed=seed, full=True, search=False)
        return (q, err) if err <= 0.02 else self._ik(arm, pos, quat, seed=seed, full=True)

    def _seeds(self, arm: ArmState) -> list[list[float]]:
        seeds = [list(arm.home)] if arm.home else []
        seeds.append([min(max(0.0, j.range[0]), j.range[1]) if j.limited else 0.0 for j in arm.joints])
        for other in self.arms.values():
            if other is not arm and len(other.joints) == len(arm.joints):
                q = self.joints(other)
                seeds.append([v if "pitch" in n or "elbow" in n else -v for v, n in zip(q, arm.spec.joints)])
                seeds.append(q)
        return seeds

    def _toward(self, arm: ArmState, cmd: np.ndarray, q, every: int) -> np.ndarray:
        step = MAX_QDOT * every / self.hz
        cmd = cmd + np.clip(np.array(q) - cmd, -step, step)
        self._drive(arm, cmd.tolist())
        return cmd

    def move_tcp(self, arm: ArmState, pos, quat=None, speed: float = 0.25, timeout_s: float = 8.0) -> bool:
        """Straight-line Cartesian move of one arm's tool point. Returns whether it got there."""
        start_pos, start_q = self.tcp_pose(arm)
        quat = quat if quat is not None else start_q
        dist = float(np.linalg.norm(np.subtract(pos, start_pos)))
        if pos[2] < start_pos[2] - 0.01 and np.hypot(pos[0] - start_pos[0], pos[1] - start_pos[1]) < 0.02:
            speed = min(speed, APPROACH_SPEED)    # final approach straight down: slow, so the fingers don't drift into it
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(start_q, quat)))))
        every = 4
        n = max(int(max(dist / speed, ang / 1.5) * self.hz), 60)
        cmd = np.array(self.joints(arm))
        goal = None
        for i in range(every, n + every, every):
            s = min(i, n) / n
            s = s * s * (3 - 2 * s)
            wp = np.add(start_pos, s * np.subtract(pos, start_pos))
            q, err = self._ik_path(arm, wp, slerp(start_q, quat, s), seed=cmd)
            if err > 0.02:
                goal, gerr = self._ik(arm, pos, quat, seed=cmd, full=True)
                if gerr > 0.01:       # out of reach: stop at the last reachable point
                    self.idle(0.3)
                    return False
                break                 # the line leaves this IK branch but the goal is reachable: go there in joint space
            cmd = self._toward(arm, cmd, q, every)
            self._advance(every)
        goal = np.array(goal if goal is not None else self._ik_path(arm, pos, quat, seed=cmd)[0])
        last = np.array(self.tcp_pose(arm)[0])
        for i in range(int(timeout_s * self.hz / every)):
            here = np.array(self.tcp_pose(arm)[0])
            if np.linalg.norm(here - pos) < 0.003 and np.allclose(cmd, goal, atol=1e-3):
                break
            if i % 6 == 5:            # stopped moving short of the target: it won't get closer
                if np.allclose(cmd, goal, atol=1e-3) and np.linalg.norm(here - last) < 0.0005:
                    break
                last = here
            cmd = self._toward(arm, cmd, goal, every)
            self._advance(every)
        return float(np.linalg.norm(np.subtract(self.tcp_pose(arm)[0], pos))) < 0.015

    def follow(self, arm: ArmState, points, steps_per_point: int = 6) -> tuple[bool, str]:
        """Track a list of [x, y, z, yaw] tool poses (pointing down), like a trajectory streamed to a robot."""
        if not points:
            return True, ""
        offset = 0.0
        if arm.spec.orient:   # a parallel gripper flipped 180 deg is the same grasp; keep one flip for the path
            p0 = [float(v) for v in points[0][:3]]
            y0 = self.ee_yaw(arm, float(points[0][3]) if len(points[0]) > 3 else 0.0)
            if self._ik(arm, p0, self.down_quat(arm, y0 + math.pi), full=True)[1] < self._ik(arm, p0, self.down_quat(arm, y0), full=True)[1]:
                offset = math.pi
        cmd = np.array(self.joints(arm))
        goal = cmd
        for i, pt in enumerate(points):
            pos = [float(v) for v in pt[:3]]
            yaw = self.ee_yaw(arm, float(pt[3]) if len(pt) > 3 else 0.0)
            quat = self.down_quat(arm, yaw + offset) if arm.spec.orient else None
            goal, err = self._ik_path(arm, pos, quat, seed=cmd)
            if err > 0.03:
                self.idle(0.2)
                return False, f"point {i} {[round(v, 3) for v in pos]} is out of reach"
            cmd = self._toward(arm, cmd, goal, steps_per_point)
            self._advance(steps_per_point)
        for _ in range(int(2 * self.hz / 8)):     # settle on the last point
            if np.allclose(cmd, goal, atol=1e-3):
                break
            cmd = self._toward(arm, cmd, goal, 8)
            self._advance(8)
        self.idle(0.15)
        return True, ""

    def move_joints(self, arm: ArmState, q, seconds: float = 1.0) -> None:
        q0 = self.joints(arm)
        n = max(int(seconds * self.hz / 4), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self._drive(arm, [a + (b - a) * s for a, b in zip(q0, q)])
            self._advance(4)

    def holding(self, name: str) -> ArmState | None:
        return next((a for a in self.arms.values() if a.attached and a.attached[0] == name), None)

    def nearest_graspable(self, arm: ArmState, radius: float) -> str | None:
        tcp = np.array(self.tcp_pose(arm)[0])
        best, best_d = None, radius
        for name, body in self.objects.items():
            if self.holding(name) or name in self.static:
                continue
            lo, hi = (np.array(v.to_py()) for v in self.h.bodyAabb(body))
            d = float(np.linalg.norm(np.clip(tcp, lo, hi) - tcp))
            if d < best_d:
                best, best_d = name, d
        for name, u in self.units.items():
            if self.holding(name):
                continue
            lo, hi = (np.array(v.to_py()) for v in self.h.geomAabb(u["handle"]))
            d = float(np.linalg.norm(np.clip(tcp, lo, hi) - tcp))
            if d < best_d:
                best, best_d = name, d
        return best

    def grip(self, arm: ArmState, close: bool) -> str | None:
        """Close: hold an object only if both fingers touch it. Open: release."""
        if not close:
            if arm.attached:
                self.h.weld(arm.attached[1], False)
                arm.attached = None
            arm.finger_frac = 0.0
            self._drive(arm, arm.cmd)
            self.idle(0.4)
            return None
        hand = arm.spec.gripper == "hand"
        target = self.nearest_graspable(arm, 0.06 if hand else 0.035)
        if target in self.units:            # a handle: hold it at the tool point; the door turns about the grasp
            arm.finger_frac = 0.7 if hand else 1 - min(0.02 / arm.spec.max_width, 1.0)
            self._drive(arm, arm.cmd)
            self.idle(0.3)
            weld = f"hold/{arm.spec.name}/{target}"
            self.h.weld(weld, True, J([float(v) for v in self.tcp_pose(arm)[0]]))
            arm.attached = (target, weld)
            return target
        if hand:      # the fingers curl and the object attaches to the hand
            arm.finger_frac = 0.7
            self._drive(arm, arm.cmd)
            self.idle(0.4)
            if target is None:
                return None
            weld = f"hold/{arm.spec.name}/{target}"
            self.h.weld(weld, True)
            arm.attached = (target, weld)
            return target
        arm.finger_frac = 1.0
        self._drive(arm, arm.cmd)
        self.idle(0.3)
        touching = False
        for _ in range(8):              # let the fingers settle against the object
            if target is None or self._fingers_touch(arm, target):
                touching = target is not None
                break
            self.idle(0.1)
        if not touching:
            return None
        weld = f"hold/{arm.spec.name}/{target}"
        self.h.weld(weld, True)
        arm.attached = (target, weld)
        if arm.finger_qadr:          # hold at the object's width; squeezing on into a welded object wedges it
            s = arm.spec
            q = float(np.mean(self.h.getQ(J(arm.finger_qadr)).to_py()))
            arm.finger_frac = min(1.0, (s.finger_open - q) / (s.finger_open - s.finger_closed) + 0.03)
            self._drive(arm, arm.cmd)
        return target

    def _fingers_touch(self, arm: ArmState, name: str) -> bool:
        body, h = self.objects[name], self.h
        touching = set()
        for g1, g2, *_ in self.h.contacts().to_py():
            b1, b2 = h.bodyOfGeom(int(g1)), h.bodyOfGeom(int(g2))
            if b1 == body and b2 in arm.fingers:
                touching.add(b2)
            elif b2 == body and b1 in arm.fingers:
                touching.add(b1)
        return len(touching) >= 2

    # --- state ---------------------------------------------------------------------------------------
    def object_info(self, name: str) -> dict:
        if name not in self.objects:
            raise KeyError(f"no object named {name!r}; objects: {list(self.objects)}")
        if name in self.units:
            return self._unit_info(name)
        body = self.objects[name]
        lo, hi = (v.to_py() for v in self.h.bodyAabb(body))
        if self.kinds.get(name) in ("surface", "furniture"):
            return {"name": name, "kind": self.kinds[name], "position": [round((l + u) / 2, 3) for l, u in zip(lo[:2], hi[:2])] + [round(hi[2], 3)],
                    "yaw": 0.0, "dimensions": self.dims[name], "top_z": round(hi[2], 3), "container": False}
        b = self.h.body(body)
        pos, quat = list(b.pos.to_py()), list(b.quat.to_py())
        if self.kinds.get(name) == "container":     # containers report their bottom
            pos = [pos[0], pos[1], float(lo[2])]
        yaw = yaw_of(quat)
        dims = self.dims[name]
        return {
            "name": name,
            "position": [round(float(x), 3) for x in pos],
            "yaw": round(yaw, 3),
            "dimensions": [round(float(x), 3) for x in dims],
            "top_z": round(float(hi[2]), 3),
            # fingers reach only so far down: a tall object is held near its top
            "grasp_point": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(max(float(pos[2]), float(hi[2]) - 0.035), 3)],
            # world direction across the object's narrow side: pass to top_grasp(yaw)
            "grasp_yaw": round(wrap_half(yaw + (0.0 if dims[0] <= dims[1] else math.pi / 2)), 3),
            "container": self.kinds.get(name) == "container",
            "kind": self.kinds.get(name, "object"),
        }

    def rgba(self, name: str) -> list[float]:
        """Color of an object's first visible geom."""
        for g in self.h.geomsOf(self.objects[name]).to_py():
            return list(self.h.geomRgba(int(g)).to_py())
        return [0.7, 0.7, 0.7, 1.0]

    def _unit_aabb(self, name: str):
        u = self.units[name]
        (l1, h1), (l2, h2) = ((np.array(v.to_py()) for v in self.h.bodyAabb(b)) for b in (u["body"], u["front"]))
        return np.minimum(l1, l2), np.maximum(h1, h2)

    def _unit_info(self, name: str) -> dict:
        u = self.units[name]
        q = float(self.h.getQ(J([u["qadr"]])).to_py()[0])
        lo, hi = u["limits"]
        full = lo if u["sign"] < 0 else hi
        hlo, hhi = (np.array(v.to_py()) for v in self.h.geomAabb(u["handle"]))
        blo, bhi = self._unit_aabb(name)
        r = lambda v: [round(float(x), 3) for x in v]
        info = {"name": name, "kind": "articulated", "joint": u["type"], "position": r((blo + bhi) / 2),
                "dimensions": r(bhi - blo), "top_z": round(float(bhi[2]), 3), "container": False, "yaw": 0.0,
                "handle": r((hlo + hhi) / 2), "handle_size": r(hhi - hlo), "front_normal": [-1.0, 0.0, 0.0],
                "axis": r(u["axis"]), "joint_position": round(q, 3), "open_limit": round(full, 3),
                "open_fraction": round(max(0.0, min(1.0, q / full)) if full else 0.0, 2)}
        if u["type"] == "revolute":
            info["hinge"] = r(self.h.body(u["front"]).pos.to_py())    # the joint sits at the door body's origin
        return info

    # --- mobile base ---------------------------------------------------------------------------------
    @property
    def mobile(self) -> bool:
        """The base drives only in the kitchen (the tabletop has no room to drive in)."""
        return bool(self.emb.base_joints) and self.kind == "kitchen"

    @property
    def base_pose(self) -> list[float]:
        if not self.mobile:
            return [0.0, 0.0, 0.0]
        q = self.h.getQ(J(self.base_qadr)).to_py()
        return [self.start[0] + q[0], self.start[1] + q[1], self.start[2] + q[2]]

    def arm_base_xy(self, arm: ArmState) -> np.ndarray:
        return np.array(self.h.body(arm.base_id).pos.to_py()[:2], dtype=float)

    def _occupancy(self, radius: float, cell: float = 0.05):
        """Grid over the room; True where a base of `radius` would hit furniture or an open door."""
        lo, hi = np.array([-2.5, -2.5]), np.array([2.5, 2.5])
        n = ((hi - lo) / cell).astype(int)
        grid = np.zeros(n, dtype=bool)
        bodies = [self.objects[k] for k in self._kitchen["furniture"]] + [u[b] for u in self.units.values() for b in ("body", "front")]
        bodies += [self.h.id("body", k) for k in self._kitchen["walls"]]
        doors = {u["front"] for u in self.units.values() if u["type"] == "revolute" and abs(u["axis"][2]) > 0.9}
        for b in bodies:
            geoms = [int(g) for g in self.h.geomsOf(b).to_py()]
            for k, g in enumerate(geoms):
                blo, bhi = (np.array(v.to_py()) for v in self.h.geomAabb(g))
                if bhi[2] < 0.05 or blo[2] > self.emb.base_height:
                    continue
                if b in doors:     # a swung door: the thin slab from its hinge to its edge, not its box
                    if k == 0:
                        p0 = np.array(self.h.body(b).pos.to_py()[:2])
                        self._mark_segment(grid, lo, cell, p0, blo[:2] + bhi[:2] - p0, radius + 0.02)
                    continue
                i0 = np.clip(((blo[:2] - radius - lo) / cell).astype(int), 0, n - 1)
                i1 = np.clip(((bhi[:2] + radius - lo) / cell).astype(int), 0, n - 1)
                grid[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1] = True
        return grid, lo, cell

    @staticmethod
    def _mark_segment(grid, lo, cell, a, b, r) -> None:
        n = np.array(grid.shape)
        i0 = np.clip(((np.minimum(a, b) - r - lo) / cell).astype(int), 0, n - 1)
        i1 = np.clip(((np.maximum(a, b) + r - lo) / cell).astype(int), 0, n - 1)
        xs = lo[0] + (np.arange(i0[0], i1[0] + 1) + 0.5) * cell
        ys = lo[1] + (np.arange(i0[1], i1[1] + 1) + 0.5) * cell
        px, py = np.meshgrid(xs, ys, indexing="ij")
        d = b - a
        t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / max(float(d @ d), 1e-9), 0, 1)
        near = np.hypot(px - a[0] - t * d[0], py - a[1] - t * d[1]) < r
        grid[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1] |= near

    def plan_path(self, goal_xy, radius: float):
        """8-connected BFS on the occupancy grid, then shortcut. None if unreachable."""
        grid, lo, cell = self._occupancy(radius)
        n = grid.shape
        to_i = lambda xy: tuple(np.clip(((np.array(xy) - lo) / cell).astype(int), 0, np.array(n) - 1))
        here = self.base_pose[:2]
        start, goal = to_i(here), to_i(goal_xy)
        if grid[goal]:
            return None
        # the robot is where it is: free the cells under it so it can drive out (e.g. after a door opened toward it)
        r = int(math.ceil((radius + 0.05) / cell))
        grid[max(0, start[0] - r):start[0] + r + 1, max(0, start[1] - r):start[1] + r + 1] = False
        prev, frontier = {start: None}, [start]
        while frontier and goal not in prev:
            nxt = []
            for c in frontier:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        m = (c[0] + dx, c[1] + dy)
                        if (dx or dy) and 0 <= m[0] < n[0] and 0 <= m[1] < n[1] and not grid[m] and m not in prev:
                            prev[m] = c
                            nxt.append(m)
            frontier = nxt
        if goal not in prev:
            return None
        cells, c = [], goal
        while c is not None:
            cells.append(c)
            c = prev[c]
        pts = [lo + (np.array(c) + 0.5) * cell for c in reversed(cells)]
        pts[0], pts[-1] = np.array(here), np.array(goal_xy, dtype=float)

        def free(a, b):
            return all(not grid[to_i(a + t * (b - a))] for t in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / (cell / 2)))))
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out

    def _drive_base(self, pose) -> None:
        self._base_cmd = list(pose)
        self.h.setCtrl(J(self.base_acts), J([float(p - s) for p, s in zip(pose, self.start)]))

    def move_base(self, x: float, y: float, yaw: float, speed: float = 0.45, turn: float = 1.2) -> tuple[bool, str]:
        """Drive the base along a collision-free path, then turn to yaw. Arms keep their joint angles."""
        if not self.mobile:
            return False, "this robot's base does not move"
        path = self.plan_path([x, y], self.emb.footprint)
        if path is None:
            return False, f"no collision-free path to {[round(x, 2), round(y, 2)]}"
        every = 4
        for a, b in zip(path[:-1], path[1:]):
            d = b - a
            if np.linalg.norm(d) < 1e-3:
                continue
            if np.linalg.norm(d) > 0.6:     # short moves keep the heading (back up, step aside)
                self._turn_to(math.atan2(d[1], d[0]), turn)
            n = max(1, int(np.linalg.norm(d) / speed * self.hz / every))
            for i in range(1, n + 1):
                p = a + d * i / n
                self._drive_base([p[0], p[1], self._base_cmd[2]])
                self._step_gait(float(np.linalg.norm(d)) / n)
                self._advance(every)
        self._turn_to(yaw, turn)
        self._step_gait(0.0, stop=True)
        self.idle(0.3)
        got = self.base_pose
        if np.hypot(got[0] - x, got[1] - y) > 0.05:
            return False, f"stopped at {[round(v, 2) for v in got[:2]]}"
        return True, ""

    def _turn_to(self, yaw: float, rate: float) -> None:
        start = self._base_cmd[2]
        dy = (yaw - start + math.pi) % (2 * math.pi) - math.pi
        every = 4
        n = max(1, int(abs(dy) / rate * self.hz / every))
        for i in range(1, n + 1):
            self._drive_base([self._base_cmd[0], self._base_cmd[1], start + dy * i / n])
            self._step_gait(abs(dy) / n * 0.2)
            self._advance(every)

    def _step_gait(self, dist: float, stop: bool = False) -> None:
        """A humanoid swings its legs while the base slides (cosmetic)."""
        if not self._legs:
            return
        self._gait = 0.0 if stop else self._gait + dist / 0.35 * math.pi
        s = 0.0 if stop else math.sin(self._gait)
        ids, qs = [], []
        for side, sign in (("left", 1), ("right", -1)):
            swing, bend = sign * 0.35 * s, 0.45 * max(0.0, sign * s)
            for n, q in (("hip_pitch", -swing - bend * 0.5), ("knee", bend), ("ankle_pitch", -bend * 0.5 + swing * 0.3)):
                if self._legs[f"{side}_{n}"] >= 0:
                    ids.append(self._legs[f"{side}_{n}"])
                    qs.append(q)
        self.h.setCtrl(J(ids), J(qs))

    def _clear_spot(self, name: str, info: dict, near) -> np.ndarray:
        """A point on surface `name`, 15 cm in from its edge nearest `near`, at least 12 cm from what stands on it."""
        c, half = np.array(info["position"][:2]), np.maximum(np.array(info["dimensions"][:2]) / 2 - 0.15, 0.0)
        p = np.clip(near, c - half, c + half)
        along = 1 if abs(abs(p[0] - c[0]) - half[0]) < 1e-6 else 0      # slide along the edge we are on
        boxes = []
        for other in self.objects:
            if other == name or self.kinds.get(other) in ("surface", "furniture"):
                continue
            o = self.object_info(other)
            lo = np.array(o["position"][:2]) - np.array(o["dimensions"][:2]) / 2
            bottom = o["top_z"] - o["dimensions"][2]
            if abs(bottom - info["top_z"]) < 0.05:
                boxes.append((lo, lo + np.array(o["dimensions"][:2])))
        best, room = p, -1.0
        for step in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5):
            q = p.copy()
            q[along] = np.clip(p[along] + step, c[along] - half[along], c[along] + half[along])
            gap = min((np.linalg.norm(np.clip(q, lo, hi) - q) for lo, hi in boxes), default=1.0)
            if gap >= 0.12:
                return q
            if gap > room:       # nothing clear: the roomiest
                best, room = q, gap
        return best

    def stand_point(self, name: str, standoff: float | None = None):
        """Where to park the base to work on `name`: in front of it, facing it, in free space."""
        info = self.object_info(name)
        target = np.array(info.get("handle", info["position"])[:2], dtype=float)
        if info["kind"] in ("surface", "furniture"):     # the part of a counter nearest the robot with room to put things
            target = self._clear_spot(name, info, np.array(self.base_pose[:2]))
        if info.get("joint") == "revolute" and abs(info["axis"][2]) > 0.9:
            # stand beside a swinging door, away from its hinge, so the door clears the base
            side = target - np.array(info["hinge"][:2])
            side -= np.dot(side, info["front_normal"][:2]) * np.array(info["front_normal"][:2])
            u = self.units.get(name, {})
            low = u and float(self.h.bodyAabb(u["front"]).to_py()[0][2]) < self.emb.base_height
            # a narrow door swinging as low as the base: park clear of its sweep (its handle stays in reach)
            aside = 0.05 + self.emb.footprint if low and (u.get("width") or 1.0) <= 0.45 else 0.15
            target = target + side / (np.linalg.norm(side) + 1e-9) * aside
        standoff = standoff or self.emb.standoff
        if info.get("joint") == "revolute" and abs(info["axis"][2]) < 0.1:
            standoff += 0.15    # a door that folds down comes toward the robot
        grid, lo, cell = self._occupancy(self.emb.footprint)
        n = np.array(grid.shape)
        options = [np.array(info["front_normal"][:2])] if "front_normal" in info else []
        options += [np.array([math.cos(a), math.sin(a)]) for a in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
        here, best = np.array(self.base_pose[:2]), None
        for k, d in enumerate(options):
            for extra in (0.0, 0.05, 0.1, 0.2, 0.3):
                pt = target + d * (standoff + extra)
                if not grid[tuple(np.clip(((pt - lo) / cell).astype(int), 0, n - 1))]:
                    cost = np.linalg.norm(pt - here) + extra * 10 - (1.0 if k == 0 and "front_normal" in info else 0)
                    if best is None or cost < best[0]:
                        best = (cost, pt, math.atan2(-d[1], -d[0]))
                    break
        return None if best is None else (float(best[1][0]), float(best[1][1]), float(best[2]))

    def relations(self) -> set[str]:
        """on(A, B) / inside(A, B) from contacts whose normal is mostly vertical; holding(arm, A)."""
        h = self.h
        rels = {f"holding({k}, {a.attached[0]})" for k, a in self.arms.items() if a.attached}
        held = {a.attached[0] for a in self.arms.values() if a.attached}
        names = self.owner
        for g1, g2, nx, ny, nz, dist in h.contacts().to_py():
            b1, b2 = h.bodyOfGeom(int(g1)), h.bodyOfGeom(int(g2))
            for top, bottom, up in ((b1, b2, -nz), (b2, b1, nz)):     # the normal points from geom1 to geom2
                name = names.get(top)
                if name is None or name in held or self.kinds.get(name) not in ("object", "container") or up < 0.6:
                    continue
                support = names.get(bottom) or (h.name("geom", int(g2 if top == b1 else g1)) if bottom == 0 else None)
                if not support or support == name:
                    continue
                deep = self.kinds.get(support) == "articulated" or (
                    self.kinds.get(support) == "container" and self.dims[support][2] >= 0.035)
                rels.add(f"{'inside' if deep else 'on'}({name}, {support})")
        return rels

    def checkpoint(self):
        return self.h.save(), {k: (a.finger_frac, a.attached, list(a.cmd or [])) for k, a in self.arms.items()}

    def restore(self, ck) -> None:
        state, arms = ck
        self.h.load(state)
        for k, (frac, att, cmd) in arms.items():
            a = self.arms[k]
            a.finger_frac, a.attached, a.cmd = frac, att, cmd or None
            self._drive(a, a.cmd)
        self.publish(self.frame_msg())

    def render_png(self, width: int = 640, height: int = 480) -> bytes | None:
        return None            # no camera images in the browser showcase yet

    def close(self) -> None:
        pass


# --- small math (quaternions x y z w, like PyBullet) ----------------------------------------------------
def quat_from_euler(rpy):
    r, p, y = (float(v) / 2 for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


def mulq(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def conj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def rotate(q, v) -> np.ndarray:
    return np.array(mulq(mulq(q, [float(v[0]), float(v[1]), float(v[2]), 0.0]), conj(q))[:3])


def yaw_of(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_half(a: float) -> float:
    """Wrap to (-pi/2, pi/2]: a parallel grasp at a and a + pi is the same."""
    while a > math.pi / 2:
        a -= math.pi
    while a <= -math.pi / 2:
        a += math.pi
    return a


def slerp(q0, q1, t):
    q0, q1 = np.array(q0, dtype=float), np.array(q1, dtype=float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return list(q / np.linalg.norm(q))
    th = math.acos(d)
    return list((math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th))

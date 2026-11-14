"""Headless PyBullet world: a robot (one or more arms) at a table with scene objects.

The world knows nothing about the web. It calls `publish(msg)` with scene/frame messages
and `on_step()` after every physics step (the worker uses it to raise on interrupts).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pybullet as pb
import pybullet_data
from pybullet_utils.bullet_client import BulletClient

from . import kitchen
from .embodiments import EMBODIMENTS, Arm, Embodiment
from .scenes import SCENES

DATA = pybullet_data.getDataPath()
ASSETS = str(Path(__file__).resolve().parents[2] / "assets")
HZ = 240
PUBLISH_EVERY = 8              # 30 Hz to the browser
TABLE_BACK, TABLE_HALF_Y, TABLE_T = 0.6, 0.5, 0.04
GEOM = {pb.GEOM_BOX: "box", pb.GEOM_SPHERE: "sphere", pb.GEOM_CYLINDER: "cylinder",
        pb.GEOM_CAPSULE: "capsule", pb.GEOM_MESH: "mesh", pb.GEOM_PLANE: "plane"}


@dataclass
class ArmState:
    spec: Arm
    body: int
    joints: list[int]
    ee: int
    fingers: list[tuple[int, float, float]]
    home: list[float] = field(default_factory=list)
    finger_frac: float = 0.0              # 0 open, 1 closed
    attached: tuple[str, int] | None = None   # (object name, constraint id)
    ee_inertial_orn: tuple = (0, 0, 0, 1)
    close_dir: tuple = (0.0, 1.0, 0.0)   # direction the fingers close along, in the ee frame


class World:
    def __init__(self, embodiment: str = "panda", scene: str = "cubes",
                 publish: Callable[[dict], None] | None = None,
                 on_step: Callable[[], None] | None = None,
                 realtime: bool = True, speed: float = 1.0):
        self.emb: Embodiment = EMBODIMENTS[embodiment]
        self.scene_name = scene
        self.publish = publish or (lambda msg: None)
        self.on_step = on_step or (lambda: None)
        self.realtime, self.speed = realtime, speed
        self.p = BulletClient(connection_mode=pb.DIRECT)
        self.p.setAdditionalSearchPath(DATA)
        self.p.setGravity(0, 0, -9.81)
        self.p.setTimeStep(1.0 / HZ)
        self.steps = 0
        self._wall0 = time.monotonic()
        self._sim0 = 0
        self.objects: dict[str, int] = {}       # every named thing get_object() knows
        self.static: set[str] = set()
        self.kinds: dict[str, str] = {}          # object | container | surface | furniture | articulated
        self.dims: dict[str, list[float]] = {}
        self.units: dict[str, dict] = {}         # articulated: joint link, handle link, type, open sign, limits
        self.grasp_local: dict[str, list] = {}   # scanned objects: where the body is, relative to the box center
        self.materials: dict[tuple, str] = {}    # rgba -> material hint for the browser (steel, glass, ...)
        self.body_names: dict[int, str] = {}     # for the browser: what each body is
        self.obstacles: list[int] = []           # static bodies the base must not drive into
        self.robots: list[int] = []
        self.arms: dict[str, ArmState] = {}
        spec = SCENES[scene]
        self.kind = spec.get("kind", "tabletop")
        self.floor_level = 0.0 if self.kind == "kitchen" else self.emb.floor_z
        self.base_pose = list(spec.get("robot_start", (0.0, 0.0, 0.0)))   # x, y, yaw of the robot's frame
        self._offsets: dict[int, tuple] = {}
        self._gait = 0.0
        self._build()
        self._nodes = self._collect_nodes()

    # --- construction -----------------------------------------------------------------
    def _build(self) -> None:
        if self.kind == "kitchen":
            kitchen.build(self)
        else:
            self._build_furniture()
        for spec in self.emb.bodies:
            self.robots.append(self._load_body(spec))
        start = self._pose_tf(self.base_pose)
        for b in self.robots:   # each body's pose in the robot frame, so the base can move them together
            self._offsets[b] = self.p.multiplyTransforms(*self.p.invertTransform(*start), *self.p.getBasePositionAndOrientation(b))
        self._body_info = {b: self._joint_info(b) for b in self.robots}
        self._kin = self._kinematic_copy()
        for spec in self.emb.arms:
            self.arms[spec.name] = self._make_arm(spec)
        for b in self.robots:       # hold every joint that no arm drives (legs, waist)
            for j in self._body_info[b]["movable"]:
                self.p.setJointMotorControl2(b, j, self.p.POSITION_CONTROL,
                                             targetPosition=self.p.getJointState(b, j)[0], force=500)
        for arm in self.arms.values():
            self._drive(arm, arm.home)
        if self.kind != "kitchen":
            for obj in SCENES[self.scene_name]["objects"]:
                self.add_object(obj, offset=self.emb.scene_offset)
        self.settle(60)

    def _build_furniture(self) -> None:
        p, e = self.p, self.emb
        front = e.table_front
        hx, hy, ht = (TABLE_BACK - front) / 2, TABLE_HALF_Y, TABLE_T / 2
        wood = [0.62, 0.52, 0.40, 1]
        leg_h = -e.floor_z - TABLE_T
        leg = [0.025, 0.025, leg_h / 2]
        corners = [(sx * (hx - 0.05), sy * (hy - 0.05), -ht - leg_h / 2) for sx in (-1, 1) for sy in (-1, 1)]
        self.table = p.createMultiBody(
            0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, ht]),
            p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, ht], rgbaColor=wood),
            basePosition=[front + hx, 0, -ht],
            linkMasses=[0] * 4, linkCollisionShapeIndices=[-1] * 4,
            linkVisualShapeIndices=[p.createVisualShape(p.GEOM_BOX, halfExtents=leg, rgbaColor=wood) for _ in corners],
            linkPositions=corners, linkOrientations=[[0, 0, 0, 1]] * 4,
            linkInertialFramePositions=[[0, 0, 0]] * 4, linkInertialFrameOrientations=[[0, 0, 0, 1]] * 4,
            linkParentIndices=[0] * 4, linkJointTypes=[p.JOINT_FIXED] * 4, linkJointAxis=[[0, 0, 1]] * 4)
        self.floor = p.createMultiBody(
            0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[2, 2, 0.01]),
            p.createVisualShape(p.GEOM_BOX, halfExtents=[2, 2, 0.01], rgbaColor=[0.86, 0.85, 0.83, 1]),
            basePosition=[0, 0, e.floor_z - 0.01])
        self.body_names.update({self.table: "table", self.floor: "floor"})
        self.materials[(0.86, 0.85, 0.83, 1.0)] = "tile"

    def _load_body(self, spec) -> int:
        p = self.p
        urdf = f"{ASSETS}/{spec.urdf}" if spec.urdf.startswith("robots/") else f"{DATA}/{spec.urdf}"
        offset = list(spec.pos)
        if self.kind == "kitchen":   # tabletop placements are absolute; here bodies sit around the robot frame
            first = self.emb.bodies[0].pos
            offset = [offset[0] - first[0], offset[1] - first[1], offset[2]]
        pos, orn = p.multiplyTransforms(*self._pose_tf(self.base_pose), offset, p.getQuaternionFromEuler(spec.rpy))
        b = p.loadURDF(urdf, basePosition=pos, baseOrientation=orn, useFixedBase=True,
                       flags=p.URDF_USE_INERTIA_FROM_FILE)
        if spec.stand_on_floor:
            low = min([p.getAABB(b, -1)[0][2]] + [p.getAABB(b, j)[0][2] for j in range(p.getNumJoints(b))])
            cpos, corn = p.getBasePositionAndOrientation(b)
            p.resetBasePositionAndOrientation(b, [cpos[0], cpos[1], cpos[2] + self.floor_level - low], corn)
        return b

    def _pose_tf(self, pose):
        return [pose[0], pose[1], 0.0], self.p.getQuaternionFromEuler([0, 0, pose[2]])

    def _joint_info(self, b: int) -> dict:
        p = self.p
        joints = {p.getJointInfo(b, j)[1].decode(): j for j in range(p.getNumJoints(b))}
        links = {p.getJointInfo(b, j)[12].decode(): j for j in range(p.getNumJoints(b))}
        movable = [j for j in range(p.getNumJoints(b)) if p.getJointInfo(b, j)[2] != p.JOINT_FIXED]
        info = [p.getJointInfo(b, j) for j in movable]
        lower = [i[8] for i in info]
        upper = [i[9] for i in info]
        return {"joints": joints, "links": links, "movable": movable, "lower": lower, "upper": upper,
                "ranges": [max(u - l, 0.1) for l, u in zip(lower, upper)]}

    def _kinematic_copy(self) -> tuple:
        """Same robots in a second, physics-free client, so IK can iterate and restart freely."""
        k = BulletClient(connection_mode=pb.DIRECT)
        k.setAdditionalSearchPath(DATA)
        bodies = {}
        for spec, b in zip(self.emb.bodies, self.robots):
            urdf = f"{ASSETS}/{spec.urdf}" if spec.urdf.startswith("robots/") else f"{DATA}/{spec.urdf}"
            kb = k.loadURDF(urdf, useFixedBase=True, flags=k.URDF_USE_INERTIA_FROM_FILE)   # same inertial frames as the real one
            k.resetBasePositionAndOrientation(kb, *self.p.getBasePositionAndOrientation(b))
            bodies[b] = kb
        return k, bodies

    def _make_arm(self, spec: Arm) -> ArmState:
        p, b = self.p, self.robots[spec.body]
        info = self._body_info[b]
        joints = [info["joints"][n] for n in spec.joints]
        ee = info["links"][spec.ee_link]
        fingers = [(info["joints"][n], o, c) for n, o, c in spec.fingers]
        arm = ArmState(spec, b, joints, ee, fingers)
        for j, o, _ in fingers:
            p.resetJointState(b, j, o)
        arm.ee_inertial_orn = p.getLinkState(b, ee)[3]
        if len(fingers) >= 2:      # measure the finger closing direction once, in the ee frame
            es = p.getLinkState(b, ee, computeForwardKinematics=True)
            inv = p.invertTransform(es[4], es[5])
            fa = p.multiplyTransforms(*inv, p.getLinkState(b, fingers[0][0])[4], [0, 0, 0, 1])[0]
            fb = p.multiplyTransforms(*inv, p.getLinkState(b, fingers[-1][0])[4], [0, 0, 0, 1])[0]
            d = np.subtract(fb, fa)
            if np.linalg.norm(d) > 1e-6:
                arm.close_dir = tuple(d / np.linalg.norm(d))
        for name in spec.ghost_links:
            p.setCollisionFilterGroupMask(b, info["links"][name], 0, 0)
        if spec.home is not None:
            arm.home = list(spec.home)
            for j, q in zip(joints, arm.home):
                p.resetJointState(b, j, q)
        else:   # solve IK to the ready point from several starts, keep the best
            quat = p.getQuaternionFromEuler(spec.down_rpy)
            rng = np.random.default_rng(0)
            info = self._body_info[b]
            lim = [(info["lower"][info["movable"].index(j)], info["upper"][info["movable"].index(j)]) for j in joints]
            seeds = [[min(max(0.0, lo), hi) for lo, hi in lim]] + [
                [rng.uniform(max(lo, -2), min(hi, 2)) for lo, hi in lim] for _ in range(24)]
            sols = [self._ik(arm, spec.ready, quat, seed=sd, nullspace=False, full=True, search=False) for sd in seeds]
            good = [q for q, e in sols if e < 0.005]
            # among accurate solutions prefer the most neutral posture
            arm.home = min(good, key=lambda q: float(np.sum(np.square(q)))) if good else min(sols, key=lambda r: r[1])[0]
            for j, q in zip(joints, arm.home):
                p.resetJointState(b, j, q)
        return arm

    # --- registry (kitchen.py and tabletop scenes add things through these) ------------
    def add_static(self, name, col, vis, pos, kind="furniture", obstacle=True) -> int:
        body = self.p.createMultiBody(0, col, vis, basePosition=pos)
        self.body_names[body] = name
        if kind in ("surface", "furniture"):
            self.objects[name], self.kinds[name] = body, kind
            self.static.add(name)
            lo, hi = self.p.getAABB(body)
            self.dims[name] = [round(h - l, 3) for l, h in zip(lo, hi)]
        if obstacle:
            self.obstacles.append(body)
        return body

    def add_unit(self, name, body, joint_link, handle_link, jtype, open_sign, limits, friction) -> None:
        p = self.p
        p.changeDynamics(body, joint_link, jointLowerLimit=limits[0], jointUpperLimit=limits[1], jointDamping=0.5)
        for j in range(p.getNumJoints(body)):
            if p.getJointInfo(body, j)[2] != p.JOINT_FIXED:
                p.setJointMotorControl2(body, j, p.VELOCITY_CONTROL, targetVelocity=0, force=friction)
        self.objects[name], self.kinds[name] = body, "articulated"
        self.static.add(name)
        self.body_names[body] = name
        lo, hi = self._aabb(body)
        self.dims[name] = [round(h - l, 3) for l, h in zip(lo, hi)]
        self.units[name] = {"joint": joint_link, "handle": handle_link, "type": jtype, "sign": open_sign,
                            "limits": limits, "normal": [-1.0, 0.0, 0.0]}
        self.obstacles.append(body)

    def add_object(self, spec: dict, offset=(0.0, 0.0)) -> None:
        p = self.p
        rgba = spec.get("rgba", [0.7, 0.7, 0.7, 1])
        x, y, z = spec["pos"]
        x, y = x + offset[0], y + offset[1]
        mass = 0 if spec.get("static") else spec.get("mass", 0.1)
        if spec["shape"] == "box":
            half = [s / 2 for s in spec["size"]]
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba)
            body = p.createMultiBody(mass, col, vis, basePosition=[x, y, z + half[2]])
            dims = list(spec["size"])
        elif spec["shape"] == "cylinder":
            r, h = spec["radius"], spec["height"]
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=h)
            vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h, rgbaColor=rgba)
            body = p.createMultiBody(mass, col, vis, basePosition=[x, y, z + h / 2])
            dims = [2 * r, 2 * r, h]
        elif spec["shape"] == "sphere":
            r = spec["radius"]
            body = p.createMultiBody(mass, p.createCollisionShape(p.GEOM_SPHERE, radius=r),
                                     p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=rgba), basePosition=[x, y, z + r])
            p.changeDynamics(body, -1, rollingFriction=0.002, spinningFriction=0.002)
            dims = [2 * r] * 3
        elif spec["shape"] == "ycb":   # scanned kitchen object (assets/objects/ycb, see scripts/vendor_ycb.py)
            d = f"{ASSETS}/objects/ycb/{spec['model']}"
            verts = _obj_vertices(f"{d}/collision.obj")
            lo, hi = verts.min(0), verts.max(0)
            center = (lo + hi) / 2
            orn = p.getQuaternionFromEuler([0, 0, spec.get("yaw", 0.0)])
            body = p.createMultiBody(
                mass, p.createCollisionShape(p.GEOM_MESH, fileName=f"{d}/collision.obj"),
                p.createVisualShape(p.GEOM_MESH, fileName=f"{d}/visual.obj"),
                # basePosition is the mesh origin; shift it so the object's box center lands on (x, y)
                basePosition=list(np.array([x, y, z - lo[2] + 0.002]) - np.array(p.multiplyTransforms(
                    [0, 0, 0], orn, [center[0], center[1], 0.0], [0, 0, 0, 1])[0])),
                baseOrientation=orn, baseInertialFramePosition=list(center))
            dims = [round(float(v), 3) for v in hi - lo]
            # curved objects (a banana) don't occupy their box center: grasp the middle slice of the body
            long_axis = int(np.argmax(hi[:2] - lo[:2]))
            mid = (lo[long_axis] + hi[long_axis]) / 2
            vis = _obj_vertices(f"{d}/visual.obj")
            slab = vis[np.abs(vis[:, long_axis] - mid) < 0.01]
            g = slab[:, :2].mean(0) if len(slab) else center[:2]
            self.grasp_local[spec["name"]] = [float(g[0] - center[0]), float(g[1] - center[1]), 0.0]
        elif spec["shape"] == "bowl":
            body, dims = self._bowl(spec["radius"], spec["height"], rgba, [x, y, z])
        else:
            raise ValueError(f"unknown shape {spec['shape']}")
        if not spec.get("static"):
            # rubbery fingertips on plastic/cardboard; small rolling and spinning friction so round things settle
            p.changeDynamics(body, -1, lateralFriction=0.8, spinningFriction=0.002, rollingFriction=0.0005,
                             restitution=0.05)
        self.objects[spec["name"]] = body
        self.body_names[body] = spec["name"]
        self.dims[spec["name"]] = dims
        self.kinds[spec["name"]] = spec.get("kind") or ("container" if spec["shape"] == "bowl" else "object")
        if spec.get("static"):
            self.static.add(spec["name"])

    def _bowl(self, r, h, rgba, pos):
        """Static open container: a thin disk plus a ring of wall boxes, one link each."""
        p, n, t = self.p, 24, 0.006
        base_c = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=t)
        base_v = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=t, rgbaColor=rgba)
        wall_half = [t / 2, r * math.tan(math.pi / n) + t / 2, h / 2]
        cols, viss, poss, orns = [], [], [], []
        for i in range(n):
            a = 2 * math.pi * i / n
            cols.append(p.createCollisionShape(p.GEOM_BOX, halfExtents=wall_half))
            viss.append(p.createVisualShape(p.GEOM_BOX, halfExtents=wall_half, rgbaColor=rgba))
            poss.append([r * math.cos(a), r * math.sin(a), h / 2])
            orns.append(p.getQuaternionFromEuler([0, 0, a]))
        body = p.createMultiBody(
            0, base_c, base_v, basePosition=[pos[0], pos[1], pos[2] + t / 2],
            linkMasses=[0] * n, linkCollisionShapeIndices=cols, linkVisualShapeIndices=viss,
            linkPositions=poss, linkOrientations=orns, linkInertialFramePositions=[[0, 0, 0]] * n,
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * n, linkParentIndices=[0] * n,
            linkJointTypes=[p.JOINT_FIXED] * n, linkJointAxis=[[0, 0, 1]] * n)
        return body, [2 * r, 2 * r, h]

    # --- messages to the browser ------------------------------------------------------
    def _collect_nodes(self) -> list[tuple[int, int, list[dict]]]:
        """One node per (body, link) with visuals. Visual frames are relative to the URDF link frame."""
        p, nodes = self.p, {}
        hidden = {(b, self._body_info[b]["links"][n]) for b in self.robots for n in self.emb.hide_links
                  if n in self._body_info[b]["links"]}
        bodies = list(dict.fromkeys([*self.body_names, *self.robots, *self.objects.values()]))
        for b in bodies:
            for v in p.getVisualShapeData(b):
                link, geom, dims, mesh, pos, orn, rgba = v[1], v[2], v[3], v[4], v[5], v[6], v[7]
                if (b, link) in hidden:
                    continue
                vis = {"geom": GEOM.get(geom, "box"), "pos": list(pos), "quat": list(orn), "rgba": list(rgba)}
                material = self.materials.get(tuple(round(c, 2) for c in rgba))
                if material and b not in self.robots:
                    vis["material"] = material
                if geom == pb.GEOM_MESH:
                    path = mesh.decode() if isinstance(mesh, bytes) else mesh
                    if path.startswith(DATA):
                        vis["mesh"] = "/assets/pybullet_data" + path[len(DATA):]
                    elif path.startswith(ASSETS):
                        vis["mesh"] = "/assets" + path[len(ASSETS):]
                        if path.endswith("/visual.obj"):    # YCB: the browser gets the textured GLB
                            vis["mesh"] = vis["mesh"][: -len("visual.obj")] + "model.glb"
                            vis["textured"] = True
                    else:
                        continue
                    vis["scale"] = list(dims)
                elif geom == pb.GEOM_BOX:
                    vis["size"] = list(dims)
                elif geom == pb.GEOM_SPHERE:
                    vis["radius"] = dims[0]
                elif geom in (pb.GEOM_CYLINDER, pb.GEOM_CAPSULE):
                    vis["length"], vis["radius"] = dims[0], dims[1]
                nodes.setdefault((b, link), []).append(vis)
        return [(b, l, vis) for (b, l), vis in nodes.items()]

    def _body_name(self, b: int) -> str:
        return "robot" if b in self.robots else self.body_names.get(b, "thing")

    def camera(self) -> dict:
        if self.kind == "kitchen":
            return {"pos": [-3.0, -2.5, 2.5], "target": [0.15, 0.0, 0.55], "extent": 3.0}
        return {"pos": [0.9, -0.9, 0.75], "target": [0.0, 0.0, 0.1], "extent": 1.0}

    def scene_msg(self) -> dict:
        return {
            "type": "scene", "embodiment": self.emb.name, "scene": self.scene_name, "tint": self.emb.tint,
            "camera": self.camera(),
            "nodes": [{"body": self._body_name(b), "link": l, "visuals": vis} for b, l, vis in self._nodes],
            "frame": self.frame_msg()["poses"],
        }

    def _link_pose(self, body: int, link: int):
        p = self.p
        if link == -1:
            pos, orn = p.getBasePositionAndOrientation(body)
            ipos, iorn = p.getDynamicsInfo(body, -1)[3:5]
            return p.multiplyTransforms(pos, orn, *p.invertTransform(ipos, iorn))
        s = p.getLinkState(body, link)
        return s[4], s[5]

    def frame_msg(self) -> dict:
        poses = []
        for b, l, _ in self._nodes:
            pos, orn = self._link_pose(b, l)
            poses.append([round(x, 4) for x in (*pos, *orn)])
        return {"type": "frame", "t": round(self.steps / HZ, 3), "poses": poses}

    # --- stepping ---------------------------------------------------------------------
    def step(self) -> None:
        self.p.stepSimulation()
        self.steps += 1
        if self.steps % PUBLISH_EVERY == 0:
            self.publish(self.frame_msg())
            if self.realtime:
                target = self._wall0 + (self.steps - self._sim0) / (HZ * self.speed)
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -0.5:      # fell behind (e.g. waited on an LLM); don't fast-forward
                    self._wall0, self._sim0 = time.monotonic(), self.steps
        self.on_step()

    def settle(self, n: int) -> None:
        for _ in range(n):
            self.p.stepSimulation()
        self.steps += n

    def idle(self, seconds: float) -> None:
        for _ in range(max(1, int(seconds * HZ))):
            self.step()

    # --- arms -------------------------------------------------------------------------
    def joints(self, arm: ArmState) -> list[float]:
        return [self.p.getJointState(arm.body, j)[0] for j in arm.joints]

    def _drive(self, arm: ArmState, q=None) -> None:
        p = self.p
        q = q if q is not None else self.joints(arm)
        p.setJointMotorControlArray(arm.body, arm.joints, p.POSITION_CONTROL, targetPositions=q,
                                    forces=[240.0] * len(q), positionGains=[0.05] * len(q))
        for j, o, c in arm.fingers:
            p.setJointMotorControl2(arm.body, j, p.POSITION_CONTROL,
                                    targetPosition=o + (c - o) * arm.finger_frac, force=40)

    def hold(self) -> None:
        """Freeze every arm where it is (after an interrupt)."""
        for arm in self.arms.values():
            self._drive(arm)

    def tcp_pose(self, arm: ArmState):
        p = self.p
        s = p.getLinkState(arm.body, arm.ee, computeForwardKinematics=True)
        return p.multiplyTransforms(s[4], s[5], arm.spec.tcp_offset, [0, 0, 0, 1])

    def down_quat(self, arm: ArmState, yaw: float = 0.0):
        r, pch, y = arm.spec.down_rpy
        top = self.p.getQuaternionFromEuler([r, pch, y])
        return self.p.multiplyTransforms([0, 0, 0], self.p.getQuaternionFromEuler([0, 0, yaw]), [0, 0, 0], top)[1]

    def ee_yaw(self, arm: ArmState, closing_yaw: float) -> float:
        """The ee yaw (for down_quat) that makes the fingers close along world direction closing_yaw."""
        d = self.p.multiplyTransforms([0, 0, 0], self.down_quat(arm, 0.0), arm.close_dir, [0, 0, 0, 1])[0]
        return closing_yaw - math.atan2(d[1], d[0])

    def best_down_quat(self, arm: ArmState, pos, yaw: float = 0.0):
        """Top-grasp orientation at pos; a parallel gripper flipped 180 deg grips the same, so take the reachable one."""
        if not arm.spec.orient:
            return None
        cands = [self.down_quat(arm, yaw)]
        if arm.spec.gripper != "hand":
            cands.append(self.down_quat(arm, yaw + math.pi))
        return min(cands, key=lambda q: self._ik(arm, pos, q, full=True)[1])

    def _ik(self, arm: ArmState, pos, quat, seed=None, nullspace: bool | None = None, full: bool = False,
            iters: int = 6, search: bool = True):
        """Joint targets for the arm's tool point at pos/quat. If the first start gets stuck in a
        local minimum, retry from home, a neutral pose, and the mirror of the other arm."""
        q, err = self._ik_once(arm, pos, quat, seed, nullspace, iters)
        if search and err > 0.005:
            for sd in self._seeds(arm):
                q2, e2 = self._ik_once(arm, pos, quat, sd, nullspace, iters)
                if e2 < err:
                    q, err = q2, e2
                if err < 0.002:
                    break
        return (q, err) if full else q

    def _seeds(self, arm: ArmState) -> list[list[float]]:
        info = self._body_info[arm.body]
        lim = [(info["lower"][info["movable"].index(j)], info["upper"][info["movable"].index(j)]) for j in arm.joints]
        seeds = [list(arm.home)] if arm.home else []
        seeds.append([min(max(0.0, lo), hi) for lo, hi in lim])
        for other in self.arms.values():
            if other is not arm and len(other.joints) == len(arm.joints):
                q = self.joints(other)
                # mirrored humanoid/bimanual arms: roll and yaw joints flip sign
                seeds.append([v if "pitch" in n or "elbow" in n else -v
                              for v, n in zip(q, arm.spec.joints)])
                seeds.append(q)
        return seeds

    def _ik_once(self, arm: ArmState, pos, quat, seed, nullspace, iters):
        k, kb = self._kin[0], self._kin[1][arm.body]
        info = self._body_info[arm.body]
        k.resetBasePositionAndOrientation(kb, *self.p.getBasePositionAndOrientation(arm.body))   # mobile bases move
        for j in info["movable"]:
            k.resetJointState(kb, j, self.p.getJointState(arm.body, j)[0])
        if seed is not None:
            for j, q in zip(arm.joints, seed):
                k.resetJointState(kb, j, q)
        if not arm.spec.orient:
            return self._ik_position(arm, k, kb, info, pos, iters)
        lpos, lorn = k.multiplyTransforms(pos, quat, *k.invertTransform(arm.spec.tcp_offset, [0, 0, 0, 1]))
        # pybullet IK matches the link-frame position but the inertial-frame orientation
        ik_orn = k.multiplyTransforms([0, 0, 0], lorn, [0, 0, 0], arm.ee_inertial_orn)[1]
        use_ns = self.emb.nullspace_ik if nullspace is None else nullspace
        ns = {}
        if use_ns and arm.home:
            rest = [k.getJointState(kb, j)[0] for j in info["movable"]]
            for j, q in zip(arm.joints, arm.home):
                rest[info["movable"].index(j)] = q
            ns = dict(lowerLimits=info["lower"], upperLimits=info["upper"], jointRanges=info["ranges"], restPoses=rest)
        q, err = None, float("inf")
        for _ in range(iters):
            sol = k.calculateInverseKinematics(kb, arm.ee, lpos, ik_orn, maxNumIterations=100,
                                               residualThreshold=1e-5, **ns)
            cand = [sol[info["movable"].index(j)] for j in arm.joints]
            cand = [min(max(c, info["lower"][info["movable"].index(j)]), info["upper"][info["movable"].index(j)])
                    if info["upper"][info["movable"].index(j)] > info["lower"][info["movable"].index(j)] else c
                    for c, j in zip(cand, arm.joints)]
            for j, c in zip(arm.joints, cand):
                k.resetJointState(kb, j, c)
            s = k.getLinkState(kb, arm.ee, computeForwardKinematics=True)
            e = float(np.linalg.norm(np.subtract(s[4], lpos)))
            e += 0.05 * (1 - abs(float(np.dot(s[5], lorn))))     # orientation, weakly
            if e < err:
                q, err = cand, e
            if e < 5e-4:
                break
        return q, err

    def _ik_position(self, arm, k, kb, info, pos, iters):
        """Tool-point position only; null space pulls the posture toward home."""
        mv = info["movable"]
        rest = [k.getJointState(kb, j)[0] for j in mv]
        for j, q in zip(arm.joints, arm.home):
            rest[mv.index(j)] = q
        ns = dict(lowerLimits=info["lower"], upperLimits=info["upper"], jointRanges=info["ranges"], restPoses=rest)
        q, err = None, float("inf")
        for _ in range(iters):
            s = k.getLinkState(kb, arm.ee, computeForwardKinematics=True)
            # aim the ee link so that its tool point lands on pos, at the current hand orientation
            off = np.subtract(k.multiplyTransforms(s[4], s[5], arm.spec.tcp_offset, [0, 0, 0, 1])[0], s[4])
            sol = k.calculateInverseKinematics(kb, arm.ee, list(np.subtract(pos, off)), maxNumIterations=100,
                                               residualThreshold=1e-5, **ns)
            cand = [min(max(sol[mv.index(j)], info["lower"][mv.index(j)]), info["upper"][mv.index(j)]) for j in arm.joints]
            for j, c in zip(arm.joints, cand):
                k.resetJointState(kb, j, c)
            s = k.getLinkState(kb, arm.ee, computeForwardKinematics=True)
            tcp = k.multiplyTransforms(s[4], s[5], arm.spec.tcp_offset, [0, 0, 0, 1])[0]
            e = float(np.linalg.norm(np.subtract(tcp, pos)))
            if e < err:
                q, err = cand, e
            if e < 1e-3:
                break
        return q, err

    def move_tcp(self, arm: ArmState, pos, quat=None, speed: float = 0.25, timeout_s: float = 8.0) -> bool:
        """Straight-line Cartesian move of one arm's tool point. Returns whether it got there."""
        start_pos, start_q = self.tcp_pose(arm)
        quat = quat if quat is not None else start_q
        dist = float(np.linalg.norm(np.subtract(pos, start_pos)))
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(start_q, quat)))))
        n = max(int(max(dist / speed, ang / 1.5) * HZ), 30)
        cmd = np.array(self.joints(arm))

        def toward(q):   # rate-limit joint targets so an IK branch flip can't swing the arm
            nonlocal cmd
            cmd = cmd + np.clip(np.array(q) - cmd, -0.04, 0.04)
            self._drive(arm, cmd.tolist())

        for i in range(1, n + 1):
            if i % 4 == 1 or i == n:
                s = i / n
                s = s * s * (3 - 2 * s)
                wp = np.add(start_pos, s * np.subtract(pos, start_pos))
                q, err = self._ik(arm, wp, _slerp(start_q, quat, s), seed=cmd, full=True)
                if err > 0.02:      # out of reach: stop at the last reachable point
                    self.idle(0.3)
                    return False
                toward(q)
            self.step()
        goal = self._ik(arm, pos, quat, seed=cmd)
        last = np.array(self.tcp_pose(arm)[0])
        for i in range(int(timeout_s * HZ)):
            here = np.array(self.tcp_pose(arm)[0])
            if np.linalg.norm(here - pos) < 0.004 and np.allclose(cmd, goal, atol=1e-3):
                break
            if i % 24 == 23:     # stopped moving short of the target: it won't get closer
                if np.allclose(cmd, goal, atol=1e-3) and np.linalg.norm(here - last) < 0.0005:
                    break
                last = here
            if i % 4 == 0:
                toward(goal)
            self.step()
        return float(np.linalg.norm(np.subtract(self.tcp_pose(arm)[0], pos))) < 0.015

    def follow(self, arm: ArmState, points, steps_per_point: int = 3) -> tuple[bool, str]:
        """Track a list of [x, y, z, yaw] tool poses (pointing down), like a trajectory streamed to a robot.
        Stops at the first unreachable point."""
        if not points:
            return True, ""
        offset = 0.0
        if arm.spec.orient:   # a parallel gripper flipped 180 deg is the same grasp; keep one flip for the whole path
            p0 = [float(v) for v in points[0][:3]]
            y0 = self.ee_yaw(arm, float(points[0][3]) if len(points[0]) > 3 else 0.0)
            if self._ik(arm, p0, self.down_quat(arm, y0 + math.pi), full=True)[1] < self._ik(arm, p0, self.down_quat(arm, y0), full=True)[1]:
                offset = math.pi
        cmd = np.array(self.joints(arm))
        goal = cmd
        for i, pt in enumerate(points):
            pos = [float(v) for v in pt[:3]]
            yaw = self.ee_yaw(arm, float(pt[3]) if len(pt) > 3 else 0.0)   # rotation = finger closing direction
            quat = self.down_quat(arm, yaw + offset) if arm.spec.orient else None
            goal, err = self._ik(arm, pos, quat, seed=cmd, full=True)
            if err > 0.03:
                self.idle(0.2)
                return False, f"point {i} {[round(v, 3) for v in pos]} is out of reach"
            cmd = cmd + np.clip(np.array(goal) - cmd, -0.04, 0.04)
            self._drive(arm, cmd.tolist())
            for _ in range(steps_per_point):
                self.step()
        for _ in range(int(2 * HZ)):     # settle on the last point
            if np.allclose(cmd, goal, atol=1e-3):
                break
            cmd = cmd + np.clip(np.array(goal) - cmd, -0.04, 0.04)
            self._drive(arm, cmd.tolist())
            for _ in range(4):
                self.step()
        self.idle(0.15)
        return True, ""

    def move_joints(self, arm: ArmState, q, seconds: float = 1.0) -> None:
        q0 = self.joints(arm)
        n = max(int(seconds * HZ), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self._drive(arm, [a + (b - a) * s for a, b in zip(q0, q)])
            self.step()

    def holding(self, name: str) -> ArmState | None:
        return next((a for a in self.arms.values() if a.attached and a.attached[0] == name), None)

    def nearest_graspable(self, arm: ArmState, radius: float) -> str | None:
        """Nearest movable object, or handle of something that opens, within radius of the tool point."""
        tcp = np.array(self.tcp_pose(arm)[0])
        best, best_d = None, radius
        for name, body in self.objects.items():
            if self.holding(name) or (name in self.static and name not in self.units):
                continue
            aabb = self.p.getAABB(body, self.units[name]["handle"]) if name in self.units else self.p.getAABB(body)
            d = float(np.linalg.norm(np.clip(tcp, aabb[0], aabb[1]) - tcp))
            if d < best_d:
                best, best_d = name, d
        return best

    def grip(self, arm: ArmState, close: bool) -> str | None:
        """Close: parallel grippers squeeze and hold an object only if both fingers touch it; suction holds
        what is under the cup; humanoid hands hold what is at the palm (assisted). Open: release."""
        if not close:
            if arm.attached:
                name, cid = arm.attached
                self.p.removeConstraint(cid)
                arm.attached = None
                if name not in self.units and not arm.spec.orient:
                    # a hand's point hold lets objects tilt; set them down level (assisted)
                    body = self.objects[name]
                    pos, orn = self.p.getBasePositionAndOrientation(body)
                    yaw = self.p.getEulerFromQuaternion(orn)[2]
                    self.p.resetBasePositionAndOrientation(body, pos, self.p.getQuaternionFromEuler([0, 0, yaw]))
                    self.p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
                    self.p.changeDynamics(body, -1, angularDamping=0.04)
            arm.finger_frac = 0.0
            self._drive(arm)
            self.idle(0.4)
            return None
        radius = 0.02 if arm.spec.gripper == "suction" else 0.035
        target = self.nearest_graspable(arm, radius)
        if arm.spec.gripper == "parallel" and arm.fingers and arm.spec.contact_grasp:
            arm.finger_frac = 1.0               # squeeze; the fingers stop where they meet the object
            self._drive(arm)
            self.idle(0.3)
            touching = False
            for _ in range(8):              # let the fingers settle against the object
                if target is None or self._fingers_touch(arm, target):
                    touching = target is not None
                    break
                self.idle(0.1)
            if not touching:
                target = None
        elif arm.fingers:
            width = 0.02 if target in self.units else min(self.dims[target][:2]) if target else 0.0
            arm.finger_frac = 1 - min(width / arm.spec.max_width, 1.0)
            self._drive(arm)
            self.idle(0.4)
        if target is not None and arm.attached is None:
            self._attach(arm, target, snap=not arm.spec.orient)
        return target

    def _fingers_touch(self, arm: ArmState, name: str) -> bool:
        """At least two finger links in contact with the object (or the handle)."""
        body = self.objects[name]
        fingers = {j for j, _, _ in arm.fingers}
        touching = {c[3] for c in self.p.getContactPoints(bodyA=arm.body, bodyB=body) if c[3] in fingers}
        return len(touching) >= 2

    def _attach(self, arm: ArmState, name: str, snap: bool = True) -> None:
        p, body = self.p, self.objects[name]
        ee = p.getLinkState(arm.body, arm.ee)
        if name in self.units:   # hold the handle at a point so it can turn as the door swings
            link = self.units[name]["handle"]
            hs = p.getLinkState(body, link)
            tcp = self.tcp_pose(arm)[0]
            child = p.multiplyTransforms(*p.invertTransform(hs[0], hs[1]), tcp, [0, 0, 0, 1])[0]
            parent = p.multiplyTransforms(*p.invertTransform(ee[0], ee[1]), tcp, [0, 0, 0, 1])[0]
            cid = p.createConstraint(arm.body, arm.ee, body, link, p.JOINT_POINT2POINT, [0, 0, 0], parent, child)
            p.changeConstraint(cid, maxForce=300)
            arm.attached = (name, cid)
            return
        obj = p.getBasePositionAndOrientation(body)
        if snap:   # center the object on the tool point so hand rotations can't swing it away
            tcp = self.tcp_pose(arm)[0]
            if arm.spec.gripper == "suction":
                tcp = (tcp[0], tcp[1], tcp[2] - self.dims[name][2] / 2)
            p.resetBasePositionAndOrientation(body, tcp, obj[1])
            obj = (tcp, obj[1])
        rel = p.multiplyTransforms(*p.invertTransform(ee[4], ee[5]), obj[0], obj[1])
        # constraint frames are relative to the link's inertial frame
        parent = p.multiplyTransforms(*p.invertTransform(ee[2], ee[3]), rel[0], rel[1])
        # free-orientation hands hold at a point, so the object stays level instead of tilting with the wrist
        joint = p.JOINT_FIXED if arm.spec.orient else p.JOINT_POINT2POINT
        if not arm.spec.orient:
            p.changeDynamics(body, -1, angularDamping=0.99)
        cid = p.createConstraint(arm.body, arm.ee, body, -1, joint, [0, 0, 0],
                                 parent[0], [0, 0, 0], parent[1], [0, 0, 0, 1])
        p.changeConstraint(cid, maxForce=200)
        arm.attached = (name, cid)

    # --- state ------------------------------------------------------------------------
    def object_info(self, name: str) -> dict:
        if name not in self.objects:
            raise KeyError(f"no object named {name!r}; objects: {list(self.objects)}")
        p, body = self.p, self.objects[name]
        if name in self.units:
            return self._unit_info(name)
        if self.kinds.get(name) in ("surface", "furniture"):
            lo, hi = p.getAABB(body)
            return {"name": name, "kind": self.kinds[name], "position": [round((l + h) / 2, 3) for l, h in zip(lo[:2], hi[:2])] + [round(hi[2], 3)],
                    "yaw": 0.0, "dimensions": self.dims[name], "top_z": round(hi[2], 3), "container": False}
        pos, orn = p.getBasePositionAndOrientation(body)
        if p.getNumJoints(body):     # bowl: report the base disk position
            pos = (pos[0], pos[1], pos[2] - 0.003)
        aabb = p.getAABB(body)
        for j in range(p.getNumJoints(body)):
            lo, hi = p.getAABB(body, j)
            aabb = (np.minimum(aabb[0], lo), np.maximum(aabb[1], hi))
        if self.kinds.get(name) == "container" and not p.getNumJoints(body):   # containers report their bottom
            pos = (pos[0], pos[1], float(aabb[0][2]))
        return {
            "name": name,
            "position": [round(float(x), 3) for x in pos],
            "yaw": round(p.getEulerFromQuaternion(orn)[2], 3),
            "dimensions": [round(float(x), 3) for x in self.dims[name]],
            "top_z": round(float(aabb[1][2]), 3),
            "grasp_point": [round(float(v), 3) for v in p.multiplyTransforms(pos, orn, self.grasp_local.get(name, [0, 0, 0]), [0, 0, 0, 1])[0]]
            if name in self.grasp_local else [round(float(x), 3) for x in pos],
            # world direction across the object's narrow side: pass to top_grasp(yaw)
            "grasp_yaw": round(_wrap_half(p.getEulerFromQuaternion(orn)[2] + (0.0 if self.dims[name][0] <= self.dims[name][1] else math.pi / 2)), 3),
            "container": self.kinds.get(name) == "container",
            "kind": self.kinds.get(name, "object"),
        }

    def _aabb(self, body: int):
        """Bounds of every link, not just the base (getAABB(body) alone is the base link)."""
        boxes = [self.p.getAABB(body, i) for i in range(-1, self.p.getNumJoints(body))]
        return [min(b[0][k] for b in boxes) for k in range(3)], [max(b[1][k] for b in boxes) for k in range(3)]

    def _unit_info(self, name: str) -> dict:
        p, u, body = self.p, self.units[name], self.objects[name]
        q = p.getJointState(body, u["joint"])[0]
        lo, hi = u["limits"]
        full = lo if u["sign"] < 0 else hi
        frac = max(0.0, min(1.0, q / full)) if full else 0.0
        hlo, hhi = p.getAABB(body, u["handle"])
        js = p.getLinkState(body, u["joint"])
        axis = p.getJointInfo(body, u["joint"])[13]
        axis_w = p.multiplyTransforms([0, 0, 0], js[5], axis, [0, 0, 0, 1])[0]
        blo, bhi = self._aabb(body)
        r = lambda v: [round(float(x), 3) for x in v]
        info = {"name": name, "kind": "articulated", "joint": u["type"],
                "position": r([(a + b) / 2 for a, b in zip(blo, bhi)]), "dimensions": self.dims[name],
                "top_z": round(bhi[2], 3), "container": False, "yaw": 0.0,
                "handle": r([(a + b) / 2 for a, b in zip(hlo, hhi)]), "handle_size": r([b - a for a, b in zip(hlo, hhi)]),
                "front_normal": u["normal"], "axis": r(axis_w),
                "joint_position": round(q, 3), "open_limit": round(full, 3), "open_fraction": round(frac, 2)}
        if u["type"] == "revolute":
            info["hinge"] = r(js[4])   # a point on the hinge axis
        return info

    # --- mobile base --------------------------------------------------------------------
    @property
    def mobile(self) -> bool:
        """The base drives only in scenes built for it (the tabletop has no room to drive in)."""
        return self.emb.mobile and self.kind == "kitchen"

    def arm_base_xy(self, arm: ArmState) -> np.ndarray:
        return np.array(self.p.getLinkState(arm.body, arm.joints[0])[4][:2])

    def _place_robot(self, pose) -> None:
        tf = self._pose_tf(pose)
        for b in self.robots:
            self.p.resetBasePositionAndOrientation(b, *self.p.multiplyTransforms(*tf, *self._offsets[b]))
        self.base_pose = list(pose)

    def _occupancy(self, radius: float, cell: float = 0.05):
        """Grid over the room; True where a base of `radius` would hit an obstacle."""
        lo, hi = np.array([-2.5, -2.5]), np.array([2.5, 2.5])
        n = ((hi - lo) / cell).astype(int)
        grid = np.zeros(n, dtype=bool)
        for b in self.obstacles:
            boxes = [self.p.getAABB(b, -1)] + [self.p.getAABB(b, j) for j in range(self.p.getNumJoints(b))]
            for blo, bhi in boxes:
                if bhi[2] < 0.05 or blo[2] > 1.6:
                    continue
                i0 = np.clip(((np.array(blo[:2]) - radius - lo) / cell).astype(int), 0, n - 1)
                i1 = np.clip(((np.array(bhi[:2]) + radius - lo) / cell).astype(int), 0, n - 1)
                grid[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1] = True
        return grid, lo, cell

    def plan_path(self, goal_xy, radius: float):
        """8-connected BFS on the occupancy grid, then shortcut. None if unreachable."""
        grid, lo, cell = self._occupancy(radius)
        n = grid.shape
        to_i = lambda xy: tuple(np.clip(((np.array(xy) - lo) / cell).astype(int), 0, np.array(n) - 1))
        start, goal = to_i(self.base_pose[:2]), to_i(goal_xy)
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
        pts[0], pts[-1] = np.array(self.base_pose[:2]), np.array(goal_xy)

        def free(a, b):
            for t in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / (cell / 2)))):
                if grid[to_i(a + t * (b - a))]:
                    return False
            return True
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out

    def move_base(self, x: float, y: float, yaw: float, speed: float = 0.45, turn: float = 1.2) -> tuple[bool, str]:
        """Drive the base along a collision-free path, then turn to yaw. Arms keep their joint angles."""
        if not self.mobile:
            return False, "this robot's base does not move"
        path = self.plan_path([x, y], self.emb.footprint)
        if path is None:
            return False, f"no collision-free path to {[round(x, 2), round(y, 2)]}"
        for a, b in zip(path[:-1], path[1:]):
            d = b - a
            if np.linalg.norm(d) < 1e-3:
                continue
            self._turn_to(math.atan2(d[1], d[0]), turn)
            n = max(1, int(np.linalg.norm(d) / speed * HZ))
            for i in range(1, n + 1):
                p = a + d * i / n
                self._place_robot([p[0], p[1], self.base_pose[2]])
                self._step_gait(np.linalg.norm(d) / n)
                self.step()
        self._turn_to(yaw, turn)
        self._step_gait(0.0, stop=True)
        self.idle(0.2)
        return True, ""

    def _turn_to(self, yaw: float, rate: float) -> None:
        start = self.base_pose[2]
        dy = (yaw - start + math.pi) % (2 * math.pi) - math.pi
        n = max(1, int(abs(dy) / rate * HZ))
        for i in range(1, n + 1):
            self._place_robot([self.base_pose[0], self.base_pose[1], start + dy * i / n])
            self._step_gait(abs(dy) / n * 0.2)
            self.step()

    def _step_gait(self, dist: float, stop: bool = False) -> None:
        """Humanoids swing their legs while the base moves (cosmetic; the base slides)."""
        if self.emb.kind != "humanoid":
            return
        p, b = self.p, self.robots[0]
        joints = self._body_info[b]["joints"]
        self._gait = 0.0 if stop else self._gait + dist / 0.35 * math.pi
        s = 0.0 if stop else math.sin(self._gait)
        for side, sign in (("left", 1), ("right", -1)):
            hip, knee, ankle = (joints.get(f"{side}_{n}_joint") for n in ("hip_pitch", "knee", "ankle_pitch"))
            if hip is None:
                continue
            swing = sign * 0.35 * s
            bend = 0.45 * max(0.0, sign * s)
            for j, q in ((hip, -swing - bend * 0.5), (knee, bend), (ankle, -bend * 0.5 + swing * 0.3)):
                p.setJointMotorControl2(b, j, p.POSITION_CONTROL, targetPosition=q, force=500)

    def stand_point(self, name: str, standoff: float | None = None):
        """Where to park the base to work on `name`: in front of it, facing it, in free space."""
        info = self.object_info(name)
        target = np.array(info.get("handle", info["position"])[:2])
        if info.get("joint") == "revolute" and abs(info["axis"][2]) > 0.9:
            # stand beside a swinging door, away from its hinge, so the door clears the base
            side = target - np.array(info["hinge"][:2])
            side -= np.dot(side, info["front_normal"][:2]) * np.array(info["front_normal"][:2])
            target = target + side / (np.linalg.norm(side) + 1e-9) * 0.15
        standoff = standoff or self.emb.standoff
        if info.get("joint") == "revolute" and abs(info["axis"][2]) < 0.1:
            standoff += 0.3     # a door that folds down comes toward the robot
        grid, lo, cell = self._occupancy(self.emb.footprint)
        n = np.array(grid.shape)
        options = []
        if "front_normal" in info:
            options.append(np.array(info["front_normal"][:2]))
        options += [np.array([math.cos(a), math.sin(a)]) for a in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
        best = None
        for k, d in enumerate(options):
            for extra in (0.0, 0.05, 0.1, 0.2):
                pt = target + d * (standoff + extra)
                i = tuple(np.clip(((pt - lo) / cell).astype(int), 0, n - 1))
                if not grid[i]:
                    cost = np.linalg.norm(pt - np.array(self.base_pose[:2])) + extra * 3 - (1.0 if k == 0 and "front_normal" in info else 0)
                    if best is None or cost < best[0]:
                        best = (cost, pt, math.atan2(-d[1], -d[0]))
                    break
        return None if best is None else (float(best[1][0]), float(best[1][1]), float(best[2]))

    def relations(self) -> set[str]:
        """What is true now, from physics contacts: holding(arm, x), on(a, b), inside(a, b).
        a is on b when they touch and the contact normal points up from b to a."""
        p = self.p
        p.performCollisionDetection()          # fresh contacts, e.g. right after a rollback
        rels = {f"holding({k}, {a.attached[0]})" for k, a in self.arms.items() if a.attached}
        held = {a.attached[0] for a in self.arms.values() if a.attached}
        for name, body in self.objects.items():
            if name in held or self.kinds.get(name) not in ("object", "container"):
                continue
            for c in p.getContactPoints(bodyA=body):
                other = c[2]
                support = self.body_names.get(other)
                if other == body or other in self.robots or not support or c[7][2] < 0.6:
                    continue
                deep = self.kinds.get(support) == "articulated" or (
                    self.kinds.get(support) == "container" and self.dims[support][2] >= 0.035)
                rels.add(f"{'inside' if deep else 'on'}({name}, {support})")
        return rels

    def checkpoint(self):
        return self.p.saveState(), {k: (a.attached[0] if a.attached else None, a.finger_frac)
                                    for k, a in self.arms.items()}, list(self.base_pose)

    def restore(self, ck) -> None:
        state, arms, base = ck
        for a in self.arms.values():
            if a.attached:
                self.p.removeConstraint(a.attached[1])
                a.attached = None
        self.p.restoreState(stateId=state)
        self.base_pose = list(base)
        for k, (attached, frac) in arms.items():
            a = self.arms[k]
            a.finger_frac = frac
            self._drive(a)
            if attached:
                self._attach(a, attached, snap=False)
        self.publish(self.frame_msg())

    def render_png(self, width: int = 640, height: int = 480) -> bytes:
        """Front view of the table for vision models. CPU renderer, so it works on a VPS without a GPU."""
        p = self.p
        if self.kind == "kitchen":   # over the robot's shoulder
            x, y, yaw = self.base_pose
            c, s_ = math.cos(yaw), math.sin(yaw)
            eye, tgt = [x - 0.7 * c, y - 0.7 * s_, 2.3], [x + 1.5 * c, y + 1.5 * s_, 0.6]
        else:
            eye, tgt = [0.85, 0.0, 0.75], [-0.05, 0.0, 0.12]
        view = p.computeViewMatrix(cameraEyePosition=eye, cameraTargetPosition=tgt, cameraUpVector=[0, 0, 1])
        proj = p.computeProjectionMatrixFOV(fov=50, aspect=width / height, nearVal=0.05, farVal=4.0)
        _, _, rgba, _, _ = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER,
                                            lightDirection=[0.6, -0.8, 1.6], shadow=1)
        rgb = np.reshape(np.asarray(rgba, dtype=np.uint8), (height, width, 4))[:, :, :3]
        return _png(rgb)

    def close(self) -> None:
        try:
            self.p.disconnect()
        except Exception:
            pass


def _wrap_half(a: float) -> float:
    """Angle in (-pi/2, pi/2]: a gripper closing along a or a + pi is the same grasp."""
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return a if a > -math.pi / 2 + 1e-9 else a + math.pi


_VERTS: dict = {}


def _obj_vertices(path: str) -> np.ndarray:
    if path not in _VERTS:
        _VERTS[path] = np.array([[float(v) for v in l.split()[1:4]] for l in open(path) if l.startswith("v ")])
    return _VERTS[path]


def _slerp(q0, q1, t):
    q0, q1 = np.array(q0), np.array(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return list(q / np.linalg.norm(q))
    th = math.acos(d)
    return list((math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th))


def _png(rgb: np.ndarray) -> bytes:
    """Minimal PNG encoder (no Pillow dependency)."""
    import struct
    import zlib
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))

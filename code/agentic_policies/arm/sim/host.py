"""The MuJoCo side of the world, on the mujoco package: compile scenes, step, IK, contacts, grasp welds,
checkpoints, and the geometry and poses a renderer draws.

A line-for-line port of site/frontend/src/mj/sim_host.js (the browser's host on MuJoCo's WASM build), so
world.py runs unchanged in both places. Results come back the way Pyodide hands JS values to Python:
lists with .to_py() and objects with attributes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mujoco
import numpy as np

ORIENT_WEIGHT = 0.02      # IK error per radian of orientation error (m/rad); same in sim_host.js
GEOM_TYPES = ["plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh"]


class L(list):
    """A list that also answers .to_py(), like a JS array seen from Pyodide."""

    def to_py(self):
        return list(self)


class O(dict):
    """A dict that also answers attribute access, like a JS object seen from Pyodide."""

    __getattr__ = dict.__getitem__

    def to_py(self):
        return dict(self)


def _l(a) -> L:
    return L(float(v) for v in np.ravel(a))


class SimHost:
    def __init__(self, robots_dir: str | None = None):
        self.assets: dict[str, bytes] = {}
        self.model = self.data = self.kin = None
        if robots_dir:
            self.load_robots(robots_dir)

    def load_robots(self, robots_dir: str) -> None:
        """Robot meshes, under the names the scene XML uses: robots/<dir>/<file> (as the browser loader does)."""
        root = Path(robots_dir)
        for d in json.loads((root / "index.json").read_text())["robots"]:
            for f in json.loads((root / d / "SOURCE.json").read_text())["files"]:
                if f.endswith((".stl", ".obj", ".msh", ".png")):
                    self.addFile(f"robots/{d}/{f}", (root / d / f).read_bytes())

    # --- files, compile ------------------------------------------------------------------------------
    def addFile(self, path: str, data: bytes) -> None:
        self.assets[path] = bytes(data)

    def compile(self, path: str) -> O:
        # the mujoco package matches asset files by base name, and robots share names (base_link.stl), so pass
        # only the files of the robots this scene uses (the browser's file system keys on full paths)
        xmls = {k: v for k, v in self.assets.items() if k.endswith(".xml")}
        used = set(re.findall(r'robots/([^/"]+)/', "".join(v.decode(errors="ignore") for v in xmls.values())))
        assets = {**xmls, **{k: v for k, v in self.assets.items() if k.split("/")[1:2] and k.split("/")[1] in used}}
        self.model = mujoco.MjModel.from_xml_string(self.assets[path].decode(), assets)
        self.data = mujoco.MjData(self.model)
        self.kin = mujoco.MjData(self.model)          # physics-free copy for IK
        mujoco.mj_forward(self.model, self.data)
        m = self.model
        return O(nq=m.nq, nv=m.nv, nu=m.nu, ngeom=m.ngeom, neq=m.neq, timestep=m.opt.timestep)

    def id(self, kind: str, name: str) -> int:
        return mujoco.mj_name2id(self.model, getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}"), name)

    def name(self, kind: str, i: int) -> str | None:
        return mujoco.mj_id2name(self.model, getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}"), i)

    @property
    def time(self) -> float:
        return self.data.time

    # --- joints, actuators ---------------------------------------------------------------------------
    def joint(self, name: str) -> O:
        j = self.id("joint", name)
        if j < 0:
            raise ValueError(f"no joint {name}")
        m = self.model
        lo, hi = (float(v) for v in m.jnt_range[j])
        return O(id=j, qadr=int(m.jnt_qposadr[j]), dadr=int(m.jnt_dofadr[j]), range=L([lo, hi]),
                 limited=bool(m.jnt_limited[j]) if hasattr(m, "jnt_limited") else lo < hi)

    def actuator(self, name: str) -> int:
        return self.id("actuator", name)

    def getQ(self, adrs) -> L:
        return L(float(self.data.qpos[int(a)]) for a in adrs)

    def setQ(self, adrs, q) -> None:
        for a, v in zip(adrs, q):
            self.data.qpos[int(a)] = v
        mujoco.mj_forward(self.model, self.data)

    def setCtrl(self, ids, values) -> None:
        for i, v in zip(ids, values):
            self.data.ctrl[int(i)] = v

    def getCtrl(self, ids) -> L:
        return L(float(self.data.ctrl[int(i)]) for i in ids)

    def resetKey(self, i: int) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, i)
        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> float:
        for _ in range(int(n)):
            mujoco.mj_step(self.model, self.data)
        return self.data.time

    # --- poses (quaternions x y z w, like three.js) ----------------------------------------------------
    def site(self, i: int) -> O:
        return O(pos=_l(self.data.site_xpos[i]), quat=L(_mat2quat(self.data.site_xmat[i])))

    def body(self, i: int) -> O:
        w, x, y, z = (float(v) for v in self.data.xquat[i])
        return O(pos=_l(self.data.xpos[i]), quat=L([x, y, z, w]))

    def setBody(self, i: int, pos, quat=None) -> None:
        m, d = self.model, self.data
        j = m.body_jntadr[i]
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        d.qpos[a:a + 3] = pos
        if quat is not None:
            d.qpos[a + 3:a + 7] = [quat[3], quat[0], quat[1], quat[2]]
        d.qvel[v:v + 6] = 0
        mujoco.mj_forward(m, d)

    def bodyAabb(self, i: int, group: int = -1) -> L:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] != i or (group >= 0 and self.model.geom_group[g] != group):
                continue
            self._geom_aabb(g, lo, hi)
        return L([_l(lo), _l(hi)])

    def geomAabb(self, g: int) -> L:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        self._geom_aabb(g, lo, hi)
        return L([_l(lo), _l(hi)])

    def geomsOf(self, i: int) -> L:
        return L(g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == i)

    def geomRgba(self, g: int) -> L:
        m = self.model
        own = [float(v) for v in m.geom_rgba[g]]
        mat = m.geom_matid[g]
        default = own == [0.5, 0.5, 0.5, 1.0]
        return L(float(v) for v in m.mat_rgba[mat]) if mat >= 0 and default else L(own)

    def bodyOfGeom(self, g: int) -> int:
        return int(self.model.geom_bodyid[g])

    def rootOf(self, i: int) -> int:
        return int(self.model.body_rootid[i])

    # --- damped least squares IK for one site over the given joints; the main state is untouched -------
    def ik(self, site_id: int, joints, pos, quat=None, seed=None, iters: int = 80) -> O:
        m, kin = self.model, self.kin
        kin.qpos[:] = self.data.qpos
        if seed is not None:
            for j, q in zip(joints, seed):
                kin.qpos[j.qadr] = q
        tq = _normalize(np.array(quat, dtype=float)) if quat is not None else None      # x y z w
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        dadr = [j.dadr for j in joints]
        err, best = np.inf, None
        for it in range(iters + 1):
            mujoco.mj_kinematics(m, kin)
            mujoco.mj_comPos(m, kin)
            ep = np.array(pos, dtype=float) - kin.site_xpos[site_id]
            cq = np.array(_mat2quat(kin.site_xmat[site_id]))
            eo = _quat_err(tq, cq) if tq is not None else None
            # orientation counts 2 cm per radian, so a twisted grasp isn't taken for a good one
            e = np.linalg.norm(ep) + (ORIENT_WEIGHT * 2 * np.arccos(min(1.0, abs(float(np.dot(tq, cq))))) if tq is not None else 0)
            if e < err:
                err, best = e, [float(kin.qpos[j.qadr]) for j in joints]
            if it == iters or (np.linalg.norm(ep) < 1e-4 and (eo is None or np.linalg.norm(eo) < 1e-3)):
                break
            mujoco.mj_jacSite(m, kin, jacp, jacr, site_id)
            if tq is not None:      # orientation rows weighted down
                J = np.vstack([jacp[:, dadr], 0.5 * jacr[:, dadr]])
                r = np.concatenate([ep, 0.5 * eo])
            else:
                J, r = jacp[:, dadr], ep
            dq = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(len(r)), r)
            dq *= min(1.0, 0.25 / max(float(np.max(np.abs(dq))), 1e-9))
            for j, d in zip(joints, dq):
                q = kin.qpos[j.qadr] + d
                if j.limited:
                    q = min(max(q, j.range[0]), j.range[1])
                kin.qpos[j.qadr] = q
        return O(q=L(best), err=float(err))

    # contacts: [geom1, geom2, normal x, normal y, normal z, dist] (normal points from geom1 to geom2)
    def contacts(self) -> L:
        d, out = self.data, L()
        for i in range(d.ncon):
            c = d.contact[i]
            out.append(L([int(c.geom1), int(c.geom2), float(c.frame[0]), float(c.frame[1]), float(c.frame[2]), float(c.dist)]))
        return out

    # grasp welds: an equality defined inactive in the XML, switched on holding body2 where it is now. A connect
    # (a handle) is a ball joint at `point` (world), so a door can turn about the grasp
    def weld(self, name: str, active: bool, point=None) -> None:
        m = self.model
        e = self.id("equality", name)
        if e < 0:
            raise ValueError(f"no equality {name}")
        if active:
            a, b = self.body(int(m.eq_obj1id[e])), self.body(int(m.eq_obj2id[e]))
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_CONNECT:
                p = np.array(point if point is not None else b.pos, dtype=float)
                row = [*_rotate(_conj(np.array(a.quat)), p - np.array(a.pos)), *_rotate(_conj(np.array(b.quat)), p - np.array(b.pos))]
            else:
                inv = _conj(np.array(a.quat))
                rel = _rotate(inv, np.array(b.pos) - np.array(a.pos))
                rq = _mulq(inv, np.array(b.quat))     # x y z w
                row = [0, 0, 0, *rel, rq[3], rq[0], rq[1], rq[2], 1]
            m.eq_data[e, :len(row)] = row
        self.data.eq_active[e] = 1 if active else 0

    # checkpoints: everything that changes while running
    def save(self) -> O:
        d, m = self.data, self.model
        return O(time=d.time, qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(), act=d.act.copy(),
                 eq=d.eq_active.copy(), eqd=m.eq_data.copy())

    def load(self, s) -> None:
        d, m = self.data, self.model
        d.time = s["time"]
        d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:] = s["qpos"], s["qvel"], s["ctrl"], s["act"]
        d.eq_active[:], m.eq_data[:] = s["eq"], s["eqd"]
        mujoco.mj_forward(m, d)

    # renderer: visual geoms (groups 0-2) with primitive sizes or mesh arrays, and their poses per frame
    def sceneGeoms(self, max_group: int = 2) -> L:
        m, out = self.model, L()
        for g in range(m.ngeom):
            if m.geom_group[g] > max_group:
                continue
            rgba = self.geomRgba(g)
            if rgba[3] == 0:
                continue
            kind = GEOM_TYPES[m.geom_type[g]]
            v = O(id=g, geom=kind, rgba=rgba, size=_l(m.geom_size[g]), body=self.name("body", int(m.geom_bodyid[g])) or "world")
            if kind == "mesh":
                k = m.geom_dataid[g]
                va, vn, fa, fn = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
                v["vert"] = m.mesh_vert[va:va + vn].astype(np.float32).ravel()
                v["face"] = m.mesh_face[fa:fa + fn].astype(np.uint32).ravel()
            out.append(v)
        return out

    def poses(self, ids) -> np.ndarray:
        """x y z qx qy qz qw per geom."""
        out = np.zeros((len(ids), 7), dtype=np.float32)
        for i, g in enumerate(ids):
            out[i, :3] = self.data.geom_xpos[g]
            out[i, 3:] = _mat2quat(self.data.geom_xmat[g])
        return out.ravel()

    def _geom_aabb(self, g: int, lo: np.ndarray, hi: np.ndarray) -> None:
        # model.geom_aabb: center(3) half-size(3) in the geom frame
        c, h = self.model.geom_aabb[g, :3], self.model.geom_aabb[g, 3:]
        p, R = self.data.geom_xpos[g], self.data.geom_xmat[g].reshape(3, 3)
        mid, ext = p + R @ c, np.abs(R) @ h
        np.minimum(lo, mid - ext, out=lo)
        np.maximum(hi, mid + ext, out=hi)


# --- small math (quaternions are x y z w, like three.js) ----------------------------------------------
def _normalize(q):
    return q / np.linalg.norm(q)


def _conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _mulq(a, b):
    return np.array([a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                     a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]])


def _rotate(q, v):
    return [float(x) for x in _mulq(_mulq(q, [*v, 0]), _conj(q))[:3]]


def _quat_err(t, c):
    """Rotation vector taking the current orientation c to the target t."""
    d = _mulq(t, _conj(c))
    if d[3] < 0:
        d = -d
    s = np.linalg.norm(d[:3])
    if s < 1e-9:
        return np.zeros(3)
    return d[:3] / s * 2 * np.arctan2(s, d[3])


def _mat2quat(m) -> list[float]:
    a, b, c, d, e, f, g, h, i = (float(v) for v in np.ravel(m))
    tr = a + e + i
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        q = [(h - f) / s, (c - g) / s, (d - b) / s, s / 4]
    elif a > e and a > i:
        s = np.sqrt(1 + a - e - i) * 2
        q = [s / 4, (b + d) / s, (c + g) / s, (h - f) / s]
    elif e > i:
        s = np.sqrt(1 + e - a - i) * 2
        q = [(b + d) / s, s / 4, (f + h) / s, (c - g) / s]
    else:
        s = np.sqrt(1 + i - a - e) * 2
        q = [(c + g) / s, (f + h) / s, s / 4, (d - b) / s]
    n = np.linalg.norm(q)
    return [float(v / n) for v in q]

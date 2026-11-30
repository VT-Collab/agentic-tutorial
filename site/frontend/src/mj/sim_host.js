// The MuJoCo side of the browser showcase: compile scenes, step, IK, contacts, grasp welds, checkpoints,
// and the geometry and poses the renderer draws. Python's World (py/sim/world.py) calls this for every
// tight loop, so model code stays fast. Works wherever MuJoCo's WASM module loads: the worker, or Node.
const ORIENT_WEIGHT = 0.02;     // IK error per radian of orientation error (m/rad)
const GEOM_TYPES = ["plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh"];

export function createHost(mj) {
  const vfs = new mj.MjVFS();
  let model = null, data = null, kin = null, jacp = null, jacr = null;
  const objType = (kind) => mj.mjtObj[`mjOBJ_${kind.toUpperCase()}`].value;

  function free() {
    for (const o of [jacp, jacr, kin, data, model]) o?.delete();
    model = data = kin = jacp = jacr = null;
  }

  const host = {
    addFile(path, bytes) {
      try { vfs.deleteFile(path); } catch {}
      vfs.addBuffer(path, bytes);
    },

    compile(path) {
      free();
      model = mj.MjModel.from_xml_path(path, vfs);
      data = new mj.MjData(model);
      kin = new mj.MjData(model);             // physics-free copy for IK
      jacp = new mj.DoubleBuffer(3 * model.nv);
      jacr = new mj.DoubleBuffer(3 * model.nv);
      mj.mj_forward(model, data);
      return { nq: model.nq, nv: model.nv, nu: model.nu, ngeom: model.ngeom, neq: model.neq, timestep: model.opt.timestep };
    },

    id: (kind, name) => mj.mj_name2id(model, objType(kind), name),
    name: (kind, id) => mj.mj_id2name(model, objType(kind), id),
    get time() { return data.time; },

    // joints, actuators
    joint(name) {
      const j = host.id("joint", name);
      if (j < 0) throw new Error(`no joint ${name}`);
      return { id: j, qadr: model.jnt_qposadr[j], dadr: model.jnt_dofadr[j], range: [model.jnt_range[2 * j], model.jnt_range[2 * j + 1]],
        limited: model.jnt_limited ? !!model.jnt_limited[j] : model.jnt_range[2 * j] < model.jnt_range[2 * j + 1] };
    },
    actuator(name) { return host.id("actuator", name); },
    getQ: (adrs) => adrs.map((a) => data.qpos[a]),
    setQ(adrs, q) {
      adrs.forEach((a, i) => { data.qpos[a] = q[i]; });
      mj.mj_forward(model, data);
    },
    setCtrl(ids, values) { ids.forEach((id, i) => { data.ctrl[id] = values[i]; }); },
    getCtrl: (ids) => ids.map((id) => data.ctrl[id]),
    resetKey(i) { mj.mj_resetDataKeyframe(model, data, i); mj.mj_forward(model, data); },

    // stepping: n physics steps; returns sim time
    step(n = 1) {
      for (let i = 0; i < n; i++) mj.mj_step(model, data);
      return data.time;
    },

    // poses
    site(id) { return { pos: Array.from(data.site_xpos.subarray(3 * id, 3 * id + 3)), quat: mat2quat(data.site_xmat, 9 * id) }; },
    body(id) {
      const q = data.xquat;     // w x y z
      return { pos: Array.from(data.xpos.subarray(3 * id, 3 * id + 3)), quat: [q[4 * id + 1], q[4 * id + 2], q[4 * id + 3], q[4 * id]] };
    },
    setBody(id, pos, quat) {      // free-joint bodies only: teleport (quat x y z w)
      const j = model.body_jntadr[id], a = model.jnt_qposadr[j], v = model.jnt_dofadr[j];
      [data.qpos[a], data.qpos[a + 1], data.qpos[a + 2]] = pos;
      if (quat) [data.qpos[a + 3], data.qpos[a + 4], data.qpos[a + 5], data.qpos[a + 6]] = [quat[3], quat[0], quat[1], quat[2]];
      for (let k = 0; k < 6; k++) data.qvel[v + k] = 0;
      mj.mj_forward(model, data);
    },
    // world-space bounds of a body's geoms (collision or visual), [lo, hi]
    bodyAabb(id, group = -1) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let g = 0; g < model.ngeom; g++) {
        if (model.geom_bodyid[g] !== id || (group >= 0 && model.geom_group[g] !== group)) continue;
        geomAabb(g, lo, hi);
      }
      return [lo, hi];
    },
    geomAabb(g) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      geomAabb(g, lo, hi);
      return [lo, hi];
    },
    geomsOf: (id) => range(model.ngeom).filter((g) => model.geom_bodyid[g] === id),
    geomRgba: (g) => geomRgba(g),
    bodyOfGeom: (g) => model.geom_bodyid[g],
    rootOf: (id) => model.body_rootid[id],

    // damped least squares IK for one site over the given joints; the main state is untouched
    ik(siteId, joints, pos, quat, seed, iters = 80) {
      const nv = model.nv, n = joints.length;
      kin.qpos.set(data.qpos);
      joints.forEach((j, i) => { if (seed) kin.qpos[j.qadr] = seed[i]; });
      const tq = quat ? normalize(quat) : null;      // x y z w
      let err = Infinity, best = null;
      for (let it = 0; it <= iters; it++) {
        mj.mj_kinematics(model, kin);
        mj.mj_comPos(model, kin);
        const p = kin.site_xpos.subarray(3 * siteId, 3 * siteId + 3);
        const ep = [pos[0] - p[0], pos[1] - p[1], pos[2] - p[2]];
        const cq = mat2quat(kin.site_xmat, 9 * siteId);
        const eo = tq ? quatErr(tq, cq) : null;
        // orientation counts 2 cm per radian, so a twisted grasp isn't taken for a good one (same in host.py)
        const e = norm(ep) + (tq ? ORIENT_WEIGHT * 2 * Math.acos(Math.min(1, Math.abs(dot4(tq, cq)))) : 0);
        if (e < err) { err = e; best = joints.map((j) => kin.qpos[j.qadr]); }
        if (it === iters || (norm(ep) < 1e-4 && (!eo || norm(eo) < 1e-3))) break;
        mj.mj_jacSite(model, kin, jacp, jacr, siteId);
        const Jp = jacp.GetView(), Jr = jacr.GetView();
        const rows = tq ? 6 : 3;
        const J = [], r = [...ep, ...(eo || [])];
        for (let k = 0; k < rows; k++) {
          const src = k < 3 ? Jp : Jr, row = k % 3;
          J.push(joints.map((j) => src[row * nv + j.dadr] * (k < 3 ? 1 : 0.5)));     // orientation weighted down
          if (k >= 3) r[k] *= 0.5;
        }
        const dq = dls(J, r, 0.03);
        const scale = Math.min(1, 0.25 / Math.max(...dq.map(Math.abs), 1e-9));
        joints.forEach((j, i) => {
          let q = kin.qpos[j.qadr] + dq[i] * scale;
          if (j.limited) q = Math.min(Math.max(q, j.range[0]), j.range[1]);
          kin.qpos[j.qadr] = q;
        });
      }
      return { q: best, err };
    },

    // contacts: [geom1, geom2, normal x, normal y, normal z, dist] (normal points from geom1 to geom2)
    contacts() {
      const out = [];
      const cs = data.contact;
      for (let i = 0; i < data.ncon; i++) {
        const c = cs.get(i);
        const f = c.frame;
        out.push([c.geom1, c.geom2, f[0], f[1], f[2], c.dist]);
        c.delete();
      }
      cs.delete();
      return out;
    },

    // grasp welds: an equality defined inactive in the XML, switched on holding body2 where it is now. A connect
    // (a handle) is a ball joint at `point` (world), so a door can turn about the grasp
    weld(name, active, point) {
      const e = host.id("equality", name);
      if (e < 0) throw new Error(`no equality ${name}`);
      if (active) {
        const a = host.body(model.eq_obj1id[e]), b = host.body(model.eq_obj2id[e]);
        // eq_data's stride depends on the MuJoCo version (12 in 3.17), so take it from the model
        const at = e * (model.eq_data.length / model.neq);
        if (model.eq_type[e] === 0) {        // mjEQ_CONNECT: anchor in body1, anchor in body2
          const p = point ? Array.from(point) : b.pos;
          const local = (f) => rotate(conj(f.quat), [p[0] - f.pos[0], p[1] - f.pos[1], p[2] - f.pos[2]]);
          model.eq_data.set([...local(a), ...local(b)], at);
        } else {     // weld: anchor(3), pose of body2 in body1 (pos, quat w x y z), torquescale
          const inv = conj(a.quat), rel = rotate(inv, [b.pos[0] - a.pos[0], b.pos[1] - a.pos[1], b.pos[2] - a.pos[2]]);
          const rq = mulq(inv, b.quat);   // x y z w
          model.eq_data.set([0, 0, 0, ...rel, rq[3], rq[0], rq[1], rq[2], 1], at);
        }
      }
      data.eq_active[e] = active ? 1 : 0;
    },

    // checkpoints: everything that changes while running
    save() {
      return { time: data.time, qpos: Array.from(data.qpos), qvel: Array.from(data.qvel), ctrl: Array.from(data.ctrl),
        act: Array.from(data.act), eq: Array.from(data.eq_active), eqd: Array.from(model.eq_data) };
    },
    load(s) {
      data.time = s.time;
      data.qpos.set(s.qpos); data.qvel.set(s.qvel); data.ctrl.set(s.ctrl); data.act.set(s.act);
      data.eq_active.set(s.eq); model.eq_data.set(s.eqd);
      mj.mj_forward(model, data);
    },

    // renderer: visual geoms (groups 0-2) with primitive sizes or mesh arrays, and their poses per frame
    sceneGeoms(maxGroup = 2) {
      const geoms = [];
      for (let g = 0; g < model.ngeom; g++) {
        if (model.geom_group[g] > maxGroup) continue;
        const rgba = geomRgba(g);
        if (rgba[3] === 0) continue;
        const type = GEOM_TYPES[model.geom_type[g]];
        const v = { id: g, geom: type, rgba, size: Array.from(model.geom_size.subarray(3 * g, 3 * g + 3)), body: host.name("body", model.geom_bodyid[g]) || "world" };
        if (type === "mesh") {
          const m = model.geom_dataid[g];
          const va = model.mesh_vertadr[m], vn = model.mesh_vertnum[m], fa = model.mesh_faceadr[m], fn = model.mesh_facenum[m];
          v.vert = new Float32Array(model.mesh_vert.subarray(3 * va, 3 * (va + vn)));
          v.face = new Uint32Array(model.mesh_face.subarray(3 * fa, 3 * (fa + fn)));
        }
        geoms.push(v);
      }
      return geoms;
    },
    poses(ids) {              // Float32Array of x y z qx qy qz qw per geom
      const out = new Float32Array(7 * ids.length);
      ids.forEach((g, i) => {
        out.set(data.geom_xpos.subarray(3 * g, 3 * g + 3), 7 * i);
        out.set(mat2quat(data.geom_xmat, 9 * g), 7 * i + 3);
      });
      return out;
    },
  };

  function geomRgba(g) {
    const own = Array.from(model.geom_rgba.subarray(4 * g, 4 * g + 4));
    const m = model.geom_matid[g];
    const isDefault = own[0] === 0.5 && own[1] === 0.5 && own[2] === 0.5 && own[3] === 1;
    return m >= 0 && isDefault ? Array.from(model.mat_rgba.subarray(4 * m, 4 * m + 4)) : own;
  }

  function geomAabb(g, lo, hi) {
    // model.geom_aabb: center(3) half-size(3) in the geom frame
    const c = model.geom_aabb.subarray(6 * g, 6 * g + 3), h = model.geom_aabb.subarray(6 * g + 3, 6 * g + 6);
    const p = data.geom_xpos.subarray(3 * g, 3 * g + 3), R = data.geom_xmat.subarray(9 * g, 9 * g + 9);
    for (let k = 0; k < 3; k++) {
      const mid = p[k] + R[3 * k] * c[0] + R[3 * k + 1] * c[1] + R[3 * k + 2] * c[2];
      const ext = Math.abs(R[3 * k]) * h[0] + Math.abs(R[3 * k + 1]) * h[1] + Math.abs(R[3 * k + 2]) * h[2];
      lo[k] = Math.min(lo[k], mid - ext);
      hi[k] = Math.max(hi[k], mid + ext);
    }
  }

  return host;
}

// --- small math (quaternions are x y z w, like three.js) ---------------------------------------
const range = (n) => Array.from({ length: n }, (_, i) => i);
const norm = (v) => Math.hypot(...v);
const dot4 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
const normalize = (q) => { const n = norm(q); return q.map((v) => v / n); };
const conj = (q) => [-q[0], -q[1], -q[2], q[3]];
function mulq(a, b) {
  return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
}
const rotate = (q, v) => mulq(mulq(q, [...v, 0]), conj(q)).slice(0, 3);

// rotation error that takes current orientation c to target t, as a rotation vector
function quatErr(t, c) {
  let d = mulq(t, conj(c));
  if (d[3] < 0) d = d.map((x) => -x);
  const s = Math.hypot(d[0], d[1], d[2]);
  if (s < 1e-9) return [0, 0, 0];
  const ang = 2 * Math.atan2(s, d[3]);
  return [d[0] / s * ang, d[1] / s * ang, d[2] / s * ang];
}

function mat2quat(m, o = 0) {
  const [a, b, c, d, e, f, g, h, i] = [m[o], m[o + 1], m[o + 2], m[o + 3], m[o + 4], m[o + 5], m[o + 6], m[o + 7], m[o + 8]];
  const tr = a + e + i;
  let q;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; q = [(h - f) / s, (c - g) / s, (d - b) / s, s / 4]; }
  else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; q = [s / 4, (b + d) / s, (c + g) / s, (h - f) / s]; }
  else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; q = [(b + d) / s, s / 4, (f + h) / s, (c - g) / s]; }
  else { const s = Math.sqrt(1 + i - a - e) * 2; q = [(c + g) / s, (f + h) / s, s / 4, (d - b) / s]; }
  return normalize(q);
}

// dq = J^T (J J^T + l^2 I)^-1 r
function dls(J, r, l) {
  const m = J.length, n = J[0].length;
  const A = range(m).map((i) => range(m).map((k) => J[i].reduce((s, v, c) => s + v * J[k][c], 0) + (i === k ? l * l : 0)));
  const y = solve(A, r.slice());
  return range(n).map((c) => range(m).reduce((s, i) => s + J[i][c] * y[i], 0));
}

function solve(A, b) {     // Gaussian elimination with partial pivoting; A is small (3x3 or 6x6)
  const n = b.length;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    for (let r = c + 1; r < n; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) x[r] = (b[r] - A[r].slice(r + 1).reduce((s, v, k) => s + v * x[r + 1 + k], 0)) / A[r][r];
  return x;
}

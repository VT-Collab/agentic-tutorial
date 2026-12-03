// The showcase's simulation, one per visitor: MuJoCo for the physics, Pyodide for the methods, robot API and
// world logic. The Python is the package in code/ (agentic_policies.arm), the same code people run locally.
import { createHost } from "./sim_host.js";

const BASE = import.meta.env.BASE_URL;      // the site's path: "/" locally, "/<repo>/" on GitHub Pages
const MUJOCO = "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/mujoco.js";
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";
const SOURCES = import.meta.glob(["@code/agentic_policies/*.py", "@code/agentic_policies/arm/**/*.{py,md}"],
  { query: "?raw", import: "default", eager: true });

let py = null;
let chain = Promise.resolve();
let session = null;
let flags = null;            // shared with the page: [0] stop, [1] interrupt, [2] a cell to sleep on
let nextId = 0;
const pending = new Map();
const status = (text) => postMessage({ type: "status", state: "thinking", detail: text });

// model calls go to the page, which owns the GPU model
self.llm = (body) => new Promise((resolve, reject) => {
  const id = ++nextId;
  pending.set(id, { resolve, reject });
  postMessage({ type: "llm", id, body });
});

// stop/interrupt from the page, readable while model code runs (Python checks this every few steps)
self.checkFlags = () => {
  if (!flags) return 0;
  return (Atomics.load(flags, 0) ? 1 : 0) | (Atomics.exchange(flags, 1, 0) ? 2 : 0);
};
// an interrupt pressed as an episode ends must not pause the next one (session.py clears it at both ends)
self.clearInterrupt = () => { if (flags) Atomics.store(flags, 1, 0); };

// The sim runs far faster than real time; space the frames out on the wall clock so motion plays at speed.
let wall0 = 0, sim0 = 0;
function pace(t) {
  const now = performance.now();
  if (!wall0) { wall0 = now; sim0 = t; return; }
  const ahead = wall0 + (t - sim0) * 1000 - now;
  if (ahead > 0) {
    if (flags) Atomics.wait(flags, 2, 0, ahead);
    else { const end = now + ahead; while (performance.now() < end) { /* no shared memory: spin */ } }
  } else if (ahead < -500) {          // fell behind (the model was thinking): don't fast-forward
    wall0 = now; sim0 = t;
  }
}

function emit(pyMsg) {
  const m = pyMsg.toJs({ dict_converter: Object.fromEntries, create_pyproxies: false });
  pyMsg.destroy();
  if (m.type === "frame") {
    pace(m.t);
    postMessage(m, [m.poses.buffer]);
  } else {
    if (m.type === "scene") wall0 = 0;
    postMessage(m);
  }
}

// robot files are fetched when a robot is first shown (all of them are ~20 MB)
const loaded = new Set();
let config = null;
async function loadRobot(host, dir) {
  if (loaded.has(dir)) return;
  const get = async (f) => {
    const r = await fetch(`${BASE}mujoco/${dir}/${f}`);
    // a 404 page read as a mesh fails later with an unrelated MuJoCo or Python error
    if (!r.ok) throw new Error(`couldn't download ${dir}/${f} (${r.status}). Check the connection and reload the page.`);
    return r;
  };
  const src = await (await get("SOURCE.json")).json();
  await Promise.all(src.files.map(async (f) => {
    const r = await get(f);
    if (f.endsWith(".xml")) {
      py.FS.mkdirTree(`/mujoco/${dir}`);
      py.FS.writeFile(`/mujoco/${dir}/${f}`, await r.text());
    } else if (/\.(stl|obj|msh|png)$/.test(f)) {
      host.addFile(`robots/${dir}/${f}`, new Uint8Array(await r.arrayBuffer()));
    }
  }));
  loaded.add(dir);
}

async function ensureRobot(name) {
  const e = config.embodiments.find((x) => x.name === name) || config.embodiments[0];
  if (e.robots.some((d) => !loaded.has(d))) status(`loading the ${e.label}…`);
  for (const dir of e.robots) await loadRobot(self.simHost, dir);
}

async function init(msg) {
  if (msg.flags) flags = new Int32Array(msg.flags);
  status("loading the simulator…");
  const [{ default: loadMujoco }, { loadPyodide }] = await Promise.all([
    import(/* @vite-ignore */ MUJOCO), import(/* @vite-ignore */ PYODIDE)]);
  const [mj, pyo] = await Promise.all([loadMujoco(), loadPyodide()]);
  py = pyo;
  self.simHost = createHost(mj);
  status("loading Python…");
  await py.loadPackage(["numpy"]);
  for (const [path, text] of Object.entries(SOURCES)) {
    const dst = "/home/pyodide/" + path.slice(path.lastIndexOf("agentic_policies/"));
    py.FS.mkdirTree(dst.slice(0, dst.lastIndexOf("/")));
    py.FS.writeFile(dst, text);
  }
  py.setStdout({ batched: (t) => console.log(t) });
  py.setStderr({ batched: (t) => console.warn(t) });
  self.emitToPage = emit;
  await py.runPythonAsync("import sys; sys.path.insert(0, '/home/pyodide')\nfrom agentic_policies.arm.session import Session");
  session = py.globals.get("Session")(self.emitToPage);
  config = session.config().toJs({ dict_converter: Object.fromEntries });
  await ensureRobot(msg.embodiment || "panda");
  postMessage({ type: "config", config });
  session.build(msg.embodiment || "panda", msg.scene || "cubes");
}

// of a Python traceback, the reader needs the error at its end, not the frames
function reason(e) {
  const text = String(e.message || e), lines = text.trimEnd().split("\n");
  return text.startsWith("Traceback") ? lines.slice(lines.findLastIndex((l) => /^\s/.test(l)) + 1).join(" ") : text;
}

onmessage = ({ data: m }) => {
  if (m.type === "init") {
    // startup: the page shows this in its fail panel, even after the config has arrived
    init(m).catch((e) => postMessage({ type: "status", state: "error", startup: true, detail: `could not start: ${reason(e)}` }));
    return;
  }
  if (m.type === "llm_reply") {
    const p = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) p?.reject(new Error(m.error));
    else p?.resolve(m.text);
    return;
  }
  if (!session) return;
  // the page writes the interrupt flag itself (it arrives here only once the motion is over)
  if (flags && m.type === "stop") Atomics.store(flags, 0, 1);
  if (flags && m.type === "start") Atomics.store(flags, 0, 0);
  // in order: a reset may first fetch its robot's files, and a start sent right after must wait for it
  chain = chain.then(async () => {
    if (m.type === "reset") await ensureRobot(m.embodiment);
    session.receive(py.toPy(m));
  }).catch((e) => postMessage({ type: "status", state: "error", detail: String(e.message || e) }));
};

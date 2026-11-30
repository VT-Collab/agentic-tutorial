// The showcase's simulation, one per visitor: MuJoCo for the physics, Pyodide for the methods, robot API and
// world logic. The Python is the package in code/ (agentic_policies.arm), the same code people run locally.
import { createHost } from "./sim_host.js";

const BASE = import.meta.env.BASE_URL;      // the site's path: "/" locally, "/<repo>/" on GitHub Pages
const MUJOCO = "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/mujoco.js";
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";
const SOURCES = import.meta.glob(["@code/agentic_policies/*.py", "@code/agentic_policies/arm/**/*.{py,md}"],
  { query: "?raw", import: "default", eager: true });

let py = null;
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

async function loadRobots(host) {
  const { robots } = await (await fetch(`${BASE}mujoco/index.json`)).json();
  for (const dir of robots) {
    const src = await (await fetch(`${BASE}mujoco/${dir}/SOURCE.json`)).json();
    await Promise.all(src.files.map(async (f) => {
      const r = await fetch(`${BASE}mujoco/${dir}/${f}`);
      if (f.endsWith(".xml")) {
        py.FS.mkdirTree(`/mujoco/${dir}`);
        py.FS.writeFile(`/mujoco/${dir}/${f}`, await r.text());
      } else if (/\.(stl|obj|msh|png)$/.test(f)) {
        host.addFile(`robots/${dir}/${f}`, new Uint8Array(await r.arrayBuffer()));
      }
    }));
  }
}

async function init(msg) {
  if (msg.flags) flags = new Int32Array(msg.flags);
  status("loading the simulator…");
  const [{ default: loadMujoco }, { loadPyodide }] = await Promise.all([
    import(/* @vite-ignore */ MUJOCO), import(/* @vite-ignore */ PYODIDE)]);
  const [mj, pyo] = await Promise.all([loadMujoco(), loadPyodide()]);
  py = pyo;
  self.simHost = createHost(mj);
  status("loading robots and Python…");
  await Promise.all([loadRobots(self.simHost), py.loadPackage(["numpy"])]);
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
  const config = session.config().toJs({ dict_converter: Object.fromEntries });
  postMessage({ type: "config", config });
  session.build(msg.embodiment || "panda", msg.scene || "cubes");
}

onmessage = ({ data: m }) => {
  if (m.type === "init") {
    init(m).catch((e) => postMessage({ type: "status", state: "error", detail: `could not start: ${e.message || e}` }));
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
  if (flags && m.type === "stop") Atomics.store(flags, 0, 1);
  if (flags && m.type === "interrupt") Atomics.store(flags, 1, 1);
  if (flags && m.type === "start") Atomics.store(flags, 0, 0);
  session.receive(py.toPy(m));
};

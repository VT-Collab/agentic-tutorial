// Runs the page's Python (Pyodide) off the main thread. The paper's code calls the model synchronously
// (model.generate returns the reply), so a model call blocks this worker on shared memory until the page,
// which owns the GPU model, writes the reply there. The page's Stop button sets a flag in the same memory.
// A module worker: Chrome refuses importScripts() of Pyodide 314's classic loader.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";

let py = null;
let ctrl = null;        // Int32Array: [0] reply state (0 waiting, 1 text, 2 error), [1] reply bytes, [2] stop flag
let bytes = null;       // the reply, UTF-8
let nextId = 0;
self.currentModel = "stand-in";     // set by the page's model picker

self.checkStop = () => ctrl !== null && Atomics.load(ctrl, 2) === 1;

self.llmSync = (body) => {
  Atomics.store(ctrl, 0, 0);
  postMessage(JSON.stringify({ type: "llm", id: ++nextId, body }));
  while (Atomics.load(ctrl, 0) === 0) Atomics.wait(ctrl, 0, 0, 1000);
  const text = new TextDecoder().decode(bytes.slice(0, Atomics.load(ctrl, 1)));
  if (Atomics.load(ctrl, 0) === 2) throw new Error(text);
  return text;
};

const status = (text) => postMessage(JSON.stringify({ type: "status", text }));

async function init(files, shared) {
  ctrl = new Int32Array(shared, 0, 4);
  bytes = new Uint8Array(shared, 16);
  status("loading Python…");
  const { loadPyodide } = await import(/* @vite-ignore */ PYODIDE);
  py = await loadPyodide();
  py.setStdout({ batched: (text) => postMessage(JSON.stringify({ type: "stdout", text })) });
  py.setStderr({ batched: (text) => postMessage(JSON.stringify({ type: "stdout", text })) });
  status("loading numpy, shapely, pymunk…");
  await py.loadPackage(["numpy", "shapely", "micropip"]);
  await py.pyimport("micropip").install("pymunk==7.3.1");
  for (const [name, text] of Object.entries(files)) py.FS.writeFile(`/home/pyodide/${name}`, text);
  await py.runPythonAsync("import sys; sys.path.insert(0, '/home/pyodide')\nfrom runtime import *");
  postMessage(JSON.stringify({ type: "ready" }));
}

onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === "init") {
    return init(msg.files, msg.shared).catch((err) => postMessage(JSON.stringify({ type: "failed", error: String(err.message || err) })));
  }
  if (msg.type === "model") { self.currentModel = msg.model; return; }
  if (msg.type === "run") {
    Atomics.store(ctrl, 2, 0);
    let error = null;
    try {
      await py.runPythonAsync(msg.code);
    } catch (err) {
      const lines = String(err.message || err).trim().split("\n").filter((l) => !l.includes('File "/lib/python'));
      const last = lines.at(-1), model = /^(?:runtime\.)?ModelError: /;      // ModelError: the message alone (runtime.py)
      error = last.startsWith("KeyboardInterrupt") ? "Stopped." : model.test(last) ? last.replace(model, "") : lines.slice(-6).join("\n");
    }
    postMessage(JSON.stringify({ type: "done", id: msg.id, error }));
  }
};

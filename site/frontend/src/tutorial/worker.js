// Runs the page's Python (Pyodide) off the main thread. Model calls go to the page, which owns the
// GPU model, and come back as promises the Python code awaits.
// A module worker: Chrome refuses importScripts() of Pyodide 314's classic loader.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";

let py = null;
let nextId = 0;
const pending = new Map();
self.stopRequested = false;
self.currentModel = "stand-in";     // set by the page's model picker

self.llm = (body) => new Promise((resolve, reject) => {
  const id = ++nextId;
  pending.set(id, { resolve, reject });
  postMessage(JSON.stringify({ type: "llm", id, body }));
});

const status = (text) => postMessage(JSON.stringify({ type: "status", text }));

async function init(files) {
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
    return init(msg.files).catch((err) => postMessage(JSON.stringify({ type: "failed", error: String(err.message || err) })));
  }
  if (msg.type === "stop") { self.stopRequested = true; return; }
  if (msg.type === "model") { self.currentModel = msg.model; return; }
  if (msg.type === "llm_reply") {
    const p = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) p?.reject(new Error(msg.error));
    else p?.resolve(msg.text);
    return;
  }
  if (msg.type === "run") {
    self.stopRequested = false;
    let error = null;
    try {
      await py.runPythonAsync(msg.code);
    } catch (err) {
      const lines = String(err.message || err).trim().split("\n").filter((l) => !l.includes('File "/lib/python'));
      error = lines.at(-1).startsWith("KeyboardInterrupt") ? "Stopped." : lines.slice(-6).join("\n");
    }
    postMessage(JSON.stringify({ type: "done", id: msg.id, error }));
  }
};

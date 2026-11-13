// Runs the tutorial's Python (Pyodide) off the main thread, so the page stays live while the
// robot moves or a model thinks. Messages out: ready, stdout, frame, scene, context*, thinking, done.
/* global loadPyodide, importScripts */
importScripts("https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js");

let py = null;

async function init(runtime) {
  py = await loadPyodide();
  py.setStdout({ batched: (text) => postMessage(JSON.stringify({ type: "stdout", text })) });
  py.setStderr({ batched: (text) => postMessage(JSON.stringify({ type: "stdout", text })) });
  py.FS.writeFile("/home/pyodide/nano.py", runtime);
  await py.runPythonAsync("import sys; sys.path.insert(0, '/home/pyodide')\nfrom nano import *");
  postMessage(JSON.stringify({ type: "ready" }));
}

onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === "init") return init(msg.runtime);
  if (msg.type === "run") {
    let error = null;
    try {
      await py.runPythonAsync(msg.code);
    } catch (err) {
      // keep the last lines of the traceback: the useful part
      error = String(err.message || err).trim().split("\n").filter((l) => !l.includes('File "/lib/python')).slice(-6).join("\n");
    }
    postMessage(JSON.stringify({ type: "done", id: msg.id, error }));
  }
};

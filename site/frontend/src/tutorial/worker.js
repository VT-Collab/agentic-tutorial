// Runs the page's Python (Pyodide) off the main thread. The paper's code calls the model synchronously
// (model.generate returns the reply), so a model call blocks this worker on shared memory until the page,
// which owns the GPU model, writes the reply there. The page's Stop button sets a flag in the same memory, and
// writes SIGINT into Pyodide's interrupt buffer, which ends any running Python with KeyboardInterrupt.
// A module worker: Chrome refuses importScripts() of Pyodide 314's classic loader.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";

let py = null;
let ctrl = null;        // Int32Array: [0] reply state (0 waiting, 1 text, 2 error), [1] reply bytes, [2] stop flag,
                        // [3] Pyodide's interrupt buffer (2 = SIGINT)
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

// Printed text goes to the page in chunks, not one message per line: a loop that prints 200,000 lines would
// otherwise flood the page. The worker is busy while Python runs, so the chunks are cut by time and size here.
const decoder = new TextDecoder();
let printed = "";
let flushed = 0;
function flush() {
  if (printed) postMessage(JSON.stringify({ type: "stdout", text: printed }));
  printed = "";
  flushed = performance.now();
}
function write(buffer) {
  printed += decoder.decode(buffer, { stream: true });
  if (printed.length > 1 << 16 || performance.now() - flushed > 100) flush();
  return buffer.length;
}

// A download that fails reads as one line that says what to do, not as a traceback from the package installer
async function download(what, load) {
  try {
    await load();
  } catch (err) {
    console.warn(err);
    throw new Error(`couldn't download ${what}: check your connection, then Run again`);
  }
}

async function init(files, shared) {
  ctrl = new Int32Array(shared, 0, 4);
  bytes = new Uint8Array(shared, 16);
  // On a slow connection the status keeps moving: what is loading, and for how long
  const t0 = performance.now();
  let phase = "loading Python";
  const tick = setInterval(() => status(`${phase}… ${Math.round((performance.now() - t0) / 1000)} s`), 1000);
  status(`${phase}…`);
  try {
    let loadPyodide;
    await download("Python (Pyodide)", async () => { ({ loadPyodide } = await import(/* @vite-ignore */ PYODIDE)); py = await loadPyodide(); });
    py.setInterruptBuffer(new Int32Array(shared, 12, 1));
    py.setStdout({ write });
    py.setStderr({ write });
    phase = "loading numpy, shapely";
    const failed = [];
    await download("numpy and shapely", async () => {
      await py.loadPackage(["numpy", "shapely", "micropip"], {
        messageCallback: (m) => { if (/^Loading /.test(m)) phase = `l${m.slice(1)}`; },
        errorCallback: (m) => failed.push(m),
      });
      if (failed.length) throw new Error(failed.join("\n"));
    });
    phase = "loading pymunk";
    await download("pymunk", () => py.pyimport("micropip").install("pymunk==7.3.1"));
    for (const [name, text] of Object.entries(files)) py.FS.writeFile(`/home/pyodide/${name}`, text);
    await py.runPythonAsync("import sys; sys.path.insert(0, '/home/pyodide')\nfrom runtime import *");
  } finally {
    clearInterval(tick);
  }
  printed = "";             // what the package installer printed is not a cell's output
  postMessage(JSON.stringify({ type: "ready" }));
}

// What a failed cell shows: the end of the traceback without Pyodide's own frames; for the page's own errors
// (runtime.py: a model that did not answer, input()) the message alone.
function message(err) {
  const lines = String(err.message || err).trim().split("\n").filter((l) => !l.includes('File "/lib/python'));
  const last = lines.at(-1), own = /^(?:runtime\.)?(?:ModelError|PageError): /;
  return last.startsWith("KeyboardInterrupt") ? "Stopped." : own.test(last) ? last.replace(own, "") : lines.slice(-6).join("\n");
}

onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === "init") {
    return init(msg.files, msg.shared).catch((err) => postMessage(JSON.stringify({ type: "failed", error: String(err.message || err) })));
  }
  if (msg.type === "model") { self.currentModel = msg.model; return; }
  if (msg.type === "run") {
    let error = null;       // the page clears the stop flag and the interrupt before it sends a cell
    try {
      if (msg.restore) py.pyimport("runtime").start_again();
      // Code without await runs synchronously: in a coroutine, a KeyboardInterrupt from Stop would also escape
      // Pyodide's event loop as an uncaught error in the console.
      if (/\bawait\b|\basync\s+(?:for|with)\b/.test(msg.code)) await py.runPythonAsync(msg.code);
      else py.runPython(msg.code);
    } catch (err) {
      error = message(err);
    }
    // the last line printed without a newline belongs to this cell, not to the next one
    try {
      const sys = py.pyimport("sys");
      sys.stdout.flush(); sys.stderr.flush();
    } catch {}
    flush();
    postMessage(JSON.stringify({ type: "done", id: msg.id, error }));
  }
};

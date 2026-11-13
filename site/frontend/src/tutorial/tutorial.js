// Notebook for /tutorial: editable Python cells run by Pyodide in a worker; the table is drawn with
// the showcase's viewer; the context h fills the side panel as the episode runs.
import { EditorView, basicSetup } from "codemirror";
import { keymap } from "@codemirror/view";
import { python } from "@codemirror/lang-python";
import katex from "katex";
import "katex/dist/katex.min.css";
import { Viewer } from "../viewer.js";
import runtime from "./nano.py?raw";

const $ = (id) => document.getElementById(id);

// --- math -----------------------------------------------------------------------------
for (const el of document.querySelectorAll(".m, .eq, #ctx-head .m")) {
  katex.render(el.textContent, el, { displayMode: el.classList.contains("eq"), throwOnError: false });
}
$("runtime-src").textContent = runtime;

// --- the table ----------------------------------------------------------------------
const viewer = new Viewer($("canvas"));
let blockNames = [];
const box = (size, rgba, pos = [0, 0, 0]) => ({ geom: "box", size, rgba, pos, quat: [0, 0, 0, 1] });
const GREY = [0.55, 0.57, 0.6, 1];

function loadScene(blocks) {
  blockNames = Object.keys(blocks);
  viewer.load({
    scene: "tutorial",
    camera: { pos: [0.62, -0.68, 0.62], target: [0.02, 0.0, 0.12], extent: 0.6 },
    nodes: [
      { body: "table", visuals: [box([0.8, 0.8, 0.04], [0.62, 0.52, 0.4, 1], [0, 0, -0.02])] },
      ...blockNames.map((n) => ({ body: n, visuals: [box([0.05, 0.05, 0.05], [...blocks[n], 1])] })),
      { body: "robot", visuals: [box([0.03, 0.09, 0.02], GREY), { geom: "cylinder", radius: 0.012, length: 0.6, rgba: GREY, pos: [0, 0, 0.31], quat: [0, 0, 0, 1] }] },
      { body: "robot", visuals: [box([0.012, 0.012, 0.05], GREY)] },
      { body: "robot", visuals: [box([0.012, 0.012, 0.05], GREY)] },
    ],
    frame: [],
  });
}

function poses(f) {
  const [x, y, z] = f.gripper;
  const gap = f.closed ? 0.031 : 0.045;
  const p = (a, b, c) => [a, b, c, 0, 0, 0, 1];
  return [p(0, 0, 0), ...blockNames.map((n) => p(...f.blocks[n])), p(x, y, z + 0.045), p(x, y + gap, z + 0.01), p(x, y - gap, z + 0.01)];
}

// frames arrive faster than they should play; drain them at screen rate
const frames = [];
(function play() {
  if (frames.length) {
    const f = frames.shift();
    if (frames.length > 240) frames.splice(0, frames.length - 240);
    viewer.frame(poses(f));
    $("t").textContent = f.t;
  }
  requestAnimationFrame(play);
})();

// --- context panel -------------------------------------------------------------------
function contextCard(k, action, observation) {
  const li = document.createElement("li");
  li.innerHTML = '<div class="k"></div><pre class="a"></pre><pre class="o"></pre>';
  li.querySelector(".k").textContent = `a${sub(k)} → o${sub(k + 1)}`;
  li.querySelector(".a").textContent = action;
  li.querySelector(".o").textContent = observation;
  $("ctx").append(li);
  $("ctx").scrollTop = $("ctx").scrollHeight;
  $("k").textContent = k + 1;
}
const sub = (n) => String(n).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[d]);

// --- python worker -------------------------------------------------------------------
let worker = null;
let ready = null;
const pending = new Map();
let currentOut = null;

function startWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url));
  $("pystatus").textContent = "loading Python…";
  ready = new Promise((resolve) => {
    worker.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "ready") { $("pystatus").textContent = "Python ready"; resolve(); }
      else handle(m);
    };
  });
  worker.postMessage({ type: "init", runtime });
}

function handle(m) {
  switch (m.type) {
    case "stdout": if (currentOut) currentOut.textContent += m.text + "\n"; break;
    case "scene": loadScene(m.blocks); frames.length = 0; break;
    case "frame": frames.push(m); break;
    case "context_clear": $("ctx").innerHTML = ""; $("k").textContent = 0; break;
    case "context": contextCard(m.k, m.action, m.observation); break;
    case "thinking": $("pystatus").textContent = `${m.model} thinking…`; break;
    case "done": {
      $("pystatus").textContent = "Python ready";
      const p = pending.get(m.id);
      pending.delete(m.id);
      p?.(m.error);
      break;
    }
  }
}

let nextId = 0;
let queue = Promise.resolve();
function runPython(code, out) {
  queue = queue.then(async () => {
    if (!worker) startWorker();
    await ready;
    currentOut = out;
    const id = ++nextId;
    return new Promise((resolve) => {
      pending.set(id, resolve);
      worker.postMessage({ type: "run", id, code });
    });
  });
  return queue;
}

// --- cells -----------------------------------------------------------------------------
const cells = [];
for (const el of document.querySelectorAll(".cell")) {
  const original = el.querySelector("script").textContent.replace(/^\n/, "").replace(/\s+$/, "");
  el.innerHTML = '<div class="bar"><button class="run" title="Run (Shift+Enter)">Run</button><span class="state"></span><button class="reset" title="Back to the original code">reset</button></div><div class="editor"></div><pre class="out" hidden></pre>';
  const cell = { el, original, ran: false };
  cell.view = new EditorView({
    doc: original,
    parent: el.querySelector(".editor"),
    extensions: [basicSetup, python(), keymap.of([{ key: "Shift-Enter", run: () => { run(cell); return true; } }])],
  });
  el.querySelector(".run").onclick = () => run(cell);
  el.querySelector(".reset").onclick = () => cell.view.dispatch({ changes: { from: 0, to: cell.view.state.doc.length, insert: original } });
  cells.push(cell);
}

async function run(cell) {
  const out = cell.el.querySelector(".out");
  const state = cell.el.querySelector(".state");
  out.hidden = false;
  out.textContent = "";
  out.classList.remove("error");
  state.textContent = worker ? "running…" : "loading Python (first run only)…";
  cell.el.classList.add("running");
  const error = await runPython(cell.view.state.doc.toString(), out);
  cell.el.classList.remove("running");
  cell.ran = !error;
  state.textContent = "";
  if (error) {
    out.classList.add("error");
    out.textContent += error;
    if (/NameError/.test(error)) offerRunAbove(cell, out);
  }
  if (!out.textContent.trim()) out.hidden = true;
}

function offerRunAbove(cell, out) {
  const b = document.createElement("button");
  b.className = "above";
  b.textContent = "Run the cells above first";
  b.onclick = async () => {
    for (const c of cells) {
      if (c === cell) break;
      if (!c.ran) await run(c);
    }
    run(cell);
  };
  out.append("\n", b);
}

// --- model picker --------------------------------------------------------------------------
const picker = document.querySelector("[data-model-picker] .bar");
if (picker) {
  const cell = cells.find((c) => c.el.hasAttribute("data-model-picker"));
  const sel = document.createElement("select");
  sel.add(new Option("scripted_model (offline)", "scripted_model"));
  picker.insertBefore(sel, picker.querySelector(".state"));
  fetch("/api/tutorial/models").then((r) => r.json()).then((d) => {
    for (const m of d.models) sel.add(new Option(m, `llm("${m}")`));
  }).catch(() => {});
  sel.onchange = () => {
    const doc = cell.view.state.doc.toString();
    const next = doc.replace(/^model = .*$/m, `model = ${sel.value}`);
    cell.view.dispatch({ changes: { from: 0, to: doc.length, insert: next } });
    run(cell);
  };
}

// a still table before Python loads
loadScene({ "red block": [0.85, 0.2, 0.2], "green block": [0.25, 0.7, 0.35], "blue block": [0.2, 0.35, 0.85] });
frames.push({ t: 0, gripper: [0, -0.05, 0.3], closed: false, blocks: { "red block": [0.12, -0.14, 0.025], "green block": [0.16, 0.1, 0.025], "blue block": [-0.06, 0.16, 0.025] } });

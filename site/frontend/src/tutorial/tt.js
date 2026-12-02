// /tutorial: the paper's running example (Push-T), live. Python runs in a worker (Pyodide), the model on the
// visitor's GPU or CPU (models.js), and the arena on the right shows every control step.
import { EditorView, basicSetup } from "codemirror";
import { keymap } from "@codemirror/view";
import { python } from "@codemirror/lang-python";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { tags as t } from "@lezer/highlight";
import katex from "katex";
import "katex/dist/katex.min.css";
import { draw } from "./arena.js";
import * as models from "./models.js";
import { MODELS } from "./models_config.js";
import pushtSrc from "./pusht.py?raw";
import runtimeSrc from "./runtime.py?raw";
import { buildScript } from "./script.js";

const COLAB_URL = "";      // the Colab version of this notebook, once it is public
const STAND_IN = "stand-in";
const $ = (id) => document.getElementById(id);
$("runtime-src").textContent = runtimeSrc;
$("pusht-src").textContent = pushtSrc;
for (const el of document.querySelectorAll(".m, .eq")) {
  katex.render(el.textContent, el, { displayMode: el.classList.contains("eq"), throwOnError: false });
}

// --- arena -------------------------------------------------------------------------------
// Before anything runs, the arena shows seed 0's start (gym-pusht's reset(seed=0)).
const START = { polys: [[[-60, 0], [60, 0], [60, 30], [-60, 30]], [[-15, 30], [15, 30], [15, 120], [-15, 120]]],
  agent: [390, 304], block: [241.54, 268.52, -2.8841], goal: [256, 256, Math.PI / 4], action: null, coverage: 0.266,
  keep_out: null };
const live = [];           // frames waiting to be drawn
let last = null;
let replay = null;         // {frames, i} while an episode replays
let steps = 0;

function show(f) {
  last = f;
  draw($("arena"), f);
  $("coverage").style.width = `${Math.min(100, f.coverage * 100)}%`;
  $("coverage-n").textContent = f.coverage.toFixed(2);
  $("legend-keep").hidden = !f.keep_out;
}

// Colab's GIFs show one control step per frame at 10 fps. Live runs play at 60 steps/s (faster when the
// simulator gets far ahead of the screen); replays at 40 steps/s.
const LIVE_BACKLOG = 90;
const REPLAY_FPS = 40;
let lastReplay = 0;
(function play(now) {
  if (replay) {
    if (now - lastReplay >= 1000 / REPLAY_FPS) {
      lastReplay = now;
      show(replay.frames[replay.i++]);
      $("t").textContent = replay.i;
      if (replay.i >= replay.frames.length) replay = null;
    }
  } else if (live.length) {
    const n = live.length > 2 * LIVE_BACKLOG ? 3 : live.length > LIVE_BACKLOG ? 2 : 1;
    show(live.splice(0, n).at(-1));
  } else if (!last) {
    show(START);
  }
  requestAnimationFrame(play);
})(0);
new ResizeObserver(() => last && draw($("arena"), last)).observe($("arena"));

const episodes = new Map();
function addEpisode(name, frames) {
  episodes.set(name, { frames, decisions: decisions.slice() });
  let b = [...$("episodes").children].find((x) => x.dataset.name === name);
  if (!b) {
    b = document.createElement("button");
    b.dataset.name = name;
    $("episodes").append(b);
  }
  b.textContent = `▶ ${name}`;
  b.title = `Replay "${name}" (${frames.length} steps)`;
  b.onclick = () => {
    const ep = episodes.get(name);
    live.length = 0;
    replay = { frames: ep.frames, i: 0 };
    clearLog();
    for (const [o, r] of ep.decisions) decision(o, r);
  };
  $("episodes-head").hidden = false;
}

// --- decisions ---------------------------------------------------------------------------
let k = 0;
let decisions = [];      // [observation, reply] since the last cell started
function clearLog() {
  k = 0; decisions = [];
  $("k").textContent = 0;
  $("log").innerHTML = "";
}
// A tool call as name(arg=value), parsed the way the paper's execute() does; null if it would fail there.
function callText(reply) {
  try {
    const c = JSON.parse(reply.slice(reply.indexOf("{"), reply.lastIndexOf("}") + 1));
    if (typeof c.name !== "string") return null;
    const args = Object.entries(c.arguments || {}).map(([a, v]) => `${a}=${JSON.stringify(v)}`).join(", ");
    const rest = reply.replace(/<tool_call>[\s\S]*<\/tool_call>/, "").trim();
    return `${c.name}(${args})${rest ? `\n${rest}` : ""}`;
  } catch {
    return null;
  }
}
const KINDS = [["Refused", "refused"], ["Error", "error"]];

function decision(obs, reply) {
  decisions.push([obs, reply]);
  const li = document.createElement("li");
  li.innerHTML = '<div class="k"></div><pre class="o"></pre><pre class="a"></pre>';
  li.querySelector(".k").textContent = `turn ${String(k).padStart(2, "0")}`;
  const o = li.querySelector(".o"), a = li.querySelector(".a");
  o.textContent = obs;
  const kind = KINDS.find(([p]) => obs.trimStart().startsWith(p));      // what the previous call returned
  if (kind) { o.classList.add(kind[1]); o.dataset.kind = kind[1]; }
  a.textContent = (reply && callText(reply)) || reply || "(empty reply)";
  a.title = reply;
  $("log").append(li);
  $("log").scrollTop = $("log").scrollHeight;
  $("k").textContent = ++k;
}

// --- python ------------------------------------------------------------------------------
let worker = null;
let ready = null;
const pending = new Map();
let currentOut = null;

function startWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  ready = new Promise((resolve, reject) => {
    const fail = (error) => { setPy("Python failed to load"); worker = null; reject(new Error(`Python failed to load: ${error}`)); };
    if (!self.crossOriginIsolated) {     // coi-serviceworker reloads the page once to get here
      return fail("reload the page (it needs cross-origin isolation for shared memory)");
    }
    worker.onerror = (e) => fail(e.message || "the worker crashed");
    worker.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "ready") { setPy("Python ready"); resolve(); }
      else if (m.type === "failed") fail(m.error);
      else handle(m);
    };
    shared = new SharedArrayBuffer(16 + REPLY_BYTES);
    ctrl = new Int32Array(shared, 0, 4);
    worker.postMessage({ type: "init", files: { "pusht.py": pushtSrc, "runtime.py": runtimeSrc }, shared });
    worker.postMessage({ type: "model", model: $("model").value });
  });
}

// The model's reply, written where the waiting Python worker reads it (see worker.js)
const REPLY_BYTES = 1 << 20;
let shared = null, ctrl = null;
function reply(text, error) {
  const data = new TextEncoder().encode(error ?? text ?? "").slice(0, REPLY_BYTES);
  new Uint8Array(shared, 16).set(data);
  Atomics.store(ctrl, 1, data.length);
  Atomics.store(ctrl, 0, error != null ? 2 : 1);
  Atomics.notify(ctrl, 0);
}

const setPy = (text) => { $("pystatus").textContent = text; };

async function handle(m) {
  switch (m.type) {
    case "status": setPy(m.text); break;
    case "stdout": if (currentOut) { currentOut.hidden = false; currentOut.textContent += m.text + "\n"; } break;
    case "frame": replay = null; live.push(m); $("t").textContent = ++steps; break;
    case "decision": decision(m.observation, m.reply); break;
    case "episode": addEpisode(partOf(currentCell) || m.name, m.frames); break;
    case "llm": {
      let text = null, error = null;
      try {
        const req = JSON.parse(m.body);
        setPy(models.loaded(req.model) ? `${req.model} is thinking…` : `loading ${req.model}…`);
        text = await models.chat(req, progress);
        modelLoaded(req.model);
      } catch (err) {
        error = String(err.message || err);
        if (err.gpu) $("model-state").textContent = error;
      }
      setPy("running…");
      reply(text, error);
      break;
    }
    case "done": {
      const p = pending.get(m.id);
      pending.delete(m.id);
      p?.(m.error);
      break;
    }
  }
}

let nextId = 0;
let queue = Promise.resolve();
function runPython(code, out, { quiet = false } = {}) {
  queue = queue.then(async () => {
    if (!worker) startWorker();
    try {
      await ready;
    } catch (err) {
      return err.message;
    }
    currentOut = out;
    if (!quiet) {
      steps = 0;
      $("t").textContent = 0;
      clearLog();
    }
    setPy("running…");
    $("stop").hidden = false;
    const id = ++nextId;
    const error = await new Promise((resolve) => {
      pending.set(id, resolve);
      worker.postMessage({ type: "run", id, code });
    });
    $("stop").hidden = true;
    setPy("Python ready");
    return error;
  });
  return queue;
}

$("stop").onclick = () => { if (batch) batch.cancelled = true; if (ctrl) Atomics.store(ctrl, 2, 1); models.stop(); };

// --- cells -------------------------------------------------------------------------------
// Running a cell first runs the cells it needs that haven't run yet: the unrun cells above it in its own scope,
// and the base scope's definitions (Steps 1-6, not the episodes). A scope starts at each "restore" cell, which
// re-runs the paper's cells named in data-restore, so every later section starts from the policy of Steps 1-6.
// "boiler" cells (setup code) start folded; "optional" cells (a worked solution) only run when asked;
// "local" cells (episodes and what reads them) never run for another scope.
const cells = [];
const byId = {};

// Edits are kept in this browser (localStorage), per cell; a cell whose original text changes starts over.
let quiet = false;           // set while the page itself rewrites a cell (the MODEL line)
function hash(t) { let h = 0; for (let i = 0; i < t.length; i++) h = (h * 31 + t.charCodeAt(i)) | 0; return (h >>> 0).toString(36); }
function load(key) { try { return localStorage.getItem(key); } catch { return null; } }
function save(cell) {
  const code = cell.view.state.doc.toString();
  try {
    if (code === cell.original) localStorage.removeItem(cell.key);
    else localStorage.setItem(cell.key, code);
  } catch {}
}
// GitHub's dark colours for the editor
const dark = [
  EditorView.theme({
    "&": { color: "#e6edf3", backgroundColor: "#0d1117" },
    ".cm-content": { caretColor: "#e6edf3" },
    ".cm-cursor, .cm-dropCursor": { borderLeftColor: "#e6edf3" },
    "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, ::selection": { backgroundColor: "#264f78" },
    ".cm-activeLine": { backgroundColor: "#161b2266" },
    ".cm-activeLineGutter": { backgroundColor: "#161b22", color: "#e6edf3" },
    ".cm-gutters": { backgroundColor: "#0d1117", color: "#6e7681", border: "none" },
    ".cm-matchingBracket": { backgroundColor: "#3fb95033", outline: "1px solid #3fb95066" },
  }, { dark: true }),
  syntaxHighlighting(HighlightStyle.define([
    { tag: [t.keyword, t.operatorKeyword, t.controlKeyword, t.definitionKeyword, t.modifier], color: "#ff7b72" },
    { tag: [t.string, t.special(t.string)], color: "#a5d6ff" },
    { tag: [t.comment, t.lineComment, t.blockComment], color: "#8b949e", fontStyle: "italic" },
    { tag: [t.number, t.bool, t.null, t.atom], color: "#79c0ff" },
    { tag: [t.function(t.variableName), t.function(t.propertyName), t.definition(t.function(t.variableName))], color: "#d2a8ff" },
    { tag: [t.className, t.definition(t.className)], color: "#ffa657" },
    { tag: [t.propertyName], color: "#79c0ff" },
    { tag: [t.self, t.standard(t.variableName)], color: "#79c0ff" },
    { tag: [t.operator, t.punctuation, t.bracket], color: "#e6edf3" },
  ])),
];

let lastScope = null;
let scope = "base";
const text = (el) => el?.textContent.replace(/^\n/, "").replace(/\s+$/, "");
for (const el of document.querySelectorAll(".cell")) {
  let original = text(el.querySelector('script[type="text/x-python"]'));
  const restore = el.classList.contains("restore");
  if (restore) {
    scope = el.dataset.scope;
    original = "# The paper's code as printed above, run again: a new simulator and the harness of Steps 2 to 5.\n\n"
      + el.dataset.restore.split(/\s+/).map((id) => byId[id]).join("\n\n");
  }
  // a cell that ends in an episode (Code 10) gives the "run again" cells only its definitions
  if (el.dataset.id) byId[el.dataset.id] = el.dataset.defsUntil ? original.split(el.dataset.defsUntil)[0].trimEnd() : original;
  el.innerHTML = '<div class="bar"><button class="run" title="Run (Shift+Enter)">Run</button><span class="state"></span>'
    + (restore ? "" : '<button class="reset" title="Back to the original code">reset</button>')
    + '<button class="copy" title="Copy the code">Copy</button></div>'
    + '<div class="editor"></div><pre class="out" hidden></pre>';
  const cell = { el, original, scope, ran: false, chosen: false, optional: el.classList.contains("optional"),
    episode: el.classList.contains("episode"), setup: el.classList.contains("setup"),
    local: el.classList.contains("local") };
  cell.key = `tt:v1:${cells.length}:${hash(original)}`;
  cell.view = new EditorView({
    doc: (!restore && load(cell.key)) || original,
    parent: el.querySelector(".editor"),
    extensions: [basicSetup, python(), EditorView.lineWrapping, ...(restore ? [EditorView.editable.of(false)] : []),
      dark, keymap.of([{ key: "Shift-Enter", run: () => { run(cell); return true; } }]),
      EditorView.updateListener.of((u) => { if (u.docChanged && !quiet) { save(cell); stale(cell); } })],
  });
  el.querySelector(".run").onclick = () => run(cell);
  copyButton(el.querySelector(".copy"), () => cell.view.state.doc.toString());
  if (!restore) el.querySelector(".reset").onclick = () => setCode(cell, cell.original);
  if (el.classList.contains("boiler") || restore) {          // fold setup code away, one click to open
    const d = document.createElement("details");
    d.className = "fold";
    d.innerHTML = `<summary>${el.dataset.title || "Setup code"}</summary>`;
    el.replaceWith(d);
    d.append(el);
    cell.fold = d;
  }
  cells.push(cell);
}

// An edited cell, and the cells after it that may use what it defines, run again next time.
function stale(cell) {
  const i = cells.indexOf(cell);
  for (const c of cells.slice(i)) {
    if (c === cell || c.scope === cell.scope || cell.scope === "base") c.ran = c.done = false;
  }
  cell.el.querySelector(".state").textContent = "";
  refreshToc();
}

function copyButton(button, getText) {
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(getText());
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy failed";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 1400);
  };
}

// Code shown on the page that isn't a cell: the pseudocode and the full sources
for (const pre of document.querySelectorAll("pre.pseudo, #runtime-src, #pusht-src")) {
  const box = document.createElement("div");
  box.className = "copyable";
  pre.replaceWith(box);
  const b = Object.assign(document.createElement("button"), { className: "copy", type: "button", textContent: "Copy" });
  box.append(b, pre);
  copyButton(b, () => pre.textContent);
}

// What a run did, for cells that print nothing (most only define things later cells use)
function ranText(code) {
  const names = [];
  for (const line of code.split("\n")) {
    const m = line.match(/^(?:async\s+)?(?:def|class)\s+(\w+)/) || line.match(/^([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)/);
    if (m) for (const n of m[1].split(/\s*,\s*/)) if (!names.includes(n)) names.push(n);
  }
  if (!names.length) return "Ran.";
  const shown = names.slice(0, 5).join(", ") + (names.length > 5 ? `, and ${names.length - 5} more` : "");
  return `Ran. Defines ${shown}.`;
}

// --- side navigation -------------------------------------------------------------------------
// One entry per section, subsection and step, linked to its heading. An entry turns green once every cell in it
// has run (since its last edit); the entry for what is on screen is highlighted.
const toc = [];
{
  const nodes = [...document.querySelectorAll("#notebook h2, #notebook h3, #notebook h4, #notebook .cell")]
    .filter((el) => !el.closest("#source"));
  let n = 0;
  nodes.forEach((el, i) => {
    if (el.classList.contains("cell")) return;
    const level = +el.tagName[1];
    const mine = [];
    for (const other of nodes.slice(i + 1)) {
      if (other.classList.contains("cell")) { const c = cells.find((x) => x.el === other); if (c) mine.push(c); }
      else if (+other.tagName[1] <= level) break;
    }
    el.id ||= `part-${++n}`;
    const title = [...el.childNodes].filter((x) => x.nodeName !== "BUTTON").map((x) => x.textContent).join(" ")
      .replace(/\s+/g, " ").trim();
    const li = Object.assign(document.createElement("li"), { className: `l${level}` });
    li.append(Object.assign(document.createElement("a"), { href: `#${el.id}`, textContent: title }));
    $("toc-list").append(li);
    toc.push({ el, li, cells: mine });
  });
}

function refreshToc() {
  for (const t of toc) {
    const need = t.cells.filter((c) => !c.optional || c.chosen);
    t.li.classList.toggle("ran", need.length > 0 && need.every((c) => c.done));
  }
}

let spying = false;
$("notebook").addEventListener("scroll", () => {
  if (spying) return;
  spying = true;
  requestAnimationFrame(() => {
    spying = false;
    const top = $("notebook").getBoundingClientRect().top + 90;
    let current = toc[0];
    for (const t of toc) if (t.el.getBoundingClientRect().top <= top) current = t;
    for (const t of toc) t.li.classList.toggle("current", t === current);
    current?.li.scrollIntoView({ block: "nearest" });
  });
});

// --- run all / run section ------------------------------------------------------------------
// Runs cells in order (each with what it needs), stopping at the first error or at Stop. Run all skips
// "Your turn", which only runs from its own button or cells.
let batch = null;
async function runBatch(list, button) {
  if (batch) return;
  batch = { cancelled: false };
  const buttons = [...document.querySelectorAll(".run-batch")];
  const label = button.textContent;
  buttons.forEach((b) => { b.disabled = true; });
  try {
    for (const [i, c] of list.entries()) {
      if (batch.cancelled) break;
      if (c.optional && !c.chosen) continue;
      button.textContent = `Running ${i + 1} of ${list.length}…`;
      if (!(await run(c))) break;
    }
  } finally {
    batch = null;
    button.textContent = label;
    buttons.forEach((b) => { b.disabled = false; });
  }
}

for (const section of document.querySelectorAll("#notebook section")) {
  const mine = cells.filter((c) => section.contains(c.el));
  if (!mine.length) continue;
  const b = document.createElement("button");
  b.className = "run-batch run-section";
  b.textContent = "Run section";
  b.onclick = () => runBatch(mine, b);
  section.querySelector("h2").append(b);
}
const RUN_ALL_DECISIONS = 60;     // about what Run all asks of the model (seed 0)
$("run-all").onclick = () => {
  const spec = MODELS[$("model").value];
  const name = $("model").value;
  if (spec?.device === "wasm" && !confirm(`Run all asks ${name} for about ${RUN_ALL_DECISIONS} decisions. On a laptop CPU `
    + `that takes about ${Math.round((RUN_ALL_DECISIONS * spec.secondsPerDecision) / 60)} minutes`
    + `${models.loaded(name) ? "" : `, after a ${spec.size} download the first time`}. Run all?`)) return;
  runBatch(cells.filter((c) => !c.el.closest("#diy")), $("run-all"));
};

function setCode(cell, code, { persist = true } = {}) {
  quiet = !persist;
  cell.view.dispatch({ changes: { from: 0, to: cell.view.state.doc.length, insert: code } });
  quiet = false;
}

$("reset-all").onclick = () => {
  if (!confirm("Put every cell back to its original code? Your edits are lost.")) return;
  for (const c of cells) if (c.view.state.facet(EditorView.editable)) setCode(c, c.original);
  try { for (const key of Object.keys(localStorage)) if (key.startsWith("tt:")) localStorage.removeItem(key); } catch {}
  setModel($("model").value);
};

// The page as one script that runs with the paper's packages. "Your turn" and worked solutions are left out.
$("download").onclick = () => {
  const title = (c) => [...c.el.closest("section").querySelector("h2").childNodes]
    .filter((n) => n.nodeName !== "BUTTON").map((n) => n.textContent).join("").replace(/\s+/g, " ").trim();
  const parts = cells.filter((c) => !c.optional && !c.el.closest("#diy"))
    .map((c) => ({ section: title(c), code: c.view.state.doc.toString(), episode: c.episode }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([buildScript(parts)], { type: "text/x-python" }));
  a.download = "agentic_policy_tutorial.py";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

async function run(cell) {
  if (cell.optional) cell.chosen = true;
  if (cell.episode) {            // a new episode: a fresh simulator and the model's seed, as in a fresh script
    for (const c of cells) {
      if (c.el.dataset.id === "sim" || c.el.dataset.id === "model" || (c.setup && c.scope === cell.scope)) c.ran = false;
    }
  }
  if (cell.scope !== lastScope) {      // another section ran since: this one's cells run again
    for (const c of cells) if (c.scope === cell.scope) c.ran = false;
  }
  lastScope = cell.scope;
  for (const c of cells) {
    if (c === cell) break;
    if (c.ran || (c.optional && !c.chosen)) continue;
    if (c.scope !== cell.scope && (c.scope !== "base" || c.local)) continue;
    if (!(await runOne(c))) {
      c.fold?.setAttribute("open", "");
      c.el.scrollIntoView({ behavior: "smooth", block: "center" });
      return false;
    }
  }
  return runOne(cell);
}

let currentCell = null;
// the most specific part of the page (step or subsection) that holds a cell: replays are named after it
function partOf(cell) {
  let best = null;
  for (const t of toc) if (t.cells.includes(cell)) best = t;
  return best?.li.textContent;
}

async function runOne(cell) {
  currentCell = cell;
  const out = cell.el.querySelector(".out");
  const state = cell.el.querySelector(".state");
  out.hidden = true;
  out.textContent = "";
  out.classList.remove("error");
  state.textContent = worker ? "queued…" : "loading Python (first run only)…";
  cell.el.classList.add("running");
  const error = await runPython(cell.view.state.doc.toString(), out);
  cell.el.classList.remove("running");
  cell.ran = !error;
  if (!error) cell.done = true;
  state.textContent = error ? "" : ranText(cell.view.state.doc.toString());
  refreshToc();
  if (error) {
    out.hidden = false;
    out.classList.add("error");
    out.textContent += error;
  }
  return !error;
}

// --- model card ----------------------------------------------------------------------------
function progress(r) {
  $("model-bar").hidden = false;
  $("model-fill").style.width = `${Math.round((r.progress || 0) * 100)}%`;
  $("model-state").textContent = r.text;
}

const where = (name) => (MODELS[name].device === "wasm" ? "CPU" : "GPU");

function modelLoaded(name) {
  if (name !== $("model").value) return;
  $("model-state").textContent = `${name} is loaded on your ${where(name)}.`;
  $("model-bar").hidden = true;
  $("load").hidden = true;
}

// The menu picks the model that the paper's code talks to; its MODEL line stays as printed
function setModel(name) {
  worker?.postMessage({ type: "model", model: name });
}

function showModel() {
  const name = $("model").value;
  setModel(name);
  if (name === STAND_IN) {
    $("load").hidden = true;
    $("model-state").textContent = "The stand-in is a few if-statements that answer the way a model might. No download.";
  } else if (models.loaded(name)) {
    modelLoaded(name);
  } else {
    $("load").hidden = false;
    $("load").disabled = false;
    $("load").textContent = `Load ${name}`;
    const runs = `${name} runs on your ${where(name)}${where(name) === "CPU" ? ", more slowly than on a GPU" : ""}. `;
    $("model-state").textContent = runs + `It downloads once (${MODELS[name].size}), then stays cached.`;
    models.stored(name).then((yes) => {
      if (yes && $("model").value === name && !models.loaded(name)) $("model-state").textContent = runs + "It's stored in this browser.";
    });
  }
}
$("model").onchange = showModel;

models.setGpuAdvice("Pick LittleLamb on your CPU in the model menu instead: slower, but it doesn't use the GPU.");

async function setupModelCard() {
  if (COLAB_URL) { $("colab").href = COLAB_URL; $("colab").hidden = false; }
  const g = await models.gpuInfo();
  for (const name of Object.keys(MODELS)) {
    if (g || where(name) === "CPU") $("model").add(new Option(`${name} (${MODELS[name].size}, on your ${where(name)})`, name));
  }
  $("model").add(new Option("Stand-in (no model, runs anywhere)", STAND_IN));
  $("model").value = g ? "LittleLamb-0.3B" : "LittleLamb-0.3B-CPU";       // the paper's model
  if (!g) $("model-card").classList.add("off");
  $("load").onclick = async () => {
    const name = $("model").value;
    $("load").disabled = true;
    try {
      await models.load(name, progress);
      modelLoaded(name);
    } catch (err) {
      $("model-state").textContent = String(err.message || err);
      $("load").disabled = false;
    }
  };
  setupFolder(g);
  showModel();
  if (!g) $("model-state").textContent = `No WebGPU in this browser, so the model runs on your CPU: ${$("model").value}, `
    + `${MODELS[$("model").value].size} the first time. Or pick the stand-in, a few if-statements that need no download.`;
}
// the visitor's own copy of the model files (models.importFolder)
function setupFolder(g) {
  const ll = MODELS["LittleLamb-0.3B"], qwen = MODELS["Qwen3-4B"].ids[g?.f16 ? 0 : 1];
  $("own-copy-cmds").textContent = [
    `hf download ${ll.repo} --revision ${ll.revision} --exclude "onnx/model_*" --local-dir littlelamb`,
    ...(g ? [`hf download mlc-ai/${qwen} --local-dir qwen3-4b`] : []),
  ].join("\n");
  $("folder").onclick = () => $("folder-input").click();
  $("folder-input").onchange = async () => {
    const files = $("folder-input").files;
    if (!files.length) return;
    $("folder").disabled = true;
    try {
      const names = await models.importFolder(files, progress);
      const name = names.find((n) => [...$("model").options].some((o) => o.value === n));
      if (name) {
        $("model").value = name;
        showModel();
      }
      $("model-state").textContent = name ? `${name} is stored in this browser. Load it to start.`
        : `${names[0]} is stored in this browser, but it needs WebGPU, which this browser doesn't have.`;
    } catch (err) {
      $("model-state").textContent = String(err.message || err);
    }
    $("model-bar").hidden = true;
    $("folder").disabled = false;
    $("folder-input").value = "";
  };
}

setupModelCard();

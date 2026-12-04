// /tutorial: the paper's running example (Push-T), live. Python runs in a worker (Pyodide), the model on the
// visitor's GPU or CPU (models.js), and the arena on the right shows every control step.
import { EditorView, basicSetup } from "codemirror";
import { keymap } from "@codemirror/view";
import { python } from "@codemirror/lang-python";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { tags as t } from "@lezer/highlight";
import katex from "katex";
import "katex/dist/katex.min.css";
import "./layout.js";
import { draw } from "./arena.js";
import * as models from "./models.js";
import { MODELS } from "./models_config.js";
import pushtSrc from "./pusht.py?raw";
import runtimeSrc from "./runtime.py?raw";
import { buildScript } from "./script.js";
import scriptUrl from "@script?url";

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
let replay = null;         // {frames, i, t} while an episode replays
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
      const f = replay.frames[replay.i++];
      show(f);
      if (f.action) replay.t++;                 // control steps, as in a live run: not the start pose
      $("t").textContent = replay.t;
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
  b.disabled = busy;
  b.textContent = `▶ ${name}`;
  b.title = `Replay "${name}" (${frames.filter((f) => f.action).length} steps, run with ${named(cellModel)})`;
  b.onclick = () => {
    const ep = episodes.get(name);
    live.length = 0;
    replay = { frames: ep.frames, i: 0, t: 0 };
    clearLog();
    for (const [o, r] of ep.decisions) decision(o, r);
  };
  $("episodes-head").hidden = false;
}

// --- decisions ---------------------------------------------------------------------------
let k = 0;
let decisions = [];      // [observation, reply] since the last cell that moved the robot or called the model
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

// A worker script that can't be fetched fires an error without a message: after a redeploy the tab asks for a
// file that is gone (or the connection dropped)
const UPDATED = "the page was updated since you opened it (or the connection dropped): reload the page to continue. Your edits are kept.";

function startWorker() {
  ready = new Promise((resolve, reject) => {
    let w = null, loaded = false;
    // a load that fails ends its worker: the next Run starts a new one
    const fail = (error) => {
      w?.terminate();
      if (worker === w) { worker = null; setPy("Python failed to load"); }
      reject(new Error(`Python failed to load: ${error}`));
    };
    if (!self.crossOriginIsolated) {     // coi-serviceworker reloads the page once to get here
      return fail(navigator.serviceWorker?.controller ? "reload the page (it needs cross-origin isolation for shared memory)"
        : "this browser did not start the page's service worker, which the page needs for shared memory. Allow site data (cookies) for this site, then reload");
    }
    w = worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    w.onerror = (e) => {
      if (!loaded) return fail(e.message || UPDATED);
      e.preventDefault?.();
      if (worker === w) restartPython(`Python stopped after an error outside the cell (${e.message || "the worker crashed"}). `
        + "It starts again at the next Run, and every cell runs again.");
    };
    w.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "ready") { loaded = true; setPy("Python ready"); resolve(); }
      else if (m.type === "failed") fail(m.error);
      else if (worker === w) handle(m);
    };
    shared = new SharedArrayBuffer(16 + REPLY_BYTES);
    ctrl = new Int32Array(shared, 0, 4);
    w.postMessage({ type: "init", files: { "pusht.py": pushtSrc, "runtime.py": runtimeSrc }, shared });
    w.postMessage({ type: "model", model: $("model").value });
  });
}

// Python's state is gone (its worker failed, or did not stop): the worker ends, the cell that was running gets
// the reason, and every cell runs again next time, in a new worker.
function restartPython(why) {
  worker?.terminate();
  worker = null;
  for (const c of cells) c.ran = c.tried = c.done = false;
  lastScope = null;
  refreshToc();
  setPy(why);
  for (const p of pending.values()) p(why);
  pending.clear();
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
    case "stdout": if (sink) print(m.text); break;
    case "frame": fresh(); replay = null; live.push(m); if (m.action) steps++; $("t").textContent = steps; break;
    case "decision": fresh(); decision(m.observation, m.reply); break;
    case "episode": addEpisode(partOf(currentCell) || m.name, m.frames); break;
    case "llm": {
      let text = null, error = null, req = null;
      try {
        req = JSON.parse(m.body);
        setPy(models.loaded(req.model) ? `${req.model} is thinking…` : `loading ${req.model}…`);
        if (MODELS[req.model] && !models.loaded(req.model) && !models.busy(req.model)) starting(req.model);
        waitingFor = { model: req.model, ac: new AbortController() };       // the menu can end a wait for a load
        text = await models.chat(req, (r) => progress(r, req.model), { signal: waitingFor.ac.signal });
        modelLoaded(req.model);
      } catch (err) {
        error = String(err.message || err);
        if (err.gpu) card(error);
        if (req && models.busy(req.model)) models.load(req.model).then(() => modelLoaded(req.model),     // Stop while loading: the load goes on
          (e) => loadFailed(req.model, e));
        else if (req && MODELS[req.model] && !models.loaded(req.model)) loadFailed(req.model, err);      // the load failed
        else if (req && models.loaded(req.model)) modelLoaded(req.model);     // loaded: no progress text may stay
      } finally {
        waitingFor = null;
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

// The transcript and the counters show the last cell that moved the robot or called the model: a cell that only
// prints or defines things leaves them as they are. t counts control steps, not the start pose.
let clearPending = false;
function fresh() {
  if (!clearPending) return;
  clearPending = false;
  steps = 0;
  $("t").textContent = 0;
  clearLog();
}

// What a cell printed. A long output keeps its first and last lines, with a count of those left out, and is
// drawn once per frame: drawing it line by line slowed the page down quadratically and crashed it at 200,000 lines.
const HEAD = 500, TAIL = 500;
let sink = null;           // {out, head, tail, skipped, frame} of the cell that runs; the last line may be unfinished
function print(text) {
  const [first, ...rest] = text.split("\n");
  const open = sink.tail.length ? sink.tail : sink.head;
  open[open.length - 1] += first;
  for (const line of rest) {
    if (sink.head.length < HEAD) sink.head.push(line);
    else sink.tail.push(line);
  }
  if (sink.tail.length > 2 * TAIL) { sink.skipped += sink.tail.length - TAIL; sink.tail = sink.tail.slice(-TAIL); }
  sink.frame ||= requestAnimationFrame(paint);
}
function paint() {
  if (!sink) return;
  cancelAnimationFrame(sink.frame);
  sink.frame = 0;
  const skipped = sink.skipped + Math.max(0, sink.tail.length - TAIL);
  const text = sink.head.join("\n") + (skipped ? `\n… ${skipped} lines not shown …` : "")
    + (sink.tail.length ? "\n" + sink.tail.slice(-TAIL).join("\n") : "");
  if (text) { sink.out.hidden = false; sink.out.textContent = text; }
}

// Stop: the flag ends a model call at once (runtime.py), SIGINT in Pyodide's interrupt buffer ends any other Python.
// Python that doesn't return to the interpreter (stuck in a library call) can't see either: after STOP_GRACE its
// worker is replaced, so the page is never left with every Run button off.
const STOP_GRACE = 5000;
const NOT_STARTED = Symbol("not started");
let nextId = 0;
let queue = Promise.resolve();
function runPython(code, out, { restore = false } = {}) {
  queue = queue.then(async () => {
    if (!worker) startWorker();
    try {
      await ready;
    } catch (err) {
      return err.message;
    }
    if (stopped) return NOT_STARTED;      // Stop was pressed before this cell started
    const w = worker;
    sink = { out, head: [""], tail: [], skipped: 0, frame: 0 };
    clearPending = true;
    setPy("running…");
    $("stop").hidden = false;
    const id = ++nextId;
    cellStarts();
    Atomics.store(ctrl, 2, 0);            // here, not in the worker: a Stop pressed before the cell starts still counts
    Atomics.store(ctrl, 3, 0);
    const error = await new Promise((resolve) => {
      pending.set(id, resolve);
      w.postMessage({ type: "run", id, code, restore });
    });
    cellEnds();
    paint();
    sink = null;
    $("stop").hidden = true;
    if (worker === w) setPy("Python ready");
    return error;
  });
  return queue;
}

$("stop").onclick = () => {
  stopped = true;
  if (ctrl) Atomics.store(ctrl, 2, 1);
  if (ctrl && pending.size) Atomics.store(ctrl, 3, 2);     // only into a cell's code: not into Python's own loading
  models.stop();
  const w = worker, id = nextId;
  if (w && pending.has(id)) {
    setTimeout(() => {
      if (worker === w && pending.has(id)) restartPython("Stopped. Python did not stop by itself, so it was restarted: every cell runs again next time.");
    }, STOP_GRACE);
  }
};

// One thing runs at a time: while a cell (with the cells it needs), a section or Run all runs, every Run button
// is off, so two chains never interleave. Stop ends the current cell and keeps the rest of the chain from starting.
let busy = false;
let stopped = false;
async function exclusive(f) {
  if (busy || asking) return false;        // asking: the "Run all" question is being prepared or is open
  setBusy(true);
  stopped = false;
  try {
    return await f();
  } finally {
    setBusy(false);
  }
}
// Replays are off too: a live run draws on the same arena and writes the same transcript.
function setBusy(on) {
  busy = on;
  for (const b of document.querySelectorAll(".cell .run, .run-batch, #episodes button")) b.disabled = on;
}
// A Run click (or Shift+Enter). Running or editing the reader's own version of what a worked solution defines
// (rotate_block in Push-A) un-chooses the solution below it, so that the reader's code runs next time. The setup
// and "start again" cells of the section do not, and neither does a click that is ignored because something runs.
function runClicked(cell) {
  if (busy || asking) return busyNote(cell);
  return exclusive(() => {
    unchoose(cell);
    return run(cell);
  });
}
// A click (Shift+Enter) that is ignored says why, for a moment, in its cell
function busyNote(cell) {
  const state = cell.el.querySelector(".state");
  const was = state.textContent, note = "Not run: something else is running. Wait for it, or press Stop.";
  if (cell.el.classList.contains("running") || was === note) return false;
  state.textContent = note;
  setTimeout(() => { if (state.textContent === note) state.textContent = was; }, 3000);
  return false;
}
const defs = (c) => [...c.view.state.doc.toString().matchAll(/^(?:async\s+)?def\s+(\w+)/gm)].map((m) => m[1]);
function unchoose(cell) {
  if (cell.optional || cell.restore) return;
  const mine = defs(cell);
  const i = cells.indexOf(cell);
  for (const c of cells.slice(i + 1)) {
    if (c.optional && c.scope === cell.scope && defs(c).some((n) => mine.includes(n))) c.chosen = false;
  }
}

// --- cells -------------------------------------------------------------------------------
// Running a cell first runs the cells it needs that haven't run yet: the unrun cells above it in its own scope,
// and the base scope's definitions (Steps 1-6, not the episodes). A scope starts at each "restore" cell, which
// re-runs the paper's cells named in data-restore, so every later section starts from the policy of Steps 1-6.
// "boiler" cells (setup code) start folded; "optional" cells (a worked solution) only run when asked;
// "local" cells (episodes and what reads them) never run for another scope.
const cells = [];
const byId = {};

// Edits are kept in this browser (localStorage), per cell; a cell whose original text changes starts over.
// A cell's key is its original text (hashed) and which copy of that text it is, not its position: a cell added to
// the page above it must not lose the reader's edit. Keys of the first version held the position too
// (tt:v1:<index>:<hash>): such an edit is found by its hash, in page order, and moved to the new key on the next save.
let quiet = false;           // set while the page itself rewrites a cell (the MODEL line)
let syncing = false;         // set while another tab's edit is copied into a cell (see "other tabs" below)
let saveFailed = false;
function hash(t) { let h = 0; for (let i = 0; i < t.length; i++) h = (h * 31 + t.charCodeAt(i)) | 0; return (h >>> 0).toString(36); }
function load(key) { try { return localStorage.getItem(key); } catch { return null; } }
const copies = {};           // hash of an original -> how many cells so far have that original
function keys(original) {
  const h = hash(original);
  const n = (copies[h] = (copies[h] || 0) + 1);
  let old = null;
  try {
    old = Object.keys(localStorage).filter((k) => k.startsWith("tt:v1:") && k.endsWith(`:${h}`))
      .sort((a, b) => a.split(":")[2] - b.split(":")[2])[n - 1] || null;
  } catch {}
  return { key: `tt:v2:${h}:${n}`, old };
}
function save(cell) {
  const code = cell.view.state.doc.toString();
  if (!syncing) cell.edited = true;          // the reader's own edit in this tab (other tabs' edits do not count)
  try {
    if (code === cell.original) localStorage.removeItem(cell.key);
    else localStorage.setItem(cell.key, code);
    if (cell.oldKey) { localStorage.removeItem(cell.oldKey); cell.oldKey = null; }
  } catch {
    // full or blocked storage: the edit still runs, but say once that it will not survive a reload
    if (!saveFailed) { saveFailed = true; $("save-note").hidden = false; }
  }
}
// GitHub's dark colors for the editor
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
    // as printed, not as edited: every Run of this section starts from the same code (see run)
    original = "# The paper's code as printed above, run again: a new simulator, the model's seed and the harness of\n"
      + "# Steps 2 to 5. Your edits to these cells are not used here.\n\n"
      + el.dataset.restore.split(/\s+/).map((id) => byId[id]).join("\n\n")
      + "\n\ntorch.manual_seed(SEED)";
  }
  // a cell that ends in an episode (Code 10) gives the "run again" cells only its definitions
  if (el.dataset.id) byId[el.dataset.id] = el.dataset.defsUntil ? original.split(el.dataset.defsUntil)[0].trimEnd() : original;
  el.innerHTML = '<div class="bar"><button class="run" title="Run (Shift+Enter)">Run</button><span class="state"></span>'
    + (restore ? "" : '<button class="reset" title="Back to the original code">reset</button>')
    + '<button class="copy" title="Copy the code">Copy</button></div>'
    + '<div class="editor"></div><pre class="out" hidden></pre>';
  const cell = { el, original, scope, restore, ran: false, chosen: false, optional: el.classList.contains("optional"),
    episode: el.classList.contains("episode"), setup: el.classList.contains("setup"),
    local: el.classList.contains("local") };
  const k = keys(original);
  cell.key = k.key;
  let saved = restore ? null : load(cell.key);
  if (saved == null && !restore && k.old) { saved = load(k.old); cell.oldKey = k.old; }
  cell.view = new EditorView({
    doc: saved || original,
    parent: el.querySelector(".editor"),
    // the Shift-Enter binding comes first: basicSetup's own keymap would insert a line break instead
    extensions: [keymap.of([{ key: "Shift-Enter", run: () => { runClicked(cell); return true; } }]),
      basicSetup, python(), EditorView.lineWrapping, ...(restore ? [EditorView.editable.of(false)] : []), dark,
      EditorView.updateListener.of((u) => { if (u.docChanged && !quiet) { save(cell); stale(cell); } })],
  });
  el.querySelector(".run").onclick = () => runClicked(cell);
  copyButton(el.querySelector(".copy"), () => cell.view.state.doc.toString());
  if (!restore) el.querySelector(".reset").onclick = () => resetCell(cell);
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
noteRestores();

// A "start again" fold says, while the reader has edited a cell it repeats, that it runs that cell as printed
function noteRestores() {
  for (const c of cells.filter((x) => x.restore)) {
    const edited = c.el.dataset.restore.split(/\s+/).some((id) => {
      const from = cells.find((x) => x.el.dataset.id === id);
      const defs = (code) => (from.el.dataset.defsUntil ? code.split(from.el.dataset.defsUntil)[0].trimEnd() : code);
      return from && defs(from.view.state.doc.toString()) !== defs(from.original);
    });
    c.fold.querySelector("summary").textContent = (c.el.dataset.title || "Setup code")
      + (edited ? " (the code as printed, without your edits)" : "");
  }
}

// "reset" puts a cell back to its original code; on an unedited cell it does nothing (so nothing is marked to run
// again).
function resetCell(cell) {
  if (cell.view.state.doc.toString() === cell.original) return false;
  const chosen = cells.map((c) => c.chosen);
  setCode(cell, cell.original);
  cells.forEach((c, i) => { c.chosen = chosen[i]; });      // a reset is not the reader's own version: a chosen solution stays
  return true;
}

// An edited cell, and the cells after it that may use what it defines, run again next time.
// In a section with a restore cell, the restore cell runs again first: the section's cells may change what they
// run on (the keep-out cell wraps observe and extends rho), so they must not run twice on top of themselves.
// c.edits counts the edits that made c stale: a cell that was running during one runs again next time.
function stale(cell) {
  const i = cells.indexOf(cell);
  const again = (c) => { c.ran = false; c.edits = (c.edits || 0) + 1; };
  for (const c of cells.slice(i)) {
    if (c === cell || c.scope === cell.scope || cell.scope === "base") { again(c); c.done = false; }
  }
  // a cell that defines things: the whole section (an episode or a report only reads, so the cells above it stay)
  if (cell.scope !== "base" && !cell.local) for (const c of cells) if (c.scope === cell.scope) again(c);
  unchoose(cell);
  cell.el.querySelector(".state").textContent = "";
  if (cell.el.dataset.id) noteRestores();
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

$("script-dl").href = scriptUrl;     // the repo's agentic_policy.py, served with the page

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
    // the heading just jumped to, even when the next one starts within the 90 px
    const target = toc.find((t) => t.el === jumpTarget);
    if (target && Math.abs(target.el.getBoundingClientRect().top - top + 90) < 20) current = target;
    for (const t of toc) t.li.classList.toggle("current", t === current);
    current?.li.scrollIntoView({ block: "nearest" });
  });
});

// --- jumps, the reading position, other tabs, leaving --------------------------------------------
// The column (#notebook; below 1000 px the page itself) is what scrolls, so the browser neither restores its
// position on a reload or Back, nor moves it on Back/Forward between headings: the page does both. CodeMirror lays
// out an editor that is off screen with an estimated height and measures it once it comes into view, so the page
// above a target can change height during and after a jump. A jump therefore puts its target at the top of the
// column again on every frame until the layout has been still for half a second, or the reader scrolls.
const scroller = () => (getComputedStyle($("notebook")).overflowY === "auto" ? $("notebook") : document.scrollingElement);
const topOf = (s) => (s === document.scrollingElement ? 0 : s.getBoundingClientRect().top);
let jumpId = 0;              // the jump in progress; a new jump or the reader's own scrolling ends it
let jumpTarget = null;
// off: how far below el's top the column's top goes (default: el's scroll-margin above it)
function jump(el, off = -(parseFloat(getComputedStyle(el).scrollMarginTop) || 0)) {
  const id = ++jumpId;
  const s = scroller();
  const t0 = performance.now();
  let still = 0;
  jumpTarget = el;
  (function settle() {
    if (id !== jumpId) return;
    const delta = el.getBoundingClientRect().top + off - topOf(s);
    const before = s.scrollTop;
    if (Math.abs(delta) > 1) s.scrollTo({ top: before + delta, behavior: "instant" });
    still = Math.abs(s.scrollTop - before) > 1 ? 0 : still + 1;      // at the end of the page it can't move: still
    if (still < 30 && performance.now() - t0 < 6000) requestAnimationFrame(settle);
  })();
}
for (const type of ["wheel", "touchstart", "keydown", "mousedown"]) {
  addEventListener(type, () => { jumpId++; jumpTarget = null; }, { capture: true, passive: true });
}
const hashTarget = () => {
  try { return location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1))); } catch { return null; }
};
// Side-navigation clicks go through history (so Back returns) without the browser's own smooth jump.
$("toc-list").addEventListener("click", (e) => {
  const a = e.target.closest("a");
  if (!a || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  const el = document.getElementById(a.hash.slice(1));
  if (!el) return;
  e.preventDefault();
  if (location.hash !== a.hash) history.pushState(null, "", a.hash);
  jump(el);
});
// Back/Forward between headings, and links to headings in the text
for (const type of ["hashchange", "popstate"]) addEventListener(type, () => { const el = hashTarget(); if (el) jump(el); });

// The reading position, per tab (sessionStorage): the nearest heading or cell at or above the column's top, and how
// far below its top the reader is. It is restored on a reload and on Back from another page, unless the address
// names a heading: that wins.
const POS = "tt-pos";
const anchors = [...toc.map((t) => t.el), ...document.querySelectorAll("#notebook .cell")];
function savePos() {
  const s = scroller(), top = topOf(s);
  let best = null, bestTop = -Infinity;
  for (const el of anchors) {
    if (!el.getClientRects().length) continue;                 // inside a closed fold
    const y = el.getBoundingClientRect().top;
    if (y <= top + 1 && y > bestTop) { best = el; bestTop = y; }
  }
  const at = s.scrollTop < 1 || !best ? null
    : JSON.stringify({ at: best.id || `cell:${[...document.querySelectorAll("#notebook .cell")].indexOf(best)}`, off: top - bestTop });
  try { if (at) sessionStorage.setItem(POS, at); else sessionStorage.removeItem(POS); } catch {}
}
function restorePos() {
  const el = hashTarget();
  if (el) return jump(el);
  let p = null;
  try { p = JSON.parse(sessionStorage.getItem(POS)); } catch {}
  const m = /^cell:(\d+)$/.exec(p?.at || "");
  const at = p && (m ? document.querySelectorAll("#notebook .cell")[+m[1]] : document.getElementById(p.at));
  if (at) jump(at, p.off);
}
try { history.scrollRestoration = "manual"; } catch {}
let posTimer = 0;
addEventListener("scroll", (e) => {
  if (e.target !== $("notebook") && e.target !== document) return;
  clearTimeout(posTimer);
  posTimer = setTimeout(savePos, 150);
}, { capture: true, passive: true });
addEventListener("pagehide", savePos);
restorePos();
// the browser's own jump to the address's heading can come at the load event, after this one
let interacted = false;
for (const type of ["wheel", "touchstart", "keydown", "mousedown"]) addEventListener(type, () => { interacted = true; }, { capture: true, passive: true, once: true });
addEventListener("load", () => { if (!interacted) restorePos(); }, { once: true });

// Other tabs: an edit saved in another tab reaches this one. A cell this tab has not edited takes it, as an edit
// (saved, and marked to run again); a cell edited here keeps its text, and its state line says so.
addEventListener("storage", (e) => {
  const cell = e.key && cells.find((c) => c.key === e.key);
  if (!cell) return;
  const code = e.newValue ?? cell.original;
  if (code === cell.view.state.doc.toString()) return;
  if (cell.edited) {
    cell.el.querySelector(".state").textContent = "Changed in another tab: this tab keeps its own text (the last one saved is kept on a reload).";
    return;
  }
  syncing = true;
  try { setCode(cell, code); } finally { syncing = false; }
});

// Leaving or reloading while a cell runs loses the run, its output and the replays: ask first (only then).
addEventListener("beforeunload", (e) => {
  if (document.querySelector(".cell.running") || $("run-all").disabled) { e.preventDefault(); e.returnValue = ""; }
});

// Esc stops a run, also from inside an editor (when the editor has no use for it: a menu or a selection to close).
addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !e.defaultPrevented && !$("stop").hidden) $("stop").click();
});

// Below 1000 px the arena panel is pinned to the bottom of the screen. The reader can fold it to one line (the status
// and Stop); on a phone or a short screen it starts folded, and opens when a run starts (unless the reader chose). Scrolling to a
// cell leaves it clear of the panel.
let panelChosen = false;
function foldPanel(on) {
  $("panel").classList.toggle("folded", on);
  $("panel-toggle").textContent = on ? "Show arena" : "Hide arena";
  $("panel-toggle").setAttribute("aria-expanded", String(!on));
}
$("panel-toggle").onclick = () => { panelChosen = true; foldPanel(!$("panel").classList.contains("folded")); };
foldPanel(matchMedia("(max-width: 600px), (max-width: 1000px) and (max-height: 560px)").matches);
new MutationObserver(() => {
  if (!$("stop").hidden && !panelChosen && $("panel").classList.contains("folded")) foldPanel(false);
}).observe($("stop"), { attributes: true, attributeFilter: ["hidden"] });
new ResizeObserver(() => {
  const pinned = getComputedStyle($("panel")).position === "sticky";
  document.documentElement.style.scrollPaddingBottom = pinned ? `${$("panel").offsetHeight}px` : "";
}).observe($("panel"));

// --- run all / run section ------------------------------------------------------------------
// Runs cells in order (each with what it needs), stopping at the first error or at Stop. Run all skips
// "Your turn", which only runs from its own button or cells.
function runBatch(list, button) {
  return exclusive(async () => {
    const label = button.textContent;
    try {
      for (const [i, c] of list.entries()) {
        if (stopped) break;
        if (c.optional && !c.chosen) continue;
        button.textContent = `Running ${i + 1} of ${list.length}…`;
        if (!(await run(c))) break;
      }
    } finally {
      button.textContent = label;
    }
  });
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
const RUN_ALL_DECISIONS = 80;     // what Run all asks of the model: measured 82 decisions and the report (CPU option)
let answered = -1000;
let asking = false;               // a second click while the question is prepared or open asks nothing
$("run-all").onclick = async () => {
  // a double-click asks once: also in Firefox, where the second click arrives after the question has closed
  if (busy || asking || performance.now() - answered < 500) return;
  asking = true;
  try {
    if (!(await runAllConfirmed())) return;
  } finally {
    asking = false;
    answered = performance.now();
  }
  runBatch(cells.filter((c) => !c.el.closest("#diy")), $("run-all"));
};
// midRun: the reader picked the model while Run all runs; the rest of it would use that model
async function runAllConfirmed(midRun = false) {
  const spec = MODELS[$("model").value];
  const name = $("model").value;
  const have = spec?.device === "wasm" && (models.loaded(name) || (await models.stored(name)));
  return !(spec?.device === "wasm" && !confirm(`${midRun ? "The rest of Run all" : "Run all"} asks ${name} for `
    + `${midRun ? "up to" : "about"} ${RUN_ALL_DECISIONS} model calls. At ${spec.secondsPerDecision} seconds `
    + `or more per call on a CPU, that takes ${Math.round((RUN_ALL_DECISIONS * spec.secondsPerDecision) / 60)} minutes or longer`
    + `${have ? "" : `, after a ${spec.size} download the first time`}. ${midRun ? `Go on with ${name}? (Cancel keeps ${named(menuModel)}.)` : "Run all?"}`));
}

function setCode(cell, code, { persist = true } = {}) {
  quiet = !persist;
  cell.view.dispatch({ changes: { from: 0, to: cell.view.state.doc.length, insert: code } });
  quiet = false;
}

$("reset-all").onclick = () => {
  if (!confirm("Put every cell back to its original code? Your edits are lost.")) return;
  for (const c of cells) if (!c.restore) resetCell(c);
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
  // This section's cells all run again, from its "start again" cell, when another section ran since, when one of
  // its defining cells runs a second time, or when one of them did not finish (an error, Stop, an edit while it
  // ran). Such a cell may change what it runs on (the keep-out cell wraps observe), so it never runs twice on top
  // of itself. Episodes and "setup" cells (a seed, a reset) only use what the others define and can repeat.
  const mine = cells.filter((c) => c.scope === cell.scope);
  const restart = cell.scope !== "base" && ((cell.ran && !cell.local && !cell.setup) || mine.some((c) => !c.local && c.tried && !c.ran));
  if (cell.scope !== lastScope || restart) for (const c of mine) c.ran = c.tried = false;
  lastScope = cell.scope;
  // What runs first: this section's unrun cells above this one, and the unrun definitions of Steps 1 to 6. Step 6's
  // episode is not one of them: another section gets execute from its "start again" cell.
  const above = cells.slice(0, cells.indexOf(cell));
  const needed = () => above.filter((c) => !c.ran && !(c.optional && !c.chosen)
    && (c.scope === cell.scope || (c.scope === "base" && !c.local && !c.episode)));
  // A new episode starts from a fresh simulator and the model's seed, as in a fresh script: whether it is the cell
  // that was clicked or one that runs first (Step 6's episode before a cell that prints from it).
  // In Steps 1 to 6 that is the reader's Step 2 and Step 3 cells. A later section takes its simulator, the model's
  // seed and its harness from its "start again" cell, as printed: once an episode has run since that cell, it runs
  // again, with the section's cells above the episode. Re-running the edited Step 2 there instead made the
  // episode depend on the button that ran it.
  const episode = [...needed(), cell].find((c) => c.episode);
  if (episode) {
    const restore = cells.find((c) => c.restore && c.scope === episode.scope);
    const used = restore && (!restore.ran || restore.epoch !== epoch);
    const at = cells.indexOf(episode);
    for (const [i, c] of cells.entries()) {
      if ((episode.scope === "base" && (c.el.dataset.id === "sim" || c.el.dataset.id === "model"))
        || (c.scope === episode.scope && (c.setup || (used && i < at)))) c.ran = c.tried = false;
    }
  }
  const need = needed();
  const state = cell.el.querySelector(".state");
  if (need.length) state.textContent = `running ${need.length} earlier cell${need.length > 1 ? "s" : ""} first…`;
  for (const c of [...need, cell]) {
    if (stopped) {                       // Stop came between two cells: nothing failed, so nothing is opened or scrolled to
      state.textContent = "Stopped before this cell ran.";
      return false;
    }
    if (c === cell) break;
    if (!(await runOne(c))) {
      if (stopped) { state.textContent = "Stopped before this cell ran."; return false; }
      state.textContent = "";
      c.fold?.setAttribute("open", "");
      c.el.scrollIntoView({ behavior: "smooth", block: "center" });
      return false;
    }
  }
  const ran = await runOne(cell);
  if (ran === null) state.textContent = "Stopped before this cell ran.";
  return !!ran;
}

let currentCell = null;
let epoch = 0;             // episodes started so far: a "start again" cell that ran before the last one is used up
// the most specific part of the page (step or subsection) that holds a cell: replays are named after it
function partOf(cell) {
  let best = null;
  for (const t of toc) if (t.cells.includes(cell)) best = t;
  return best?.li.textContent;
}

// true if the cell ran, false if it failed or was stopped, null if Stop came before it started (it is left as it was)
async function runOne(cell) {
  currentCell = cell;
  const out = cell.el.querySelector(".out");
  const state = cell.el.querySelector(".state");
  const was = { text: out.textContent, hidden: out.hidden, error: out.classList.contains("error"), state: state.textContent };
  out.hidden = true;
  out.textContent = "";
  out.classList.remove("error");
  state.textContent = worker ? "running…" : "loading Python (first run only)…";
  cell.el.classList.add("running");
  const before = cell.edits;
  const code = cell.view.state.doc.toString();
  const started = epoch;
  if (cell.episode) epoch++;
  const error = await runPython(code, out, { restore: cell.restore });
  cell.el.classList.remove("running");
  if (error === NOT_STARTED) {
    Object.assign(out, { textContent: was.text, hidden: was.hidden });
    out.classList.toggle("error", was.error);
    state.textContent = was.state;
    return null;
  }
  cell.tried = true;
  cell.epoch = started;
  const edited = cell.edits !== before;  // an edit made this cell stale while it ran: what ran may be out of date
  cell.ran = !error && !edited;
  cell.done = !error && !edited;         // a failed or stopped cell is no longer marked as run in the side navigation
  state.textContent = error ? "" : edited ? "Ran, but its section was edited meanwhile: runs again next time." : ranText(code);
  refreshToc();
  if (error) {
    out.hidden = false;
    out.classList.add("error");
    out.textContent += error;
  }
  return !error;
}

// --- model card ----------------------------------------------------------------------------
// The card's text is about the model in the menu. A model that the reader started and then left for another one
// keeps loading (a download is not thrown away); the card says so after its own text, so that "No download" is
// never shown alone while 1.5 GB arrive.
let cardText = "";
const background = {};       // name -> its latest progress ({ progress, text }), while it loads and is not the model in the menu
const named = (name) => (name === STAND_IN ? "the stand-in" : name);

// The Python worker reads the menu's choice between cells only (it is blocked while a cell runs), so a running cell
// keeps the model it started with. The card says so while the menu names another one.
let workerModel = null;      // what the worker uses for its next cell
let cellModel = null;        // what the cell that runs now uses
let menuModel = null;        // the menu's choice as last taken (Run all's question can turn a choice down)
let waitingFor = null;       // { model, ac }: the model call in progress; ac ends its wait for a load
function cellStarts() { cellModel = workerModel; }
function cellEnds() { cellModel = null; card(); }

function card(text = cardText) {
  cardText = text;
  const menu = $("model").value;
  const others = Object.keys(MODELS).filter((n) => n !== menu && models.busy(n));
  const still = cellModel && cellModel !== menu
    ? ` This cell is still running with ${named(cellModel)}; ${named(menu)} is used from the next cell.` : "";
  $("model-state").textContent = text + still
    + others.map((n) => ` In the background: ${background[n]?.text || `Loading ${n}…`}`).join("");
}

function showProgress(r) {
  $("model-bar").hidden = false;
  $("model-fill").style.width = `${Math.round((r.progress || 0) * 100)}%`;
  $("load").hidden = true;          // also for a load that a cell started: Load would only join it
  $("remove").hidden = true;
  card(r.text);
}
function progress(r, name) {
  background[name] = r;
  if (name !== $("model").value) {               // a model still loading after the reader picked another
    // the other LittleLamb option releases the menu's model when its own build starts: stop saying "is loaded"
    if (/ is loaded on /.test(cardText) && !models.loaded($("model").value)) return showModel();
    return card();
  }
  showProgress(r);
}
// shown at once: the first progress event comes only with the first bytes (or after loading the library)
const starting = (name) => progress({ progress: 0, text: `Starting ${name}…` }, name);

const where = (name) => (MODELS[name].device === "wasm" ? "CPU" : "GPU");
const phone = navigator.userAgentData?.mobile || /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent)
  || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);      // iPads say Macintosh

function modelLoaded(name) {
  delete background[name];
  if (name !== $("model").value) return showModel();     // it may have replaced the menu's model (the other LittleLamb option)
  card(`${name} is loaded on your ${where(name)}.${models.note(name)}`);
  $("model-bar").hidden = true;
  $("load").hidden = true;
  $("remove").hidden = true;
}

// A failed load reports on its own model's card only, and offers the Load button again, and Remove for a stored copy
// (a copied folder that cannot load would otherwise fail the same way for good).
async function loadFailed(name, err) {
  delete background[name];
  if (name !== $("model").value) return card();
  const text = String(err.message || err);
  card(text);
  $("model-bar").hidden = true;
  $("load").hidden = false;
  $("load").disabled = false;
  if (!(await removable(name))) return;
  $("remove").hidden = false;
  if (/^Could not load/.test(text) && !/huggingface|reach|connection|stalled/.test(text)) {   // not a download that failed
    card(`${text} The copy stored in this browser may be damaged: remove it, then load the model again.`);
  }
}
// stored, not loaded, and no load running (the LittleLamb options share their files)
const removable = async (name) => (await models.stored(name)) && $("model").value === name && !models.loaded(name)
  && !Object.keys(MODELS).some((n) => models.busy(n));

// The menu picks the model that the paper's code talks to; its MODEL line stays as printed
function setModel(name) {
  workerModel = name;
  worker?.postMessage({ type: "model", model: name });
}

// first: the page's first card in a browser without WebGPU explains why the CPU option is selected
async function showModel({ first = false } = {}) {
  const name = $("model").value;
  setModel(name);
  $("model-bar").hidden = true;
  $("remove").hidden = true;
  if (name === STAND_IN) {
    $("load").hidden = true;
    card("The stand-in is a few if-statements that answer the way a model might. No download.");
  } else if (models.loaded(name)) {
    modelLoaded(name);
  } else if (models.busy(name)) {
    $("load").hidden = true;
    $("model-bar").hidden = false;
    $("model-fill").style.width = `${Math.round((background[name]?.progress || 0) * 100)}%`;
    card(background[name]?.text || `Loading ${name}…`);      // where it is; its next progress event updates it
  } else {
    $("load").hidden = false;
    $("load").disabled = false;
    $("load").textContent = `Load ${name}`;
    const runs = MODELS[name].phone
      ? `On a phone, the page uses ${name}, a smaller 8-bit copy of the paper's model: the full model needs more memory than a phone has. It may not work as well. `
      : `${name} runs on your ${where(name)}${where(name) === "CPU" ? ", more slowly than on a GPU" : ""}. `;
    const noGpu = `No WebGPU in this browser, so the model runs on your CPU: ${name}, `;
    const standIn = "Or pick the stand-in, a few if-statements that need no download.";
    card(first ? `${noGpu}${MODELS[name].size} the first time. ${standIn}` : runs + `It downloads once (${MODELS[name].size}), then stays cached.`);
    if (await removable(name)) {     // still this card
      card(first ? `${noGpu}stored in this browser. ${standIn}` : runs + "It's stored in this browser.");
      $("remove").hidden = false;
    }
  }
}
$("model").onchange = async () => {
  const name = $("model").value;
  // Run all asked its question about the model it started with: picking the CPU model during it asks again
  if (busy && /^Running/.test($("run-all").textContent) && !(await runAllConfirmed(true))) {
    $("model").value = menuModel;
    return;
  }
  menuModel = name;
  try { localStorage.setItem("tt-model", name); } catch {}       // remembered in this browser
  // A cell that waits for another model to load stops waiting: it ends, and says to run it again. (A cell whose model
  // is loaded finishes with it; the card says so.)
  if (waitingFor && waitingFor.model !== name && !models.loaded(waitingFor.model)) {
    waitingFor.ac.abort(new Error(`You picked ${named(name)} while this cell waited for ${waitingFor.model} to load. `
      + `Run it again to use ${named(name)}. ${waitingFor.model} goes on loading in the background.`));
  }
  showModel();
};

models.setGpuAdvice("Pick LittleLamb on your CPU in the model menu instead: slower, but it doesn't use the GPU.");

async function setupModelCard() {
  if (COLAB_URL) { $("colab").href = COLAB_URL; $("colab").hidden = false; }
  const g = await models.gpuInfo();
  models.setPromptAdvice(`Send the model less of the context (the Context section is about that)${g
    ? ", or pick LittleLamb-0.3B, which runs on the GPU." : ", or open the page in a browser with WebGPU and pick the GPU model."}`);
  for (const name of Object.keys(MODELS)) {
    if (!!MODELS[name].phone !== phone) continue;
    if (g || where(name) === "CPU") $("model").add(new Option(`${name} (${MODELS[name].size}, on your ${where(name)})`, name));
  }
  $("model").add(new Option("Stand-in (no model, runs anywhere)", STAND_IN));
  $("model").value = phone ? "LittleLamb-0.3B-8bit" : g ? "LittleLamb-0.3B" : "LittleLamb-0.3B-CPU";       // the paper's model, where it fits
  const saved = load("tt-model");
  if ([...$("model").options].some((o) => o.value === saved)) $("model").value = saved;
  menuModel = $("model").value;
  if (!g) $("model-card").classList.add("off");
  $("load").onclick = async () => {
    const name = $("model").value;
    $("load").disabled = true;
    starting(name);
    try {
      await models.load(name, (r) => progress(r, name));
      modelLoaded(name);
    } catch (err) {
      loadFailed(name, err);
    }
  };
  const remove = Object.assign(document.createElement("button"), { id: "remove", hidden: true,
    textContent: "Remove from this browser", title: "Delete the stored model files; loading the model downloads them again" });
  $("load").after(remove);
  remove.onclick = async () => {
    const name = $("model").value;
    const shared = MODELS[name].engine === "transformers" && !phone ? " Both LittleLamb options use this copy." : "";
    if (!confirm(`Remove ${name} (${MODELS[name].size}) from this browser?${shared} Loading it again downloads it again.`)) return;
    remove.disabled = true;
    try {
      await models.remove(name);
      await showModel();
    } catch (err) {
      card(`Could not remove ${name}: ${err.message || err}`);
    }
    remove.disabled = false;
  };
  setupFolder(g);
  await showModel({ first: !g && !phone });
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
    // a cancelled picker fires no change event: no files here means an empty folder
    if (!files.length) return card("This folder is empty. Choose the folder that holds the model's files "
      + "(onnx/model.onnx for LittleLamb, mlc-chat-config.json for Qwen3-4B).");
    $("folder").disabled = true;
    try {
      const names = await models.importFolder(files, showProgress);
      const name = names.find((n) => [...$("model").options].some((o) => o.value === n));
      if (name) {
        $("model").value = name;
        menuModel = name;
        await showModel();
      }
      card(name ? `${name} is stored in this browser. Load it to start.`
        : `${names[0]} is stored in this browser, but it needs WebGPU, which this browser doesn't have.`);
    } catch (err) {
      await showModel();        // Load and Remove as they are now (a failed copy leaves nothing behind)
      card(String(err.message || err));
    }
    $("model-bar").hidden = true;
    $("folder").disabled = false;
    $("folder-input").value = "";
  };
}

setupModelCard();

import { Viewer } from "./viewer.js";
import * as models from "./tutorial/models.js";

const $ = (id) => document.getElementById(id);
let ready = false;

// Anything that stops the page from starting shows up here instead of leaving an empty page.
function fail(why) {
  $("fail-why").textContent = why;
  $("fail").hidden = false;
}
addEventListener("error", (e) => { if (!ready) fail(e.message || String(e.error)); });
addEventListener("unhandledrejection", (e) => { if (!ready) fail(String(e.reason?.message || e.reason)); });

function webgl2() {
  try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; }
}
const viewer = webgl2() ? new Viewer($("canvas")) : null;
// Everything runs in this browser: MuJoCo and the methods in a worker (src/mj/worker.js), models on the page.
let worker = null;
let config = null;
let running = false;
let flags = null;            // shared with the worker: [0] stop, [1] interrupt, [2] a cell it sleeps on
let shown = null;            // the robot and scene in the simulator now (from its last scene message)
let reviewTimer = null;

// Model choices beyond the mock: Qwen3-4B on this GPU, OpenRouter with the visitor's own key, and the visitor's
// local Ollama. All of them are called from this page.
const OPENROUTER_PICKS = ["openai/gpt-oss-120b", "deepseek/deepseek-v4.1-flash", "z-ai/glm-5.3",
  "google/gemma-4-31b-it:free", "nvidia/nemotron-3-ultra-550b-a55b:free"];
const PAGE_MODEL = "Qwen3-4B";
models.setGpuAdvice("Pick an OpenRouter or Ollama model instead, or reload the page.");
const modelInfo = new Map();       // select value -> { vision, tools }
let ollamaModels = null;
let gpu = null;

const STATUS = {
  idle: "Ready", thinking: "Thinking", executing: "Moving", subtask: "Subtask",
  done: "Done", error: "Error", review: "Waiting for you",
};

async function init() {
  if (!viewer) return fail("WebGL 2 is not available. Turn on hardware acceleration (graphics acceleration) in the browser's settings.");
  if (typeof WebAssembly !== "object") return fail("WebAssembly is turned off.");
  config = await startWorker();
  ready = true;
  fill($("scene"), config.scenes);
  fillRobots();
  if (shown) showScene(shown);
  gpu = await models.gpuInfo();
  try {
    await models.openrouter.finishSignIn();
  } catch (e) {
    note(String(e.message || e));
  }
  await fillModels();
  $("skills").checked = load("skills") === "1";
  send({ type: "use_skills", value: $("skills").checked });
}

function load(k) { try { return localStorage.getItem(`showcase:${k}`); } catch { return null; } }
function save(k, v) { try { localStorage.setItem(`showcase:${k}`, v); } catch {} }

function note(text) {
  $("model-note").hidden = !text;
  $("model-note").textContent = text || "";
}

async function fillModels(pick) {
  const sel = $("model"), keep = pick || sel.value;
  sel.innerHTML = "";
  modelInfo.clear();
  const group = (label, items) => {
    if (!items.length) return;
    const g = document.createElement("optgroup");
    g.label = label;
    for (const [value, text, info] of items) {
      g.append(new Option(text, value));
      modelInfo.set(value, info);
    }
    sel.append(g);
  };
  group("No model", config.models.filter((m) => m.startsWith("mock")).map((m) => [m, m, { vision: m === "mock-vision" }]));
  if (gpu) group("On this computer's GPU", [[PAGE_MODEL, `${PAGE_MODEL} (2.3 GB download)`, { vision: false, tools: false }]]);
  if (models.openrouter.key()) {
    let info = {};
    try {
      info = await models.openrouter.info();
    } catch {
      note("Couldn't load OpenRouter's model list.");
    }
    const ids = [...OPENROUTER_PICKS.filter((id) => info[id]), ...customIds.filter((id) => !OPENROUTER_PICKS.includes(id))];
    group("OpenRouter", [...ids.map((id) => [`openrouter:${id}`, id.replace(/:free$/, " (free)"), info[id] || { tools: true }]),
      ["openrouter-other", "Other OpenRouter model…", null]]);
  }
  if (ollamaModels) group("Your Ollama", ollamaModels.map(([name, info]) => [`ollama:${name}`, name, info]));
  sel.value = [...sel.options].some((o) => o.value === keep) ? keep : (models.openrouter.key()
    ? `openrouter:${OPENROUTER_PICKS[0]}` : "mock");
  $("or-sign").textContent = models.openrouter.key() ? "Sign out of OpenRouter" : "Sign in with OpenRouter";
}

const customIds = [];
let lastModel = "mock";
$("model").onchange = async () => {
  if ($("model").value !== "openrouter-other") { lastModel = $("model").value; return; }
  const id = prompt("OpenRouter model id (see openrouter.ai/models), e.g. qwen/qwen3.8-flash")?.trim();
  if (id) customIds.push(id);
  await fillModels(id ? `openrouter:${id}` : lastModel);
  lastModel = $("model").value;
};
$("or-sign").onclick = async () => {
  if (!models.openrouter.key()) return models.openrouter.signIn();
  models.openrouter.signOut();
  await fillModels();
};
$("ollama-use").onclick = async () => {
  note("Looking for Ollama on this computer…");
  try {
    const names = await models.ollama.models();
    ollamaModels = await Promise.all(names.map(async (n) => {
      const caps = await models.ollama.capabilities(n);
      return [n, { vision: caps.includes("vision"), tools: caps.includes("tools") }];
    }));
    note(names.length ? `${names.length} models from your Ollama.` : "Ollama is running but has no models. Try: ollama pull qwen3:8b");
    await fillModels(names.length ? `ollama:${names[0]}` : undefined);
  } catch {
    // from an https page the browser may also block localhost until the visitor allows it
    note(`Can't reach Ollama at localhost:11434. Start it with OLLAMA_ORIGINS=${location.origin} ollama serve`
      + (location.protocol === "https:" ? ", and let this site reach apps on your device: allow \u201clocal network access\u201d"
        + " when the browser asks, or in this site's settings (the icon left of the address)." : ""));
  }
};

function fill(sel, items) {
  sel.innerHTML = "";
  for (const it of items) {
    const o = new Option(it.label, it.name);
    o.disabled = !!it.disabled;
    sel.add(o);
  }
}

// each scene lists the robots it supports (the kitchen needs one that can drive)
function fillRobots() {
  const scene = config.scenes.find((s) => s.name === $("scene").value);
  const keep = $("embodiment").value;
  fill($("embodiment"), config.embodiments.filter((e) => scene.embodiments.includes(e.name)));
  if (scene.embodiments.includes(keep)) $("embodiment").value = keep;
}

function startWorker() {
  return new Promise((resolve) => {
    worker = new Worker(new URL("./mj/worker.js", import.meta.url), { type: "module" });
    worker.onerror = (e) => fail(`The simulator didn't load: ${e.message || "the worker failed"}.`);
    // shared memory lets the stop button reach running model code, and lets the worker pace motion in real time
    const sab = self.crossOriginIsolated ? new SharedArrayBuffer(12) : null;
    flags = sab && new Int32Array(sab);
    worker.onmessage = ({ data: m }) => {
      if (m.type === "config") resolve(m.config);
      else if (m.type === "llm") answerModel(m);
      else handle(m);
    };
    worker.postMessage({ type: "init", flags: sab, embodiment: load("robot"), scene: load("scene") });
  });
}

async function answerModel(m) {
  let text = null, error = null;
  try {
    text = await models.chat(JSON.parse(m.body), (p) => setStatus("thinking", p.text));
  } catch (e) {
    error = String(e.message || e);
  }
  worker.postMessage({ type: "llm_reply", id: m.id, text, error });
}

function send(msg) {
  worker?.postMessage(msg);
}

function handle(m) {
  switch (m.type) {
    case "scene": viewer.load(m); $("relations").innerHTML = ""; showScene(m); break;   // old relations: old scene
    case "frame": viewer.frame(m.poses); break;
    case "status": if ((!ready || m.startup) && m.state === "error") fail(m.detail || "The simulator didn't start."); setStatus(m.state, m.detail); break;
    case "log": log(m.role, m.text, m.image); break;
    case "episode": $("log").innerHTML = ""; $("plan").hidden = true; streams.clear(); stick = true; $("latest").hidden = true; break;
    case "stream_start": streamStart(m.id); break;
    case "stream": streamDelta(m.id, m.kind, m.delta); break;
    case "stream_end": streamEnd(m.id, m.text); break;
    case "plan": showPlan(m.items); break;
    case "checks": showChecks(m.items, m.confidence); break;
    case "relations": showRelations(m.items); break;
    case "highlight": viewer.highlight(m.objects); break;
    case "target": viewer.target(m.pos); break;
    case "ghost_start": viewer.ghostStart(); break;
    case "ghost": viewer.ghostFrame(m.poses); break;
    case "ghost_end": viewer.ghostEnd(); break;
    case "agent":
      if (m.event === "subtask") divider(m.text);
      if (m.event === "rollback") { toast("Rolled back"); log("system", `Rolled back to the start of ${m.text}`); }
      break;
    case "review": showReview(m.subject, m.timeout_s); break;
    case "ask": showReview(m.question, null); break;
    case "review_end": hideReview(); break;
    case "tools": showTools(m); break;
  }
}

function setStatus(state, detail = "") {
  running = !["idle", "done", "error"].includes(state);
  $("interrupt").hidden = !running;
  if (!running) lockScene(false);
  // a switch that failed (a robot file didn't download) leaves the old robot: show that one
  if (state === "error" && shown) showScene(shown);
  $("status").textContent = (STATUS[state] || state) + (detail ? `: ${detail}` : "");
}

// The menus show what the simulator has loaded. They are locked while a task runs: the session refuses a switch
// then, and the menu would show one robot while another one runs.
function showScene(m) {
  shown = m;
  save("robot", m.embodiment);          // the next visit starts with it (only once it has loaded)
  save("scene", m.scene);
  if (!config || [...$("scene").options].every((o) => o.value !== m.scene)) return;
  $("scene").value = m.scene;
  fillRobots();
  $("embodiment").value = m.embodiment;
}
function lockScene(on) {
  $("scene").disabled = $("embodiment").disabled = on;
}

function log(role, text, image) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = image ? text : role;
  div.append(who);
  if (image) {
    const img = new Image();
    img.src = image;
    div.append(img);
  } else {
    const body = document.createElement("div");
    body.className = "body";
    body.textContent = text;
    div.append(body);
    clamp(div, body);
  }
  appendToLog(div);
}

// long code, output and replies fold to a few lines; click to see all
const CLAMP_LINES = 12;
function clamp(div, body) {
  const lines = body.textContent.split("\n").length;
  if (lines <= CLAMP_LINES + 2 && body.textContent.length < 1200) return;
  div.classList.add("clamped");
  const more = document.createElement("button");
  more.className = "more";
  more.textContent = `show all (${lines} lines)`;
  more.onclick = () => {
    const open = div.classList.toggle("clamped");
    more.textContent = open ? `show all (${lines} lines)` : "show less";
  };
  div.append(more);
}

// live model output: thinking folds away, text shows as it streams
const streams = new Map();
function streamStart(id) {
  const div = document.createElement("div");
  div.className = "msg llm live";
  div.innerHTML = '<span class="who">model</span><details class="thinking" hidden><summary>thinking</summary><div></div></details><div class="text body"></div>';
  // the thinking box follows its text until the reader scrolls up inside it
  const think = div.querySelector(".thinking div");
  think.addEventListener("scroll", () => { think.dataset.follow = think.scrollHeight - think.scrollTop - think.clientHeight < 24 ? "1" : "0"; });
  appendToLog(div);
  streams.set(id, div);
}
function streamDelta(id, kind, delta) {
  const div = streams.get(id);
  if (!div) return;
  if (kind === "thinking") {
    const d = div.querySelector(".thinking");
    d.hidden = false;
    if (!d.dataset.touched) d.open = true;
    const box = d.querySelector("div");
    box.textContent += delta;
    if (box.dataset.follow !== "0") box.scrollTop = box.scrollHeight;
  } else {
    const d = div.querySelector(".thinking");
    if (!d.dataset.touched) d.open = false;
    div.querySelector(".text").textContent += delta;
  }
  keepScrolled();
}
function streamEnd(id, text) {
  const div = streams.get(id);
  if (!div) return;
  div.classList.remove("live");
  const t = div.querySelector(".text");
  if (!t.textContent && text) t.textContent = text;   // non-streaming models
  if (!t.textContent && div.querySelector(".thinking").hidden) { div.remove(); return; }
  const d = div.querySelector(".thinking");
  if (!d.dataset.touched) d.open = false;
  clamp(div, t);
  keepScrolled();
}
document.addEventListener("toggle", (e) => { if (e.target.classList?.contains("thinking")) e.target.dataset.touched = 1; }, true);

function showPlan(items) {
  const ol = $("plan");
  ol.innerHTML = "";
  for (const it of items) {
    const li = document.createElement("li");
    li.textContent = it.text;
    li.className = it.status;
    ol.append(li);
  }
  ol.hidden = !items.length;
}

function showChecks(items, confidence) {
  const div = document.createElement("div");
  div.className = "msg checks";
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = confidence != null ? `predicted (confidence ${confidence})` : "predicted";
  div.append(who);
  for (const it of items) {
    const chip = document.createElement("span");
    chip.className = `chip ${it.ok ? "ok" : "bad"}`;
    chip.textContent = `${it.ok ? "met" : "not met"}: ${it.rel}`;
    div.append(chip);
  }
  appendToLog(div);
}

function showRelations(items) {
  const box = $("relations");
  box.innerHTML = "";
  for (const r of items) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = r;
    box.append(chip);
  }
}

function divider(text) {
  const div = document.createElement("div");
  div.className = "divider";
  div.textContent = text;
  appendToLog(div);
}

let toastTimer = null;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 1800);
}

// the log follows new output until the reader scrolls up; then "Latest" brings them back
let stick = true;
$("log").addEventListener("scroll", () => {
  const box = $("log");
  stick = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  if (stick) $("latest").hidden = true;
});
$("latest").onclick = () => { stick = true; keepScrolled(); $("latest").hidden = true; };
// the review box, plan and memory edits change the log's height; stay pinned through that
new ResizeObserver(() => { if (stick) $("log").scrollTop = $("log").scrollHeight; }).observe($("log"));
function appendToLog(el) {
  $("log").append(el);
  keepScrolled();
}
function keepScrolled() {
  const box = $("log");
  if (stick) box.scrollTop = box.scrollHeight;
  else $("latest").hidden = false;
}

function showReview(text, timeout) {
  $("review").hidden = false;
  $("review-text").textContent = text;
  $("correction").value = "";
  $("correction").focus();
  const bar = $("review-bar").firstElementChild;
  clearInterval(reviewTimer);
  bar.style.width = "100%";
  $("review-bar").hidden = !timeout;
  if (timeout) {
    const t0 = performance.now();
    reviewTimer = setInterval(() => {
      const left = 1 - (performance.now() - t0) / (timeout * 1000);
      bar.style.width = `${Math.max(left, 0) * 100}%`;
    }, 50);
  }
  setStatus("review");
}

function hideReview() {
  clearInterval(reviewTimer);
  $("review").hidden = true;
}

// --- the harness panel: what the model reads (tools), the robot API its code calls, and the saved skills ---
let harness = { tools: [], skills: [] };

function showTools(m) {
  const grew = (m.skills || []).length > harness.skills.length;
  harness = m;
  $("n-tools").textContent = m.tools.length;
  $("n-skills").textContent = m.skills.length;
  const tools = $("pane-tools");
  tools.replaceChildren(...m.tools.map((t) => {
    const params = Object.entries(t.parameters?.properties || {});
    const d = document.createElement("details");
    d.className = "tool" + (m.skills.some((k) => k.name === t.name) ? " skill" : "");
    d.innerHTML = '<summary><code class="sig"></code></summary><p class="desc"></p><ul class="args"></ul>';
    d.querySelector(".sig").textContent = `${t.name}(${params.map(([n]) => n).join(", ")})`;
    d.querySelector(".desc").textContent = t.description;
    d.querySelector(".args").replaceChildren(...params.map(([n, p]) => Object.assign(document.createElement("li"),
      { textContent: `${n} (${p.type})${p.description ? ": " + p.description : ""}` })));
    return d;
  }));
  showApi(m.api || "");
  const skills = $("pane-skills");
  if (!m.skills.length) {
    skills.innerHTML = `<p class="empty">${m.use_skills ? "No skills yet. The model saves code that worked as a skill, and it becomes a tool."
      : "Saving skills is off. Turn on \u201cSave skills\u201d to let the model save code as new tools."}</p>`;
  } else {
    skills.replaceChildren(...m.skills.map((k) => {
      const d = document.createElement("div");
      d.className = "skill";
      d.innerHTML = '<div class="meta"><code></code><button class="del" type="button" title="Delete this skill">&times;</button></div><p></p><details><summary>code</summary><pre></pre></details>';
      d.querySelector("code").textContent = k.name;
      d.querySelector("p").textContent = k.description;
      d.querySelector("pre").textContent = k.code;
      d.querySelector(".del").onclick = () => send({ type: "skill_delete", name: k.name });
      return d;
    }), Object.assign(document.createElement("button"), { type: "button", className: "forget", textContent: "Delete all skills",
      onclick: () => { if (confirm("Delete every saved skill?")) send({ type: "forget" }); } }));
  }
  if (grew) { tab("skills"); toast("Skill saved"); }
}

// The robot API text, one entry per function, like the tools
function showApi(text) {
  const out = [];
  let cur = null;
  for (const line of text.replace(/`/g, "").split("\n")) {
    const m = line.match(/^- (robot\.\w+\([^)]*\))\s*(?:->|:)?\s*(.*)$/);
    if (m) {
      cur = document.createElement("details");
      cur.className = "tool";
      cur.innerHTML = '<summary><code class="sig"></code></summary><p class="desc"></p>';
      cur.querySelector(".sig").textContent = m[1].replace(/^robot\./, "");
      cur.querySelector(".desc").textContent = m[2];
      out.push(cur);
    } else if (/^\s/.test(line) && cur) {
      cur.querySelector(".desc").textContent += " " + line.trim();
    } else if (line.trim()) {
      cur = null;
      out.push(Object.assign(document.createElement("p"), { className: "api-note", textContent: line.trim() }));
    }
  }
  $("pane-api").replaceChildren(...out);
}

function tab(name) {
  for (const b of document.querySelectorAll("#harness .tabs button")) b.classList.toggle("on", b.dataset.tab === name);
  for (const p of ["tools", "api", "skills"]) $(`pane-${p}`).hidden = p !== name;
  $("harness").classList.remove("collapsed");
}
for (const b of document.querySelectorAll("#harness .tabs button")) b.onclick = () => tab(b.dataset.tab);
// on a phone the open panel would cover most of the scene
if (matchMedia("(max-width: 800px)").matches) $("harness").classList.add("collapsed");
$("harness-toggle").onclick = () => $("harness").classList.toggle("collapsed");
$("skills").onchange = () => { save("skills", $("skills").checked ? "1" : "0"); send({ type: "use_skills", value: $("skills").checked }); };

$("scene").onchange = () => {
  fillRobots();
  send({ type: "reset", embodiment: $("embodiment").value, scene: $("scene").value });
};
$("embodiment").onchange = () => send({ type: "reset", embodiment: $("embodiment").value, scene: $("scene").value });
$("task-form").onsubmit = (e) => {
  e.preventDefault();
  const task = $("task").value.trim() || $("task").placeholder;
  const model = $("model").value, info = modelInfo.get(model) || {};
  lockScene(true);
  send({ type: "start", model, skills: $("skills").checked, vision: !!info.vision, task });
};
// The worker is busy while the robot moves and reads messages only after the motion: write the flag it checks
// every few physics steps. Without shared memory the message is all there is.
function interrupt() {
  if (flags) Atomics.store(flags, 1, 1);
  else send({ type: "interrupt" });
}
$("interrupt").onclick = interrupt;
$("review-form").onsubmit = (e) => {
  e.preventDefault();
  const text = $("correction").value.trim();
  send(text ? { type: "say", text } : { type: "approve" });
  hideReview();
};
$("say-form").onsubmit = (e) => {
  e.preventDefault();
  const text = $("say").value.trim();
  if (text) send({ type: "say", text });
  // while idle the session keeps it for the next task (and shows it then); say so now
  if (text && !running) log("system", `Kept for the next task: ${text}`);
  $("say").value = "";
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && running) interrupt();
});

init();

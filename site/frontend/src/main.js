import { Viewer } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const viewer = new Viewer($("canvas"));
let ws = null;
let config = null;
let running = false;
let reviewTimer = null;

const STATUS = {
  idle: "Ready", thinking: "Thinking", executing: "Moving", subtask: "Subtask",
  done: "Done", error: "Error", review: "Waiting for you",
};

async function init() {
  config = await (await fetch("/api/config")).json();
  fill($("scene"), config.scenes);
  fillRobots();
  fill($("policy"), config.policies.map((p) => ({ ...p, label: p.planned ? `${p.label} (soon)` : p.label, disabled: p.planned })));
  fill($("model"), config.models.map((m) => ({ name: m, label: m })));
  showBlurb();
  connect();
}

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

function showBlurb() {
  const p = config.policies.find((x) => x.name === $("policy").value);
  $("blurb").textContent = p ? p.blurb : "";
  const notes = p?.differs || [];
  $("differs").hidden = !notes.length;
  $("differs").querySelector("ul").replaceChildren(...notes.map((t) => Object.assign(document.createElement("li"), { textContent: t })));
  $("model").disabled = p && !p.uses_llm;
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const q = new URLSearchParams({ embodiment: $("embodiment").value, scene: $("scene").value });
  ws = new WebSocket(`${proto}://${location.host}/ws?${q}`);
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => setStatus("error", "Disconnected. Reload to reconnect.");
}

function send(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

function handle(m) {
  switch (m.type) {
    case "scene": $("queue").hidden = true; viewer.load(m); break;
    case "frame": viewer.frame(m.poses); break;
    case "queue": $("queue").hidden = false; $("queue").textContent = `In line: ${m.position}`; break;
    case "status": setStatus(m.state, m.detail); break;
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
    case "memory": showMemory(m.entries || []); break;
    case "memory_used": flashMemory(m.ids); break;
  }
}

function setStatus(state, detail = "") {
  running = !["idle", "done", "error"].includes(state);
  $("interrupt").hidden = !running;
  $("status").textContent = (STATUS[state] || state) + (detail ? `: ${detail}` : "");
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

// --- memory panel: see, filter, edit, delete and add what the robot remembers ----------------------
const KIND = { note: "your note", feedback: "correction", lesson: "lesson", skill: "skill", constraint: "constraint" };
let memEntries = [];

function showMemory(entries) {
  const grew = entries.length > memEntries.length;
  memEntries = entries;
  $("mem-count").textContent = entries.length;
  renderMemory();
  if (grew) $("mem").classList.remove("collapsed");
}

function renderMemory() {
  const q = $("mem-filter").value.trim().toLowerCase();
  const list = $("mem-list");
  list.innerHTML = "";
  const shown = memEntries.filter((e) => !q || `${e.kind} ${e.key} ${e.value}`.toLowerCase().includes(q));
  if (!shown.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = memEntries.length ? "Nothing matches." : "Nothing yet. Corrections and saved skills show up here.";
    list.append(li);
  }
  for (const e of shown) {
    const li = document.createElement("li");
    li.dataset.id = e.id;
    li.className = `kind-${e.kind}`;
    li.innerHTML = '<div class="meta"><span class="kind"></span><span class="key"></span><button class="del" title="Forget this">×</button></div><div class="value" title="Click to edit"></div>';
    li.querySelector(".kind").textContent = KIND[e.kind] || e.kind;
    li.querySelector(".key").textContent = e.key && e.key !== "GENERAL" ? e.key : "";
    const value = li.querySelector(".value");
    value.textContent = e.value;
    // notes, corrections, lessons and constraints are text; skill files and DROC skills are code (delete only)
    const editable = e.id.startsWith("sb:") || e.id.startsWith("droc:");
    value.contentEditable = editable ? "plaintext-only" : "false";
    value.title = editable ? "Click to edit" : "";
    value.onkeydown = (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); value.blur(); }
      if (ev.key === "Escape") { value.textContent = e.value; value.blur(); }
    };
    value.onblur = () => {
      const text = value.textContent.trim();
      if (text && text !== e.value) send({ type: "memory_edit", id: e.id, text });
      else value.textContent = e.value;
    };
    li.querySelector(".del").onclick = () => send({ type: "memory_delete", id: e.id });
    if (e.code) {
      const d = document.createElement("details");
      d.innerHTML = "<summary>code</summary><pre></pre>";
      d.querySelector("pre").textContent = e.code;
      li.append(d);
    }
    list.append(li);
  }
}

function flashMemory(ids) {
  for (const id of ids || []) {
    const li = $("mem-list").querySelector(`[data-id="${CSS.escape(id)}"]`);
    if (!li) continue;
    li.classList.remove("used");
    void li.offsetWidth;              // restart the animation
    li.classList.add("used");
    li.scrollIntoView({ block: "nearest" });
  }
  if (ids?.length) toast(`Using ${ids.length} memor${ids.length === 1 ? "y" : "ies"}`);
}

$("mem-filter").oninput = renderMemory;
$("mem-toggle").onclick = () => $("mem").classList.toggle("collapsed");
$("mem-add").onsubmit = (e) => {
  e.preventDefault();
  const text = $("mem-text").value.trim();
  if (text) send({ type: "memory_add", text });
  $("mem-text").value = "";
};

$("policy").onchange = showBlurb;
$("scene").onchange = () => {
  fillRobots();
  send({ type: "reset", embodiment: $("embodiment").value, scene: $("scene").value });
};
$("embodiment").onchange = () => send({ type: "reset", embodiment: $("embodiment").value, scene: $("scene").value });
$("task-form").onsubmit = (e) => {
  e.preventDefault();
  const task = $("task").value.trim() || $("task").placeholder;
  send({ type: "start", policy: $("policy").value, model: $("model").value, task });
};
$("interrupt").onclick = () => send({ type: "interrupt" });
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
  $("say").value = "";
};
$("forget").onclick = () => { if (memEntries.length && confirm("Forget everything the robot has learned?")) send({ type: "forget" }); };
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && running) send({ type: "interrupt" });
});

init();

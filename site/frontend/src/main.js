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
    case "episode": $("log").innerHTML = ""; $("plan").hidden = true; streams.clear(); break;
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
    case "memory": showMemory(m.skillbook); break;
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
  } else div.append(document.createTextNode(text));
  appendToLog(div);
}

// live model output: thinking folds away, text shows as it streams
const streams = new Map();
function streamStart(id) {
  const div = document.createElement("div");
  div.className = "msg llm live";
  div.innerHTML = '<span class="who">model</span><details class="thinking" hidden><summary>thinking</summary><div></div></details><div class="text"></div>';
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
    d.querySelector("div").textContent += delta;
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
  if (!t.textContent && div.querySelector(".thinking").hidden) div.remove();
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

function appendToLog(el) {
  const box = $("log");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  box.append(el);
  if (atBottom) box.scrollTop = box.scrollHeight;
}
function keepScrolled() {
  const box = $("log");
  if (box.scrollHeight - box.scrollTop - box.clientHeight < 120) box.scrollTop = box.scrollHeight;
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

function showMemory(book) {
  $("memory").innerHTML = "";
  for (const e of book) {
    const li = document.createElement("li");
    li.textContent = e.value;
    $("memory").append(li);
  }
  if (book.length) $("memory-box").open = true;
}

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
$("forget").onclick = () => send({ type: "forget" });
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && running) send({ type: "interrupt" });
});

init();

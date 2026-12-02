// Browser checks of the tutorial page's model card: changing the model while cells run, loading, failing, and the
// reader's own copy. Driven through the page's own controls, a fresh browser context per check. About 6 minutes.
// No model weights are downloaded: huggingface.co is blocked, never answers, or is answered by this script, and
// where a loaded LittleLamb is needed, its worker (tjs_worker.js) is replaced by a fake one that answers from this
// script (progress as from the cache, replies, and the CPU build's "std::bad_alloc").
//
//   cd site/frontend/tests && npm i --no-save playwright && npx playwright install chromium
//   node tutorial/check_models.mjs <page URL> [chromium]
//
// PLAYWRIGHT_FROM=<dir>/ loads playwright from another folder; ONLY=4,5 runs those checks alone. Check 7 writes a 1.5 GB (sparse) folder and a browser
// profile under the system's temp folder, both deleted after.
import { createRequire } from "node:module";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url);
const pw = require("playwright");

const URL_ = process.argv[2], BROWSER = process.argv[3] || "chromium";
if (!URL_) { console.error("usage: node check_models.mjs <page URL> [chromium]"); process.exit(2); }
const HF = /huggingface\.co|hf\.co/;
const CPU = "LittleLamb-0.3B-CPU", TOTAL = 1504918912;
const CORS = { "access-control-allow-origin": "*", "access-control-expose-headers": "content-range, content-length",
  "cross-origin-resource-policy": "cross-origin" };
const results = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// In the page: the editors (as in check_page.mjs), and a count of the model workers started and the model calls made
const INIT = () => {
  self.editorOf = (cell) => cell.querySelector(".cm-content").cmTile.view;
  self.__tjs = 0; self.__llm = [];
  const W = self.Worker;
  self.Worker = class extends W {
    constructor(u, o) {
      super(u, o);
      if (/tjs_worker/.test(String(u))) self.__tjs++;
      if (/\/worker[.-]|\/worker\.js/.test(String(u))) {
        this.addEventListener("message", (e) => { try { const m = JSON.parse(e.data); if (m.type === "llm") self.__llm.push(JSON.parse(m.body).model); } catch {} });
      }
    }
  };
};
const GPU = () => {        // a WebGPU adapter for the page (not its workers): enough to offer and start Qwen3-4B
  const adapter = { features: new Set(["shader-f16"]), info: { description: "stub" }, limits: {}, requestDevice: async () => { throw new Error("stub"); } };
  Object.defineProperty(Navigator.prototype, "gpu", { configurable: true, get: () => ({ requestAdapter: async () => adapter, getPreferredCanvasFormat: () => "bgra8unorm" }) });
};
// A fake LittleLamb worker. mode "fail": every call runs out of memory (a prompt too long for the CPU build);
// "grow": the third call of each loaded copy does (memory that grew over calls); otherwise replies.
const fakeWorker = (mode) => `
let calls = 0;
const post = (m) => postMessage(m);
const step = () => new Promise((r) => setTimeout(r, 15));
self.onmessage = async ({ data: m }) => {
  if (m.type === "load") {
    post({ type: "cached" });
    for (const f of ["config.json", "tokenizer.json"]) {
      for (let i = 1; i <= 4; i++) { post({ type: "progress", p: { status: "progress", file: f, loaded: i * 250, total: 1000 } }); await step(); }
      post({ type: "progress", p: { status: "done", file: f } });
    }
    for (let i = 1; i <= 20; i++) { post({ type: "progress", p: { status: "progress", file: "onnx/model.onnx", loaded: i * ${TOTAL / 20}, total: ${TOTAL} } }); await step(); }
    post({ type: "progress", p: { status: "done", file: "onnx/model.onnx" } });
    post({ type: "loaded" });
  } else if (m.type === "generate") {
    calls++;
    if (${JSON.stringify(mode)} === "fail" || (${JSON.stringify(mode)} === "grow" && calls === 3)) {
      post({ type: "error", id: m.id, error: "failed to call OrtRun(). ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc", tokens: 4321 });
    } else {
      post({ type: "reply", id: m.id, text: '<tool_call>\\n{"name": "rotate_block", "arguments": {"deg": 5}}\\n</tool_call>' });
    }
  }
};`;

async function fresh({ model = "stand-in", dialogs = "accept", hf = (r) => r.abort(), gpu = false, worker = null, profile = null } = {}) {
  let browser = null, context;
  if (profile) context = await pw[BROWSER].launchPersistentContext(profile, { headless: true, viewport: { width: 1400, height: 900 } });
  else context = await (browser = await pw[BROWSER].launch({ headless: true })).newContext({ viewport: { width: 1400, height: 900 } });
  await context.addInitScript(INIT);
  if (gpu) await context.addInitScript(GPU);
  await context.route(HF, hf);
  // the page's own response, for its headers (a cross-origin isolated page starts only workers that carry COEP)
  if (worker) await context.route(/tjs_worker[^/]*\.js/, async (r) => r.fulfill({ response: await r.fetch(), body: fakeWorker(worker) }));
  const page = context.pages()[0] || await context.newPage();
  page.dialogs = [];
  page.dialogMode = dialogs;
  page.on("dialog", async (d) => { page.dialogs.push(d.message()); try { await (page.dialogMode === "accept" ? d.accept() : d.dismiss()); } catch {} });
  await page.goto(URL_, { waitUntil: "load" });
  await page.waitForFunction(() => self.crossOriginIsolated && document.querySelectorAll(".cell .run").length > 20
    && document.getElementById("model").options.length > 1 && !/Checking/.test(document.getElementById("model-state").textContent), null, { timeout: 30_000 });
  if (model) await page.selectOption("#model", model);
  await sleep(300);
  page.step6 = await page.evaluate(() => [...document.querySelectorAll(".cell")].findIndex((el) => el.dataset.id === "execute"));
  page.close_ = async () => { await context.close().catch(() => {}); await browser?.close().catch(() => {}); };
  return page;
}
const snap = (page) => page.evaluate(() => {
  const $ = (id) => document.getElementById(id);
  return { menu: $("model").value, card: $("model-state").textContent, load: !$("load").hidden && !$("load").disabled,
    bar: !$("model-bar").hidden, py: $("pystatus").textContent, remove: !!$("remove") && !$("remove").hidden,
    tjs: self.__tjs, llm: self.__llm.slice() };
});
const cell = (page, i) => page.evaluate((i) => {
  const el = document.querySelectorAll(".cell")[i];
  return { running: el.classList.contains("running"), out: el.querySelector(".out").hidden ? null : el.querySelector(".out").textContent,
    error: el.querySelector(".out").classList.contains("error") };
}, i);
const click = (page, sel) => page.evaluate((sel) => document.querySelector(sel).click(), sel);
const run = (page, i) => page.evaluate((i) => document.querySelectorAll(".cell")[i].querySelector(".run").click(), i);
const until = (page, f, arg, timeout = 60_000) => page.waitForFunction(f, arg, { timeout, polling: 50 });
async function idle(page, timeout = 180_000) {
  const t0 = Date.now();
  let since = null;
  while (Date.now() - t0 < timeout) {
    const ok = await page.evaluate(() => !document.querySelector(".cell.running") && document.getElementById("stop").hidden
      && !/running|thinking|loading/i.test(document.getElementById("pystatus").textContent) && !document.getElementById("run-all").disabled);
    if (ok) { since ??= Date.now(); if (Date.now() - since > 600) return; } else since = null;
    await sleep(100);
  }
  throw new Error("the page did not become idle");
}
const episodeRunning = (page) => until(page, (i) => document.querySelectorAll(".cell")[i].classList.contains("running")
  && +document.getElementById("k").textContent >= 2, page.step6, 180_000);
const cacheKeys = (page) => page.evaluate(async () => (await (await caches.open("transformers-cache")).keys()).map((r) => r.url));
function folder(dir) {           // a LittleLamb folder of the pinned size: zeros, so it copies but cannot load
  const f = path.join(dir, "littlelamb");
  fs.mkdirSync(path.join(f, "onnx"), { recursive: true });
  fs.closeSync(fs.openSync(path.join(f, "onnx", "model.onnx"), "w"));
  fs.truncateSync(path.join(f, "onnx", "model.onnx"), TOTAL);
  for (const n of ["config.json", "tokenizer.json", "tokenizer_config.json"]) fs.writeFileSync(path.join(f, n), "{}");
  return f;
}

const ONLY = process.env.ONLY?.split(",").map(Number);      // ONLY=4,5: run these checks alone
async function check(n, title, f) {
  if (ONLY && !ONLY.includes(n)) return;
  let page = null;
  const own = async (opts) => (page = await fresh(opts));
  try {
    const problem = await f(own);
    results.push([n, title, !problem, problem || ""]);
  } catch (e) {
    results.push([n, title, false, "the check itself failed: " + String(e.message || e).split("\n")[0]]);
  } finally {
    await page?.close_?.().catch(() => {});
  }
  const r = results.at(-1);
  console.log(`${r[2] ? "PASS" : "FAIL"}  ${String(n).padStart(2)}  ${title}${r[2] ? "" : "\n          " + r[3]}`);
}

await check(1, "A model picked while an episode runs: the card says the cell keeps its model, the replay names it", async (fresh) => {
  const page = await fresh();
  await run(page, page.step6);
  await episodeRunning(page);
  await page.selectOption("#model", CPU);
  const during = await snap(page);
  if (!/This cell is still running with the stand-in; LittleLamb-0\.3B-CPU is used from the next cell/.test(during.card)) return `card while the cell runs: "${during.card}"`;
  await idle(page);
  const after = await snap(page);
  if (/still running/.test(after.card)) return `the note stays after the cell ended: "${after.card}"`;
  if (after.llm.length) return `the episode called ${after.llm[0]} after the switch`;
  const title = await page.evaluate(() => document.querySelector("#episodes button")?.title || "");
  if (!/run with the stand-in/.test(title)) return `replay button title: "${title}"`;
});

await check(2, "A cell waiting for a model to load stops waiting when another model is picked", async (fresh) => {
  const page = await fresh({ model: CPU, hf: () => {} });          // huggingface.co never answers: the load waits
  await run(page, page.step6);
  await until(page, () => /loading LittleLamb/.test(document.getElementById("pystatus").textContent));
  await page.selectOption("#model", "stand-in");
  await until(page, (i) => !document.querySelectorAll(".cell")[i].classList.contains("running"), page.step6, 10_000)
    .catch(() => {});
  const c = await cell(page, page.step6), s = await snap(page);
  if (c.running) return `the cell still waits 10 s after the switch (python: "${s.py}")`;
  if (!/Run it again to use the stand-in/.test(c.out || "")) return `the cell ended with "${c.out}"`;
  if (!/In the background: /.test(s.card)) return `the card does not say the CPU model goes on loading: "${s.card}"`;
  await run(page, page.step6);
  await idle(page);
  const again = await cell(page, page.step6);
  if (again.error || !/Goal coverage/.test(again.out || "")) return `run again on the stand-in: "${again.out}"`;
});

await check(3, "Picking the CPU model during Run all asks Run all's question; Cancel keeps the model it ran with", async (fresh) => {
  const page = await fresh({ dialogs: "dismiss" });
  await click(page, "#run-all");
  await episodeRunning(page);
  await page.selectOption("#model", CPU);
  await sleep(500);
  if (page.dialogs.length !== 1 || !/The rest of Run all asks LittleLamb-0\.3B-CPU/.test(page.dialogs[0])) return `dialogs: ${JSON.stringify(page.dialogs)}`;
  if ((await snap(page)).menu !== "stand-in") return "Cancel did not put the stand-in back in the menu";
  await idle(page, 300_000);
  const s = await snap(page);
  if (s.llm.length) return `Run all called ${s.llm[0]}`;
  const bad = await page.evaluate(() => [...document.querySelectorAll(".cell .out.error")].map((o) => o.textContent.slice(-120)));
  if (bad.length) return `a cell failed: ${bad[0]}`;
});

await check(4, "A prompt the CPU build cannot hold: one clear failure, the card ends failed with Load, no rebuilds", async (fresh) => {
  const page = await fresh({ model: CPU, worker: "fail" });
  const texts = [];
  await page.exposeFunction("__seen", (t) => texts.push(t));
  await page.evaluate(() => new MutationObserver(() => __seen(document.getElementById("model-state").textContent))
    .observe(document.getElementById("model-state"), { childList: true, characterData: true, subtree: true }));
  await click(page, "#load");
  await until(page, () => / is loaded on your CPU/.test(document.getElementById("model-state").textContent));
  // the bar never goes back while the model is read from the cache
  const pcts = texts.map((t) => /from this browser: (\d+)%/.exec(t)?.[1]).filter(Boolean).map(Number);
  if (pcts.some((p, i) => i && p < pcts[i - 1])) return `progress went back: ${pcts.join(" ")}`;
  await run(page, page.step6);
  await idle(page);
  const c = await cell(page, page.step6), s = await snap(page);
  if (!/too long for LittleLamb-0\.3B-CPU/.test(c.out || "") || /Reload the page/.test(c.out)) return `the cell ended with "${(c.out || "").slice(-200)}"`;
  if (!/too long/.test(s.card) || !s.load || s.bar) return `card: "${s.card}" load=${s.load} bar=${s.bar}`;
  await run(page, page.step6);                  // the same prompt again: refused at once, the model is not built for it
  await idle(page);
  const s2 = await snap(page);
  if (s2.tjs !== 1) return `the model was built ${s2.tjs} times`;
  if (!/too long/.test((await cell(page, page.step6)).out || "")) return "the second run did not give the same message";
});

await check(5, "Memory that grew over calls: the model is built again and the episode goes on", async (fresh) => {
  const page = await fresh({ model: CPU, worker: "grow" });
  await click(page, "#load");
  await until(page, () => / is loaded on your CPU/.test(document.getElementById("model-state").textContent));
  await run(page, page.step6);
  await idle(page);
  const c = await cell(page, page.step6), s = await snap(page);
  if (c.error) return `the episode failed: "${(c.out || "").slice(-200)}"`;
  if (s.tjs < 2) return "the model was never built again";
  if (!/ is loaded on your CPU/.test(s.card)) return `card after the episode: "${s.card}"`;
});

await check(6, "Qwen3-4B with huggingface.co answering 503: retried, and said in plain words (stubbed GPU)", async (fresh) => {
  let n = 0;
  const page = await fresh({ model: "Qwen3-4B", gpu: true, hf: (r) => { n++; return r.fulfill({ status: 503, headers: CORS, body: "" }); } });
  await click(page, "#load");
  await until(page, () => /Could not/.test(document.getElementById("model-state").textContent), null, 150_000);
  const s = await snap(page);
  if (/'add' on 'Cache'/.test(s.card) || !/huggingface\.co answered with error 503/.test(s.card)) return `card: "${s.card}"`;
  if (n < 4) return `only ${n} requests to huggingface.co: not retried`;
  if (!s.load) return "no Load button after the failure";
});

await check(7, "A copied folder can be removed from the card; a copy that fails part-way leaves nothing behind", async (fresh) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "check-models-"));
  try {
    const f = folder(dir);
    let page = await fresh({ model: null, profile: path.join(dir, "profile"), hf: (r) => r.fulfill({ status: 404, headers: CORS, body: "" }) });
    // the browser refuses the fourth entry
    await page.evaluate(() => { const put = Cache.prototype.put; let k = 0; Cache.prototype.put = function (...a) { return ++k === 4 ? Promise.reject(new DOMException("Quota exceeded.", "QuotaExceededError")) : put.apply(this, a); }; });
    await page.setInputFiles("#folder-input", f);
    await until(page, () => !/Copying|Checking/.test(document.getElementById("model-state").textContent) && !document.getElementById("folder").disabled, null, 120_000);
    let s = await snap(page);
    const left = await cacheKeys(page);
    if (left.length) return `a failed copy left ${left.length} entries: ${left[0]}`;
    if (/free on disk/.test(s.card) || /Quota/.test(s.card) || !/nothing was copied/.test(s.card)) return `card after a failed copy: "${s.card}"`;
    await page.reload();                         // a normal browser again
    await until(page, () => !/Checking/.test(document.getElementById("model-state").textContent));
    await page.setInputFiles("#folder-input", f);
    await until(page, () => /is stored in this browser/.test(document.getElementById("model-state").textContent), null, 300_000);
    s = await snap(page);
    if (!s.remove) return "no Remove control for a stored copy";
    await click(page, "#load");
    await until(page, () => /Could not load/.test(document.getElementById("model-state").textContent), null, 120_000);
    await sleep(500);
    s = await snap(page);
    if (!s.remove || !/remove it/.test(s.card)) return `after a failed load of the copy: "${s.card}" remove=${s.remove}`;
    await click(page, "#remove");
    await until(page, () => /downloads once|the first time/.test(document.getElementById("model-state").textContent), null, 30_000);
    if (!page.dialogs.some((d) => /^Remove LittleLamb/.test(d))) return "Remove did not ask first";
    if ((await cacheKeys(page)).length) return "Remove left entries in the cache";
    if ((await snap(page)).remove) return "the Remove control stays after removing";
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

await check(8, "Load and a load started by a cell show the loading state at once", async (fresh) => {
  let page = await fresh({ model: CPU, hf: () => {} });
  await click(page, "#load");
  await sleep(700);
  let s = await snap(page);
  if (!s.bar || s.load || !/Starting LittleLamb-0\.3B-CPU/.test(s.card)) return `0.7 s after Load: "${s.card}" bar=${s.bar} load=${s.load}`;
  await page.close_();
  page = await fresh({ model: CPU, hf: () => {} });
  await run(page, page.step6);
  await until(page, () => /loading LittleLamb/.test(document.getElementById("pystatus").textContent), null, 120_000);
  await sleep(700);
  s = await snap(page);
  await click(page, "#stop");
  await page.close_();
  if (!s.bar || s.load || !/LittleLamb-0\.3B-CPU/.test(s.card)) return `a cell's load: "${s.card}" bar=${s.bar} load=${s.load}`;
});

await check(9, "An empty folder is said to be empty", async (fresh) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "check-models-"));
  try {
    const page = await fresh({ model: null });
    await page.setInputFiles("#folder-input", dir);
    await sleep(500);
    const s = await snap(page);
    if (!/This folder is empty/.test(s.card)) return `card: "${s.card}"`;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

const failed = results.filter((r) => !r[2]);
console.log(`\n${results.length - failed.length} of ${results.length} checks passed (${BROWSER}, ${URL_})`);
process.exit(failed.length ? 1 : 0);

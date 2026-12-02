// Browser checks of the tutorial page: it is driven through its own controls (clicks, keys, the model menu,
// reloads) on a fresh browser profile per check, with the stand-in model. About 4 minutes.
// No model weights are downloaded: requests to huggingface.co are blocked, or answered by this script. But every
// check loads Python (Pyodide) from its CDN, and checks 14 and 15 load Transformers.js.
//
//   cd site/frontend/tests && npm i --no-save playwright && npx playwright install chromium firefox
//   node tutorial/check_page.mjs <page URL> [chromium|firefox] [--slow]
//
// Playwright is not in tests/package.json; --no-save installs it without adding it there.
// <page URL>: http://localhost:5173/tutorial/ (npm run dev in site/frontend), or the published page.
// Cells are found by what they are (class, data-id, text), not by number.
// --slow adds check 15: a download at 50 kB/s must not be restarted while bytes arrive (2.5 minutes). The bytes
// come from http://127.0.0.1, which a page served over https may not fetch: --slow is for a local (http) build only.
// PLAYWRIGHT_FROM=<dir>/ loads playwright from another folder.
import { createRequire } from "node:module";
import http from "node:http";
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url);
const pw = require("playwright");

const args = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const URL_ = args[0], BROWSER = args[1] || "chromium", SLOW = process.argv.includes("--slow");
if (!URL_) { console.error("usage: node check_page.mjs <page URL> [chromium|firefox] [--slow]"); process.exit(2); }
if (SLOW && /^https:/i.test(URL_)) {
  console.error("--slow serves the model files from http://127.0.0.1, which a page served over https may not fetch: use a local http build");
  process.exit(2);
}
const HF = /huggingface\.co|hf\.co/;
const results = [];
let C = {};                  // cell indices by role, found on the page (see fresh)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- page helpers ------------------------------------------------------------------------------------------
// A cell's editor, for the code that runs in the page (installed there as editorOf). CodeMirror 6 offers no public
// way to reach an editor from outside the page's bundle, so this reads a private field: .cm-content -> cmTile.view.
// It is the only use of CodeMirror internals here; check it when the editor is upgraded.
const EDITOR = () => { self.editorOf = (cell) => cell.querySelector(".cm-content").cmTile.view; };

async function fresh({ model = "stand-in", dialogs = "accept", blockHF = true } = {}) {
  const browser = await pw[BROWSER].launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1400, height: 900 } });
  await context.addInitScript(EDITOR);
  const page = await context.newPage();
  page.dialogs = [];
  page.on("dialog", async (d) => { page.dialogs.push(d.message()); try { await (dialogs === "accept" ? d.accept() : d.dismiss()); } catch {} });
  if (blockHF) await context.route(HF, (r) => r.abort());       // the stand-in needs no model: no weights may be downloaded
  await page.goto(URL_, { waitUntil: "load" });
  // the page's service worker reloads it once on a first visit, to get cross-origin isolation (shared memory)
  await page.waitForFunction(() => self.crossOriginIsolated && document.querySelectorAll(".cell .run").length > 20
    && document.getElementById("model").options.length > 1, null, { timeout: 30_000 });
  if (model) await page.selectOption("#model", model);
  await page.waitForTimeout(200);
  C = await page.evaluate(() => {
    const els = [...document.querySelectorAll(".cell")];
    const text = (el) => editorOf(el).state.doc.toString();
    let scope = "base";
    const scopes = els.map((el) => (el.dataset.scope ? (scope = el.dataset.scope) : scope));
    const has = (el, c) => el.classList.contains(c);
    const find = (f, s) => els.findIndex((el, i) => (!s || scopes[i] === s) && f(el));
    const episode = (s) => find((el) => has(el, "episode"), s);
    return {
      n: els.length,
      imports: find((el) => /^import gymnasium/m.test(text(el)), "base"),        // no data-id or class of its own: by text
      prompt: find((el) => el.dataset.id === "prompt"),
      show: find((el) => has(el, "local") && !has(el, "episode"), "base"),        // prints the schema of done
      step6: episode("base"), print: find((el) => /^print\(h\[1\]\)/.test(text(el).trim())),
      tool: find((el) => /^def move_block_to_goal/m.test(text(el))), toolLoop: episode("structured"),
      transferLoop: episode("transfer"),
      keepOut: find((el) => el.dataset.id === "hazard"), keepLoop: episode("hazard"),
      aRestore: find((el) => has(el, "restore"), "push-a"), aSetup: find((el) => has(el, "setup"), "push-a"),
      aOwn: find((el) => !["restore", "setup", "optional", "episode"].some((c) => has(el, c)), "push-a"),
      aSolution: find((el) => has(el, "optional"), "push-a"), aLoop: episode("push-a"),
    };
  });
  const lost = Object.entries(C).filter(([, i]) => i < 0).map(([name]) => name);
  if (lost.length) throw new Error(`the page has no cell for: ${lost.join(", ")}`);
  page.close_ = () => browser.close();
  return page;
}
const cells = (page) => page.evaluate(() => [...document.querySelectorAll(".cell")].map((el, i) => ({
  i, state: el.querySelector(".state").textContent, running: el.classList.contains("running"),
  out: el.querySelector(".out").hidden ? null : el.querySelector(".out").textContent,
  error: el.querySelector(".out").classList.contains("error"), disabled: el.querySelector(".run").disabled })));
const out = async (page, i) => (await cells(page))[i].out;
const src = (page, i) => page.evaluate((i) => editorOf(document.querySelectorAll(".cell")[i]).state.doc.toString(), i);
const append = (page, i, text) => page.evaluate(({ i, text }) => {      // an edit at the end of a cell, as if typed
  const v = editorOf(document.querySelectorAll(".cell")[i]);
  v.dispatch({ changes: { from: v.state.doc.length, insert: text } });
}, { i, text });
const click = (page, sel, i = 0) => page.evaluate(({ sel, i }) => document.querySelectorAll(sel)[i].click(), { sel, i });
const run = (page, i) => page.evaluate((i) => document.querySelectorAll(".cell")[i].querySelector(".run").click(), i);
const reset = (page, i) => page.evaluate((i) => document.querySelectorAll(".cell")[i].querySelector(".reset").click(), i);
const panel = (page) => page.evaluate(() => ({ k: +document.getElementById("k").textContent, t: +document.getElementById("t").textContent,
  log: document.getElementById("log").children.length }));
async function idle(page, timeout = 120_000) {
  const t0 = Date.now();
  let since = null;
  while (Date.now() - t0 < timeout) {
    const ok = await page.evaluate(() => !document.querySelector(".cell.running") && document.getElementById("stop").hidden
      && !/running|thinking|loading/i.test(document.getElementById("pystatus").textContent) && !document.getElementById("run-all").disabled);
    if (ok) { since ??= Date.now(); if (Date.now() - since > 600) return; } else since = null;
    await sleep(80);
  }
  throw new Error("the page did not become idle");
}
const runWait = async (page, i) => { await run(page, i); await sleep(300); await idle(page); };
const until = async (page, f, arg, timeout = 60_000) => { await page.waitForFunction(f, arg, { timeout, polling: 20 }); };
const tail = (s) => (s || "(no output)").trim().split("\n").slice(-2).join(" / ");

async function check(n, title, f) {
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

// ---- reference: "Run all" with the stand-in --------------------------------------------------------------------
let REF = {};
await check(1, "Run all (stand-in) runs every cell without an error", async (fresh) => {
  const page = await fresh();
  await click(page, "#run-all"); await sleep(1000); await idle(page, 300_000);
  const cs = await cells(page);
  REF = Object.fromEntries(cs.filter((c) => c.out != null).map((c) => [c.i, c.out]));
  const bad = cs.filter((c) => c.error);
  if (bad.length) return `cell ${bad[0].i}: ${tail(bad[0].out)}`;
  if (Object.keys(REF).length < 10) return `only ${Object.keys(REF).length} cells printed output`;
});
if (!results[0][2] || !Object.keys(REF).length) {          // the other checks compare cells with these outputs
  console.log("\nStopped: check 1 failed, and the other checks need its outputs as their reference.");
  process.exit(1);
}
const same = (i, text) => (text === REF[i] ? null : `cell ${i} differs from its Run all output: "${tail(text)}" instead of "${tail(REF[i])}"`);

await check(2, "Two overlapping Run clicks do not mix two sections", async (fresh) => {
  const page = await fresh();
  await run(page, C.transferLoop); await sleep(100); await run(page, C.keepLoop); await sleep(500); await idle(page);
  const cs = await cells(page);
  for (const i of [C.transferLoop, C.keepLoop]) if (cs[i].out != null && same(i, cs[i].out)) return same(i, cs[i].out);
  if (cs[C.transferLoop].out == null) return `cell ${C.transferLoop} did not run`;
  await page.locator(".cell").nth(C.keepLoop).locator(".run").dblclick();      // a double-click on the keep-out loop
  await sleep(500); await idle(page);
  return same(C.keepLoop, await out(page, C.keepLoop));
});

await check(3, "Re-running or resetting the keep-out and task-tool cells gives no RecursionError", async (fresh) => {
  const page = await fresh();
  const loop = async (i, after) => {                        // loop cell i, run again, must give its Run all output
    await runWait(page, i);
    const o = await out(page, i);
    if (/RecursionError/.test(o || "")) return `after ${after}, cell ${i} fails: ${tail(o)}`;
    const p = same(i, o); return p && `after ${after}, ${p}`;
  };
  await runWait(page, C.keepLoop); await runWait(page, C.keepOut);
  let p = await loop(C.keepLoop, "a second Run on the keep-out cell"); if (p) return p;
  await reset(page, C.keepOut);              // unedited: does nothing (on the unpatched page it led to a RecursionError)
  p = await loop(C.keepLoop, "reset on the unedited keep-out cell"); if (p) return p;
  await append(page, C.keepOut, "\n# a comment"); await reset(page, C.keepOut);       // edited, then reset
  p = await loop(C.keepLoop, "an edit and a reset of the keep-out cell"); if (p) return p;
  await runWait(page, C.toolLoop); await runWait(page, C.tool); await runWait(page, C.tool);
  return loop(C.toolLoop, "two Runs on the task-tool cell");
});

await check(4, "Stop ends a chain at once, and the next run is correct", async (fresh) => {
  const page = await fresh();
  await click(page, "#run-all");
  await until(page, (i) => document.querySelectorAll(".cell")[i].classList.contains("running") && +document.getElementById("k").textContent >= 3, C.step6);
  await click(page, "#stop");
  const k0 = (await panel(page)).k;
  await sleep(1500);
  const cs = await cells(page);
  if (cs.some((c) => c.running)) return "a cell is still running 1.5 s after Stop";
  if ((await panel(page)).k > k0 + 1) return `decisions went on after Stop (k ${k0} -> ${(await panel(page)).k})`;
  if (cs.slice(C.step6 + 1).some((c) => c.out != null)) return "later cells ran after Stop";
  if (cs.some((c) => c.disabled)) return "Run buttons are still disabled after Stop";
  await runWait(page, C.step6);
  return same(C.step6, await out(page, C.step6));
});

await check(5, "Stop during the cells that run first stops the chain, and marks no cell that never ran as failed", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.imports);                           // Python is loaded, so the chain below is fast and stoppable
  await run(page, C.toolLoop);
  await until(page, () => !document.getElementById("stop").hidden);
  await click(page, "#stop"); await sleep(1500);
  const cs = await cells(page);
  if (cs[C.toolLoop].out != null && !cs[C.toolLoop].error) return `Stop was ignored: the clicked cell (${C.toolLoop}) ran`;
  // a cell interrupted while it ran may say "Stopped."; a cell that never started must not, and the page must not open it
  const never = cs.filter((c) => c.error && c.i !== C.toolLoop && !/Ran/.test(c.state) && c.out.trim() === "Stopped.");
  const opened = await page.evaluate(() => [...document.querySelectorAll("details.fold")].filter((d) => d.open).length);
  if (never.length > 1) return `"Stopped." is shown on ${never.length} cells`;
  if (never.length === 1 && opened) return `cell ${never[0].i} never ran but shows "Stopped." as an error, and its fold was opened`;
});

await check(6, "Push-A: the worked solution stays chosen until the reader runs or edits their own cell", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.aSolution); await runWait(page, C.aLoop);
  const solved = await out(page, C.aLoop);
  if (!/Ended by the model/.test(solved)) return `the worked solution did not finish the task: ${tail(solved)}`;
  await runWait(page, C.aSetup); await runWait(page, C.aLoop);
  if ((await out(page, C.aLoop)) !== solved) return `after Run on the A's setup cell the episode changed: ${tail(await out(page, C.aLoop))}`;
  await runWait(page, C.aRestore); await runWait(page, C.aLoop);
  if ((await out(page, C.aLoop)) !== solved) return `after Run on "Start again" the episode changed: ${tail(await out(page, C.aLoop))}`;
  await click(page, "#reset-all"); await sleep(300); await runWait(page, C.aLoop);
  if ((await out(page, C.aLoop)) !== solved) return `after "Reset all edits" (no edits) the episode changed: ${tail(await out(page, C.aLoop))}`;
  await runWait(page, C.aOwn); await runWait(page, C.aLoop);
  if ((await out(page, C.aLoop)) === solved) return `after Run on the reader's own cell (${C.aOwn}) the worked solution still replaced it`;
});

await check(7, "Shift+Enter runs the cell and does not edit it", async (fresh) => {
  const page = await fresh();
  const before = await src(page, C.show);
  await page.locator(".cell").nth(C.show).locator(".cm-content").click();
  await page.keyboard.press("Shift+Enter");
  await sleep(1500); await idle(page);
  if ((await src(page, C.show)) !== before) return "Shift+Enter inserted a line break into the cell";
  if ((await out(page, C.show)) == null) return "Shift+Enter did not run the cell";
  await click(page, "#run-all"); await sleep(400);         // during a run it must do nothing at all
  const own = await src(page, C.aOwn);
  await page.locator(".cell").nth(C.aOwn).locator(".cm-content").click();
  await page.keyboard.press("Shift+Enter"); await sleep(300);
  if ((await src(page, C.aOwn)) !== own) return "Shift+Enter during a run edited the cell";
  await idle(page, 300_000);
});

await check(8, 'A double-click on "Run all" asks its question once, and Cancel runs nothing', async (fresh) => {
  const page = await fresh({ model: null, dialogs: "dismiss" });
  const cpu = await page.evaluate(() => [...document.getElementById("model").options].map((o) => o.value).find((v) => /CPU/.test(v)));
  await page.selectOption("#model", cpu); await sleep(300);
  await page.locator("#run-all").dblclick(); await sleep(1500);
  const asked = page.dialogs.filter((d) => /Run all/.test(d)).length;
  if (asked !== 1) return `the question was asked ${asked} times`;
  if ((await cells(page)).some((c) => c.running || c.out != null)) return "cells ran although the question was cancelled";
});

await check(9, "Stop is remembered: a second Stop-and-Run gives the same episode", async (fresh) => {
  const page = await fresh();
  for (let n = 0; n < 2; n++) {
    await run(page, C.keepLoop);
    await until(page, (i) => document.querySelectorAll(".cell")[i].classList.contains("running") && +document.getElementById("k").textContent >= 2, C.keepLoop);
    await click(page, "#stop"); await sleep(400); await idle(page);
  }
  await runWait(page, C.keepLoop);
  return same(C.keepLoop, await out(page, C.keepLoop));
});

await check(10, "An edit that lands while a section runs does not leave a stale setup (needs an edit)", async (fresh) => {
  const page = await fresh();
  const n = await page.evaluate(() => [...document.querySelectorAll(".run-section")].findIndex((b) => /Safety/.test(b.closest("h2").textContent)));
  await page.evaluate(({ n, keepOut, keepLoop }) => {       // a line break goes into the loop's cell the moment the keep-out cell starts
    const cs = document.querySelectorAll(".cell");
    new MutationObserver((_, o) => {
      if (!cs[keepOut].classList.contains("running")) return;
      o.disconnect();
      const v = editorOf(cs[keepLoop]);
      v.dispatch({ changes: { from: v.state.doc.length, insert: "\n" } });
    }).observe(cs[keepOut], { attributes: true, attributeFilter: ["class"] });
    document.querySelectorAll(".run-section")[n].click();
  }, { n, keepOut: C.keepOut, keepLoop: C.keepLoop });
  await sleep(800); await idle(page);
  await runWait(page, C.keepLoop);
  const o = await out(page, C.keepLoop);
  if (/Error/.test(tail(o))) return `the keep-out loop fails: ${tail(o)}`;
  if (!/clearance_px/.test(o || "")) return "the keep-out loop ran without the keep-out region (no clearance_px in its observations)";
});

await check(11, "A replay cannot be started during a run and does not mix transcripts", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.step6);
  await run(page, C.transferLoop);
  await until(page, (i) => document.querySelectorAll(".cell")[i].classList.contains("running") && +document.getElementById("k").textContent >= 2, C.transferLoop);
  await click(page, "#episodes button", 0);
  await sleep(300); await idle(page);
  const printed = ((await out(page, C.transferLoop)).match(/^\[\d+\] a:/gm) || []).length;
  const k = (await panel(page)).k;
  if (k !== printed) return `the transcript shows ${k} turns for an episode of ${printed} decisions`;
});

await check(12, "The step counter and transcript survive print-only cells; replays count like live runs", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.step6);
  const live = await panel(page);
  await runWait(page, C.print);
  const after = await panel(page);
  if (after.k !== live.k || after.t !== live.t) return `after a cell that only prints: k ${live.k} -> ${after.k}, t ${live.t} -> ${after.t}`;
  await click(page, "#episodes button", 0);
  let rep = await panel(page), still = 0;                   // the replay is over when t has not moved for 2 s
  for (let n = 0; n < 600 && still < 20; n++) { await sleep(100); const now = await panel(page); still = now.t === rep.t ? still + 1 : 0; rep = now; }
  if (rep.t !== live.t) return `the live run ended at t = ${live.t}, its replay at t = ${rep.t}`;
});

await check(13, "The model choice survives a reload", async (fresh) => {
  const page = await fresh();
  await page.reload({ waitUntil: "load" });
  await page.waitForFunction(() => self.crossOriginIsolated && document.getElementById("model").options.length > 1); await sleep(300);
  if ((await page.inputValue("#model")) !== "stand-in") return `after a reload the menu says ${await page.inputValue("#model")}`;
  if (!/stand-in/i.test(await page.textContent("#model-state"))) return `after a reload the card says: "${(await page.textContent("#model-state")).slice(0, 120)}"`;
});

await check(14, "A model left for the stand-in while it loads is named on the card; its failure stays off that card", async (fresh) => {
  const page = await fresh({ model: null, blockHF: false });
  await page.context().route(HF, async (r) => { await sleep(1500); await r.fulfill({ status: 404, body: "" }).catch(() => {}); });
  const cpu = await page.evaluate(() => [...document.getElementById("model").options].map((o) => o.value).find((v) => /CPU/.test(v)));
  await page.selectOption("#model", cpu); await sleep(300);
  await click(page, "#load"); await sleep(1000);
  await page.selectOption("#model", "stand-in"); await sleep(500);
  const during = await page.textContent("#model-state");
  if (!new RegExp(cpu).test(during)) return `while ${cpu} loads in the background the card only says: "${during}"`;
  for (let s = 0; s < 120; s++) {                           // until the load has failed
    await sleep(1000);
    const text = await page.textContent("#model-state");
    if (/Could not load|HTTP 404|Cannot read|error/i.test(text)) return `the stand-in's card shows another model's error: "${text.slice(0, 140)}"`;
    if (!new RegExp(cpu).test(text)) return;
  }
  return "the load did not end within 2 minutes";
});

if (SLOW) await check(15, "A slow download that still receives bytes is not restarted (watchdog)", async (fresh) => {
  // every file from huggingface.co arrives at 50 kB/s from a local server, in whatever byte ranges the page asks for
  const server = http.createServer((req, res) => {
    const m = /bytes=(\d+)-(\d*)/.exec(req.headers.range || "");
    const total = 1_504_918_912, a = m ? +m[1] : 0, b = m && m[2] ? Math.min(+m[2], total - 1) : total - 1;
    const cors = { "access-control-allow-origin": "*", "access-control-expose-headers": "content-range, content-length", "access-control-allow-headers": "range" };
    if (req.method === "OPTIONS") { res.writeHead(204, cors); return res.end(); }
    res.writeHead(m ? 206 : 200, { ...cors, "content-type": "application/octet-stream", "content-length": b - a + 1,
      ...(m ? { "content-range": `bytes ${a}-${b}/${total}` } : {}) });
    const iv = setInterval(() => { if (res.destroyed) return clearInterval(iv); res.write(Buffer.alloc(5000, 32)); }, 100);
    res.on("close", () => clearInterval(iv));
  }).listen(0);
  try {
    const page = await fresh({ model: null, blockHF: false });
    const port = server.address().port;
    await page.context().route(HF, (r) => r.fulfill({ status: 302, headers: { location: `http://127.0.0.1:${port}/file`, "access-control-allow-origin": "*" } }));
    const cpu = await page.evaluate(() => [...document.getElementById("model").options].map((o) => o.value).find((v) => /CPU/.test(v)));
    await page.selectOption("#model", cpu); await sleep(300);
    await click(page, "#load");
    for (let s = 0; s < 130; s += 2) {
      await sleep(2000);
      const text = await page.textContent("#model-state");
      if (/stalled|Starting over|Retrying|Trying again|Could not/.test(text)) return `after ${s + 2} s of steady bytes the page says: "${text.slice(0, 140)}"`;
    }
  } finally { server.close(); server.closeAllConnections?.(); }
});

await check(16, "An episode that runs for another cell starts fresh (after Stop, after an edit above it)", async (fresh) => {
  const page = await fresh();
  const first = (text) => (text || "").split("\n")[0];
  await run(page, C.step6);
  await until(page, (i) => document.querySelectorAll(".cell")[i].classList.contains("running") && +document.getElementById("k").textContent >= 3, C.step6);
  await click(page, "#stop"); await sleep(400); await idle(page);
  await runWait(page, C.print);                             // needs Step 6's episode, which runs first
  let o = await out(page, C.step6);
  if (first(o) !== first(REF[C.step6])) return `after Stop, Step 6's episode started at "${first(o).slice(0, 70)}…" instead of the seed's start`;
  await append(page, C.prompt, "\n# a comment");           // a comment in the prompt cell: Step 6 must run again
  await runWait(page, C.print);
  o = await out(page, C.step6);
  await reset(page, C.prompt);
  return same(C.step6, o);
});

await check(17, "A cell of a later section does not run Step 6's episode first", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.aSetup);
  const cs = await cells(page);
  if (cs[C.aSetup].error || cs[C.aSetup].out == null) return `the A's setup cell did not run: ${tail(cs[C.aSetup].out)}`;
  if (cs[C.step6].out != null) return `Run on the A's setup cell (${C.aSetup}) first ran Step 6's whole episode (cell ${C.step6})`;
});

const failed = results.filter((r) => !r[2]);
console.log(`\n${results.length - failed.length} of ${results.length} checks passed (${BROWSER}, ${URL_})`);
process.exit(failed.length ? 1 : 0);

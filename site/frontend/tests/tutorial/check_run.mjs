// Browser checks of how the tutorial page runs Python: Stop, long output, partial lines and input(), the same
// episode from every button, the memory section's fresh start, the side navigation after a failed run, and the
// Python worker's life (a crash, a page without shared memory, a missing worker file, a failed download).
// Driven through the page's own controls on a fresh browser per check, with the stand-in model and huggingface.co
// blocked, like check_page.mjs. About 5 minutes.
//   node tutorial/check_run.mjs <page URL> [chromium|firefox] [--only=1,3]
// PLAYWRIGHT_FROM=<dir>/ loads playwright from another folder.
import { createRequire } from "node:module";
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url);
const pw = require("playwright");

const [URL_, BROWSER = "chromium"] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const ONLY = process.argv.find((a) => a.startsWith("--only="))?.slice(7).split(",").map(Number);    // --only=1,3: these checks
if (!URL_) { console.error("usage: node check_run.mjs <page URL> [chromium|firefox]"); process.exit(2); }
const HF = /huggingface\.co|hf\.co/;
const WORKER = /\/worker(?:-[^/]*)?\.js/;          // the page's Python worker: src/tutorial/worker.js, or assets/worker-<hash>.js
const results = [];
let C = {};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const EDITOR = () => { self.editorOf = (cell) => cell.querySelector(".cm-content").cmTile.view; };   // see check_page.mjs

async function fresh({ isolated = true, route = null } = {}) {
  const browser = await pw[BROWSER].launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1400, height: 900 }, ...(isolated ? {} : { serviceWorkers: "block" }) });
  await context.addInitScript(EDITOR);
  await context.route(HF, (r) => r.abort());
  if (route) await route(context);
  const page = await context.newPage();
  page.on("dialog", (d) => d.accept().catch(() => {}));
  page.errors = [];
  page.on("pageerror", (e) => page.errors.push(e.message));
  await page.goto(URL_, { waitUntil: "load" });
  await page.waitForFunction((iso) => (!iso || self.crossOriginIsolated) && document.querySelectorAll(".cell .run").length > 20
    && document.getElementById("model").options.length > 1, isolated, { timeout: 30_000 });
  await page.selectOption("#model", "stand-in");
  await page.waitForTimeout(200);
  C = await page.evaluate(() => {
    const els = [...document.querySelectorAll(".cell")];
    let scope = "base";
    const scopes = els.map((el) => (el.dataset.scope ? (scope = el.dataset.scope) : scope));
    const find = (f, s) => els.findIndex((el, i) => (!s || scopes[i] === s) && f(el));
    const has = (el, c) => el.classList.contains(c);
    return {
      imports: 0, sim: find((el) => el.dataset.id === "sim"), prompt: find((el) => el.dataset.id === "prompt"),
      show: find((el) => has(el, "local") && !has(el, "episode"), "base"), step6: find((el) => has(el, "episode"), "base"),
      memRestore: find((el) => has(el, "restore"), "memory"), memLoop: find((el) => has(el, "episode"), "memory"),
    };
  });
  page.close_ = () => browser.close();
  return page;
}
const cells = (page) => page.evaluate(() => [...document.querySelectorAll(".cell")].map((el, i) => ({
  i, state: el.querySelector(".state").textContent, running: el.classList.contains("running"),
  out: el.querySelector(".out").hidden ? null : el.querySelector(".out").textContent,
  error: el.querySelector(".out").classList.contains("error"), disabled: el.querySelector(".run").disabled })));
const out = async (page, i) => (await cells(page))[i].out;
const setSrc = (page, i, text) => page.evaluate(({ i, text }) => {
  const v = editorOf(document.querySelectorAll(".cell")[i]);
  v.dispatch({ changes: { from: 0, to: v.state.doc.length, insert: text } });
}, { i, text });
const replace = (page, i, a, b) => page.evaluate(({ i, a, b }) => {
  const v = editorOf(document.querySelectorAll(".cell")[i]);
  const from = v.state.doc.toString().indexOf(a);
  if (from < 0) throw new Error(`cell ${i} has no "${a}"`);
  v.dispatch({ changes: { from, to: from + a.length, insert: b } });
}, { i, a, b });
const click = (page, sel, i = 0) => page.evaluate(({ sel, i }) => document.querySelectorAll(sel)[i].click(), { sel, i });
const run = (page, i) => page.evaluate((i) => document.querySelectorAll(".cell")[i].querySelector(".run").click(), i);
const reset = (page, i) => page.evaluate((i) => document.querySelectorAll(".cell")[i].querySelector(".reset").click(), i);
const runSection = (page, id) => page.evaluate((id) => document.getElementById(id).querySelector(".run-section").click(), id);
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
const runWait = async (page, i, timeout) => { await run(page, i); await sleep(300); await idle(page, timeout); };
const until = (page, f, arg, timeout = 60_000) => page.waitForFunction(f, arg, { timeout, polling: 20 });
const tail = (s) => (s || "(no output)").trim().split("\n").slice(-2).join(" / ");
const green = (page, title) => page.evaluate((t) => [...document.querySelectorAll("#toc-list li")].find((l) => l.textContent === t)?.classList.contains("ran"), title);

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

// Runs code in the schema cell, presses Stop after `after` ms, and says what went wrong, if anything
async function stopIn(page, code, after = 1500) {
  await setSrc(page, C.show, code);
  await run(page, C.show);
  await until(page, (i) => document.querySelectorAll(".cell")[i].classList.contains("running"), C.show);
  await sleep(after);
  const t0 = Date.now();
  await click(page, "#stop");
  try { await until(page, () => !document.querySelector(".cell.running"), null, 4000); } catch { return `still running 4 s after Stop`; }
  const ms = Date.now() - t0;
  await sleep(300);
  const c = (await cells(page))[C.show];
  if (!/Stopped\.$/.test((c.out || "").trim())) return `the cell does not say "Stopped." (${ms} ms): ${tail(c.out)}`;
  if (/restarted/.test(c.out)) return `Stop needed a restart of Python: ${tail(c.out)}`;
  if ((await cells(page)).some((x) => x.disabled)) return "Run buttons are still disabled after Stop";
  return null;
}

await check(1, "Stop ends any Python: an endless loop, time.sleep, a print loop; Python is kept", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.show);
  const schema = await out(page, C.show);
  for (const code of ["while True: pass", "import time\nprint('before')\ntime.sleep(30)\nprint('after')",
    "for i in range(10**9): print('line', i)"]) {
    const p = await stopIn(page, code);
    if (p) return `${JSON.stringify(code.split("\n").at(-2) || code)}: ${p}`;
    if (/after/.test(await out(page, C.show))) return "the code after time.sleep ran after Stop";
  }
  await reset(page, C.show); await runWait(page, C.show);
  if ((await out(page, C.show)) !== schema) return `after Stop, the reset cell prints "${tail(await out(page, C.show))}"`;
});

await check(2, "An edited Step 2 (SEED) gives later sections one episode, from every button, as printed", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.memLoop);
  const printed = await out(page, C.memLoop);
  await runWait(page, C.step6);
  const step6 = await out(page, C.step6);
  await replace(page, C.sim, "SEED = 0", "SEED = 3");
  const fold = await page.evaluate((i) => document.querySelectorAll(".cell")[i].closest("details").querySelector("summary").textContent, C.memRestore);
  if (!/as printed/.test(fold)) return `with Step 2 edited, the memory section's "start again" fold says only "${fold}"`;
  const runs = [];
  await runWait(page, C.memLoop); runs.push(["Run", await out(page, C.memLoop)]);
  await runWait(page, C.memLoop); runs.push(["Run again", await out(page, C.memLoop)]);
  await runSection(page, "learning"); await sleep(500); await idle(page); runs.push(["Run section", await out(page, C.memLoop)]);
  for (const [how, o] of runs) if (o !== printed) return `${how}: the episode starts "${(o || "").split("\n")[0].slice(0, 80)}", not as printed`;
  await runWait(page, C.step6);           // Steps 1 to 6 run the reader's code: seed 3
  if ((await out(page, C.step6)) === step6) return "Step 6's episode ignores the edited SEED";
});

await check(3, "200,000 printed lines: shown in seconds, first and last lines kept", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.imports);
  await setSrc(page, C.show, "for i in range(200000): print('line', i)");
  const t0 = Date.now();
  await runWait(page, C.show, 60_000);
  const ms = Date.now() - t0;
  const o = await out(page, C.show);
  if (ms > 15_000) return `took ${ms} ms`;
  if (!/^line 0\n/.test(o) || !/line 199999\n?$/.test(o)) return `first or last line missing: ${tail(o)}`;
  if (!/lines not shown/.test(o) || o.split("\n").length > 2000) return `shows ${o.split("\n").length} lines`;
});

await check(4, "Output without a newline stays in its cell; input() says the page has no keyboard input", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.show);
  const schema = await out(page, C.show);
  await setSrc(page, C.prompt, `${await page.evaluate((i) => editorOf(document.querySelectorAll(".cell")[i]).state.doc.toString(), C.prompt)}\nprint("partial line", end="")`);
  await runWait(page, C.prompt);
  if ((await out(page, C.prompt)) !== "partial line") return `the cell shows ${JSON.stringify(await out(page, C.prompt))}`;
  await runWait(page, C.show);
  if ((await out(page, C.show)) !== schema) return `the next cell starts ${JSON.stringify((await out(page, C.show)).slice(0, 30))}`;
  await setSrc(page, C.show, 'name = input("name? ")');
  await runWait(page, C.show);
  const o = (await out(page, C.show)).trim();
  if (o.includes("\n") || /OSError|Traceback|name\?/.test(o) || !/keyboard/.test(o)) return `input() shows ${JSON.stringify(o)}`;
});

await check(5, "The memory section's \"start again\" starts from an empty memory.json", async (fresh) => {
  const page = await fresh();
  const DONE = "The block is at the goal, so you are done.";
  await runWait(page, C.memLoop);
  if (!(await out(page, C.memLoop)).includes(DONE)) return "the unedited episode never retrieves the \"complete\" entry";
  await replace(page, C.memLoop, `,\n    "complete": "${DONE}"`, "");
  await runWait(page, C.memRestore); await runWait(page, C.memLoop);
  if ((await out(page, C.memLoop)).includes(DONE)) return "after \"start again\", the removed entry is still retrieved";
});

await check(6, "A stopped run clears its green mark; Stop before Python loads marks nothing; a busy click says so", async (fresh) => {
  const page = await fresh();
  await run(page, C.step6); await sleep(50); await click(page, "#stop");          // Python is still loading
  await sleep(500); await idle(page);
  const bad = (await cells(page)).filter((c) => c.error);
  if (bad.length) return `Stop before Python loaded marked cell ${bad[0].i} as failed: ${tail(bad[0].out)}`;
  await runWait(page, C.step6);
  if (!(await green(page, "Step 6: The runtime"))) return "Step 6 is not green after its episode ran";
  await run(page, C.step6);
  await until(page, (i) => +document.getElementById("k").textContent >= 3 && document.querySelectorAll(".cell")[i].classList.contains("running"), C.step6);
  await page.locator(".cell").nth(C.memLoop).locator(".cm-content").click();
  await page.keyboard.press("Shift+Enter"); await sleep(200);
  const note = (await cells(page))[C.memLoop].state;
  await click(page, "#stop"); await sleep(300); await idle(page);
  if (!/Stop/.test(note)) return `Shift+Enter during a run leaves the cell's state line as "${note}"`;
  if (await green(page, "Step 6: The runtime")) return "Step 6 stays green after its episode was stopped";
});

await check(7, "A crash of Python after it loaded: no empty Python behind cells marked as run", async (fresh) => {
  const page = await fresh();
  await runWait(page, C.sim);
  await setSrc(page, C.show, "import js, asyncio\nfrom pyodide.ffi import create_proxy\njs.setTimeout(create_proxy(lambda: 1/0), 0)\nawait asyncio.sleep(1)");
  await runWait(page, C.show);
  const c = (await cells(page))[C.show];
  if (!c.error || !/again/.test(c.out)) return `the cell where Python failed shows: ${tail(c.out)}`;
  await reset(page, C.show); await runWait(page, C.show);
  const after = (await cells(page))[C.show];
  if (after.error) return `the next run fails: ${tail(after.out)}`;
  if (page.workers().length > 1) return `${page.workers().length} Python workers are alive`;
});

await check(8, "Without shared memory, Run clicks start no Python worker", async (fresh) => {
  // the dev server sends the isolation headers itself: the page is served without them, and its service worker is blocked
  const page = await fresh({ isolated: false, route: (ctx) => ctx.route((u) => u.href.startsWith(URL_.replace(/#.*/, "")) && /\/tutorial\/(index\.html)?$/.test(u.pathname), async (r) => {
    const res = await r.fetch();
    const headers = { ...res.headers() };
    delete headers["cross-origin-opener-policy"]; delete headers["cross-origin-embedder-policy"];
    await r.fulfill({ response: res, headers });
  }) });
  if (await page.evaluate(() => self.crossOriginIsolated)) return "the check could not turn cross-origin isolation off";
  for (let n = 0; n < 4; n++) await runWait(page, C.sim, 20_000);
  if (!(await cells(page)).some((c) => c.error && /shared memory/.test(c.out))) return "no cell says the page needs shared memory";
  if (page.workers().length) return `${page.workers().length} workers alive after 4 Run clicks`;
});

await check(9, "A missing worker file (the site was updated) says to reload the page", async (fresh) => {
  const page = await fresh({ route: (ctx) => ctx.route(WORKER, (r) => r.fulfill({ status: 404, contentType: "text/html", body: "<h1>404</h1>" })) });
  await runWait(page, C.sim, 60_000);
  const e = (await cells(page)).filter((c) => c.error).map((c) => c.out).join(" ");
  if (!/reload/i.test(e)) return `the page says: ${tail(e)}`;
});

await check(10, "A package that can't be downloaded: a one-line message, and Run again retries", async (fresh) => {
  let block = true;
  const page = await fresh({ route: (ctx) => ctx.route(/pypi\.org|pythonhosted\.org/, (r) => (block ? r.abort("internetdisconnected") : r.continue())) });
  await runWait(page, C.sim, 120_000);
  const e = (await cells(page)).find((c) => c.error);
  if (!e || !/couldn't download pymunk/.test(e.out) || /Traceback/.test(e.out)) return `the page says: ${tail(e?.out)}`;
  block = false;
  await runWait(page, C.sim, 120_000);
  if ((await cells(page)).some((c) => c.error)) return "Run again did not recover";
});

const failed = results.filter((r) => !r[2]);
console.log(`\n${results.length - failed.length} of ${results.length} checks passed (${BROWSER}, ${URL_})`);
process.exit(failed.length ? 1 : 0);

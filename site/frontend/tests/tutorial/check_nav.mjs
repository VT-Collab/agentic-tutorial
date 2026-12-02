// Browser checks of the tutorial page's navigation, reading position, saved edits and small-screen layout: driven
// through the page's own controls (side navigation, Back, reloads, other tabs) on a fresh browser profile per check,
// with the stand-in model. About 2 minutes. Requests to huggingface.co are blocked: no model weights are downloaded.
// Only check 7 loads Python (Pyodide, from its CDN).
//
//   cd site/frontend/tests && npm i --no-save playwright && npx playwright install chromium firefox
//   node tutorial/check_nav.mjs <page URL> [chromium|firefox]
//
// PLAYWRIGHT_FROM=<dir>/ loads playwright from another folder (as for check_page.mjs).
import { createRequire } from "node:module";
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url);
const pw = require("playwright");

const args = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const URL_ = (args[0] || "").replace(/#.*/, ""), BROWSER = args[1] || "chromium";
if (!URL_) { console.error("usage: node check_nav.mjs <page URL> [chromium|firefox]"); process.exit(2); }
const HF = /huggingface\.co|hf\.co/;
const results = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// A cell's editor, read through a private CodeMirror field (as in check_page.mjs: check it when the editor is upgraded)
const EDITOR = () => { self.editorOf = (cell) => cell.querySelector(".cm-content").cmTile.view; };

async function context({ viewport = { width: 1400, height: 900 }, ...more } = {}) {
  const browser = await pw[BROWSER].launch({ headless: true });
  const ctx = await browser.newContext({ viewport, ...more });
  await ctx.addInitScript(EDITOR);
  await ctx.route(HF, (r) => r.abort());
  ctx.close_ = () => browser.close();
  return ctx;
}
// the page is ready once the service worker's one-time reload is done and the cells and the menu are built
const ready = (page) => page.waitForFunction(() => self.crossOriginIsolated && document.querySelectorAll(".cell .run").length > 20
  && document.getElementById("model").options.length > 1, null, { timeout: 30_000 });
async function open(ctx, url = URL_) {
  const page = await ctx.newPage();
  page.on("dialog", (d) => d.accept().catch(() => {}));
  await page.goto(url, { waitUntil: "load" });
  await ready(page);
  await page.selectOption("#model", "stand-in");
  return page;
}
async function reload(page) { await page.reload({ waitUntil: "load" }); await ready(page); }
// where a heading is, relative to the top of the column, and which side-navigation entry is highlighted
const where = (page, id) => page.evaluate((id) => ({
  top: Math.round(document.getElementById(id).getBoundingClientRect().top - document.getElementById("notebook").getBoundingClientRect().top),
  current: document.querySelector("#toc-list li.current a")?.getAttribute("href") }), id);
const landed = (w, id) => (w.top >= 0 && w.top <= 20 && w.current === `#${id}` ? null : `#${id}: heading at ${w.top} px, highlighted ${w.current}`);
const prompt = (page) => page.evaluate(() => [...document.querySelectorAll(".cell")].findIndex((el) => el.dataset.id === "prompt"));
const src = (page, i) => page.evaluate((i) => editorOf(document.querySelectorAll(".cell")[i]).state.doc.toString(), i);
const append = (page, i, text) => page.evaluate(({ i, text }) => {      // an edit at the end of a cell, as if typed
  const v = editorOf(document.querySelectorAll(".cell")[i]);
  v.dispatch({ changes: { from: v.state.doc.length, insert: text } });
}, { i, text });
const keys = (page) => page.evaluate(() => Object.keys(localStorage).filter((k) => k.startsWith("tt:")).sort());

async function check(n, title, f) {
  const own = [];
  const ctx = async (o) => { const c = await context(o); own.push(c); return c; };
  try {
    const problem = await f(ctx);
    results.push([n, title, !problem, problem || ""]);
  } catch (e) {
    results.push([n, title, false, "the check itself failed: " + String(e.message || e).split("\n")[0]]);
  } finally {
    for (const c of own) await c.close_().catch(() => {});
  }
  const r = results.at(-1);
  console.log(`${r[2] ? "PASS" : "FAIL"} ${n}. ${r[1]}${r[3] ? `: ${r[3]}` : ""}`);
}

await check(1, "A side-navigation click and a link with #heading land on the heading, which is highlighted", async (ctx) => {
  const c = await ctx();
  let page = await open(c);
  await page.click('#toc-list a[href="#part-20"]');
  await sleep(2500);
  const click = landed(await where(page, "part-20"), "part-20");
  if (click) return `side-nav click: ${click}`;
  await page.close();
  page = await open(c, `${URL_}#safety`);
  await sleep(2500);
  const h2 = await page.evaluate(() => document.querySelector("#safety h2").id);
  const w = await where(page, "safety");
  return w.top >= 0 && w.top <= 20 && w.current === `#${h2}` ? null : `cold load of #safety: section at ${w.top} px, highlighted ${w.current}`;
});

await check(2, "A reload, and Back from another page, keep the reading position; with #heading the heading wins", async (ctx) => {
  const page = await open(await ctx());
  await page.evaluate(() => { document.getElementById("notebook").scrollTop = 6000; });
  await sleep(600);
  const top = () => page.evaluate(() => document.getElementById("notebook").scrollTop);
  const before = await top();
  await reload(page);
  await sleep(1500);
  const after = await top();
  if (Math.abs(after - before) > 150) return `reload: scrollTop ${before} -> ${after}`;
  await page.goto(new URL("../", URL_).href, { waitUntil: "load" });
  await page.goBack({ waitUntil: "load" });
  await ready(page);
  await sleep(1500);
  const back = await top();
  if (Math.abs(back - before) > 150) return `Back from the home page: scrollTop ${before} -> ${back}`;
  await page.goto(`${URL_}#part-12`, { waitUntil: "load" });
  await ready(page);
  await reload(page);
  await sleep(1500);
  return landed(await where(page, "part-12"), "part-12") && `reload with #part-12: ${landed(await where(page, "part-12"), "part-12")}`;
});

await check(3, "Back and Forward between side-navigation entries move the column", async (ctx) => {
  const page = await open(await ctx());
  for (const h of ["part-8", "part-14", "part-20"]) { await page.click(`#toc-list a[href="#${h}"]`); await sleep(1200); }
  for (const h of ["part-14", "part-8"]) {
    await page.goBack();
    await sleep(1500);
    const bad = landed(await where(page, h), h);
    if (bad) return `Back: ${bad}`;
  }
  await page.goForward();
  await sleep(1500);
  return landed(await where(page, "part-14"), "part-14") && `Forward: ${landed(await where(page, "part-14"), "part-14")}`;
});

await check(4, "Two tabs: an edit reaches the other tab; a cell edited in both keeps each tab's text and says so", async (ctx) => {
  const c = await ctx();
  const A = await open(c), B = await open(c);
  const i = await prompt(A);
  await append(A, i, "\n# EDIT-FROM-A");
  await sleep(500);
  if (!(await src(B, i)).includes("EDIT-FROM-A")) return "tab B did not receive A's edit";
  await append(B, i, "\n# EDIT-FROM-B");
  await sleep(500);
  const a = await src(A, i);
  if (!a.includes("EDIT-FROM-A")) return "tab A lost its own edit";
  // A edited the cell, then B saved over it: A keeps its own text and says so
  await append(A, i, "\n# MORE-FROM-A");
  await sleep(500);
  const b = await src(B, i);
  const note = await B.evaluate((i) => document.querySelectorAll(".cell")[i].querySelector(".state").textContent, i);
  if (!b.includes("EDIT-FROM-B") || b.includes("MORE-FROM-A")) return `tab B's text was replaced: ${JSON.stringify(b.slice(-60))}`;
  if (!/another tab/.test(note)) return `tab B's cell has no note: "${note}"`;
  await reload(A);
  const kept = await src(A, i);
  return kept.includes("MORE-FROM-A") ? null : "A's last saved edit is not kept after a reload";
});

await check(5, "Saved edits survive a cell added above; position-keyed (v1) edits are read and moved; Reset all clears both", async (ctx) => {
  const c = await ctx();
  const page = await open(c);
  const i = await prompt(page);
  // an edit saved by the earlier version of the page, keyed by position and hash
  await page.evaluate((i) => {
    const t = editorOf(document.querySelectorAll(".cell")[i]).state.doc.toString();
    let h = 0; for (let j = 0; j < t.length; j++) h = (h * 31 + t.charCodeAt(j)) | 0;
    localStorage.setItem(`tt:v1:${i}:${(h >>> 0).toString(36)}`, `${t}\n# OLD-V1-EDIT`);
  }, i);
  await reload(page);
  if (!(await src(page, i)).includes("OLD-V1-EDIT")) return "the v1 edit was not loaded";
  await append(page, i, "\n# NEW-EDIT");
  await sleep(300);
  const k = await keys(page);
  if (k.some((x) => x.startsWith("tt:v1:")) || !k.some((x) => x.startsWith("tt:v2:"))) return `not moved to the new key: ${k}`;
  // the site gains a cell above the prompt cell
  await c.route((u) => u.href.replace(/#.*/, "") === URL_, async (r) => {
    const res = await r.fetch();
    const body = (await res.text()).replace('<div class="cell" data-id="sim">',
      '<div class="cell"><script type="text/x-python">\nprint("a new cell")\n</script></div>\n<div class="cell" data-id="sim">');
    await r.fulfill({ response: res, body });
  });
  await reload(page);
  const j = await prompt(page);
  if (j !== i + 1) return `the inserted cell did not land above the prompt cell (${i} -> ${j})`;
  if (!(await src(page, j)).includes("NEW-EDIT")) return "the edit was lost when a cell was added above";
  await page.evaluate(() => localStorage.setItem("tt:v1:3:abc", "x"));
  await page.click("#reset-all");
  await sleep(300);
  const left = await keys(page);
  return left.length ? `Reset all edits left ${left}` : null;
});

await check(6, "Short window (200% zoom): the arena panel is small, folds, and covers no control", async (ctx) => {
  const page = await open(await ctx({ viewport: { width: 700, height: 450 } }));
  const h = await page.evaluate(() => document.getElementById("panel").getBoundingClientRect().height);
  if (h > 0.4 * 450) return `panel ${h} px high`;
  // trial: Playwright scrolls the control into view and checks that it, not the panel, receives the click
  await page.click("#model", { trial: true, timeout: 5000 });
  const step6 = await page.evaluate(() => [...document.querySelectorAll(".cell")].findIndex((el) => el.classList.contains("episode")));
  await page.locator(".cell").nth(step6).locator(".run").click({ trial: true, timeout: 5000 });
  await page.click("#panel-toggle");
  const open_ = await page.evaluate(() => getComputedStyle(document.getElementById("arena")).display !== "none");
  await page.click("#panel-toggle");
  const folded = await page.evaluate(() => getComputedStyle(document.getElementById("arena")).display === "none");
  return open_ && folded ? null : `the toggle did not ${open_ ? "fold" : "open"} the panel`;
});

await check(7, "Phone (390 px): no horizontal scroll; Stop on screen while a run goes, and Esc stops it", async (ctx) => {
  const page = await open(await ctx({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }));
  const w = await page.evaluate(() => ({ inner: innerWidth, scroll: document.scrollingElement.scrollWidth }));
  if (w.inner > 391 || w.scroll > 391) return `layout ${w.inner} px wide, scrollWidth ${w.scroll}`;
  const i = await page.evaluate(() => [...document.querySelectorAll(".cell")].findIndex((el) => el.classList.contains("episode")));
  await page.evaluate((i) => { const c = document.querySelectorAll(".cell")[i]; c.scrollIntoView(); c.querySelector(".run").click(); }, i);
  await page.waitForFunction(() => +document.getElementById("k").textContent >= 1, null, { timeout: 180_000 });
  const stop = await page.evaluate(() => {
    const s = document.getElementById("stop"), b = s.getBoundingClientRect();
    return { bottom: Math.round(b.bottom), h: innerHeight, hit: document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2) === s };
  });
  if (stop.bottom > stop.h || !stop.hit) return `Stop not on screen while running: ${JSON.stringify(stop)}`;
  // Esc from inside the episode's editor
  await page.locator(".cell").nth(i).locator(".cm-content").focus();
  const ring = await page.evaluate((i) => getComputedStyle(document.querySelectorAll(".cell")[i].querySelector(".cm-editor")).outlineStyle, i);
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => document.getElementById("stop").hidden, null, { timeout: 10_000 }).catch(() => {});
  if (!(await page.evaluate(() => document.getElementById("stop").hidden))) return "Esc did not stop the run";
  return ring === "none" ? "a focused editor has no outline" : null;
});

const failed = results.filter((r) => !r[2]);
console.log(`\n${results.length - failed.length} of ${results.length} checks passed (${BROWSER})`);
process.exit(failed.length ? 1 : 0);

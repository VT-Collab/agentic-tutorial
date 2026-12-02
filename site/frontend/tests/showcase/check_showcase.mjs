// Browser checks of the showcase page: it is driven through its own controls (buttons, keys, menus) on a fresh
// browser profile per check, with a fake Ollama started by this script (nothing is downloaded but Python and
// MuJoCo from their CDN and the robot files from the page's server). About 4 minutes.
//
//   cd site/frontend/tests && npm i --no-save playwright && npx playwright install chromium
//   node showcase/check_showcase.mjs <page URL> [chromium|firefox]
//
// <page URL>: http://localhost:5173/showcase/ (npm run dev in site/frontend), or a local build.
// The page calls Ollama at localhost:11434; those calls are routed to the fake here, so a real Ollama on this
// computer is never reached. The fake replies with one move_to, then done.
// PLAYWRIGHT_FROM=<dir>/ loads playwright from another folder.
import { createRequire } from "node:module";
import http from "node:http";
const require = createRequire(process.env.PLAYWRIGHT_FROM || import.meta.url);
const pw = require("playwright");

const URL_ = process.argv[2], BROWSER = process.argv[3] || "chromium";
if (!URL_) { console.error("usage: node check_showcase.mjs <page URL> [chromium|firefox]"); process.exit(2); }
const results = [];

// ---- the fake Ollama ---------------------------------------------------------------------------------------
const call = (name, args) => "<tool_call>\n" + JSON.stringify({ name, arguments: args }) + "\n</tool_call>";
function fakeOllama() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const cors = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*" };
      let body = "";
      req.on("data", (c) => (body += c));
      req.on("end", async () => {
        const json = (o) => { res.writeHead(200, { ...cors, "Content-Type": "application/json" }); res.end(JSON.stringify(o)); };
        if (req.url === "/api/tags") return json({ models: [{ name: "fake:1b" }] });
        if (req.url === "/api/show") return json({ capabilities: ["completion", "tools"] });
        if (req.url !== "/v1/chat/completions") { res.writeHead(404, cors); return res.end("{}"); }
        // a new task moves the arm once; once the model has spoken in this conversation, it is done
        const spoke = JSON.parse(body).messages.some((m) => m.role === "assistant");
        await new Promise((r) => setTimeout(r, 300));
        const text = spoke ? "Finished.\n" + call("done", { summary: "fake done" })
          : "Moving.\n" + call("move_to", { x: 0.4, y: 0.1, z: 0.3 });
        res.writeHead(200, { ...cors, "Content-Type": "text/event-stream" });
        res.write("data: " + JSON.stringify({ choices: [{ index: 0, delta: { content: text }, finish_reason: null }] }) + "\n\n");
        res.end("data: " + JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }) + "\n\ndata: [DONE]\n\n");
      });
    });
    server.listen(0, "127.0.0.1", () => resolve(server));
  });
}
const fake = await fakeOllama();
const FAKE = `http://127.0.0.1:${fake.address().port}`;

// ---- page helpers ------------------------------------------------------------------------------------------
// Records what the worker sends (window.__in: scene and status messages) and keeps the shared flags the page
// gives it (window.__flags: [0] stop, [1] interrupt).
const HOOK = () => {
  window.__in = [];
  const W = window.Worker;
  window.Worker = function (u, o) {
    const w = new W(u, o);
    w.addEventListener("message", ({ data: d }) => {
      if (d.type === "scene") window.__scene = { emb: d.embodiment, scene: d.scene };
      if (d.type === "scene" || d.type === "status" || d.type === "review" || d.type === "ask") window.__in.push(d.type + ":" + (d.state || d.embodiment || ""));
      window.__onMessage?.(d);
    });
    const post = w.postMessage.bind(w);
    w.postMessage = (m, t) => { if (m?.type === "init") window.__flags = m.flags && new Int32Array(m.flags); return post(m, t); };
    return w;
  };
  window.Worker.prototype = W.prototype;
};

async function fresh({ routes } = {}) {
  const browser = await pw[BROWSER].launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1400, height: 900 } });
  await context.addInitScript(HOOK);
  await context.route(/huggingface\.co|hf\.co/, (r) => r.abort());
  await context.route(/^http:\/\/(localhost|127\.0\.0\.1):11434\//, async (r) => {
    const resp = await r.fetch({ url: r.request().url().replace(/^http:\/\/[^/]+/, FAKE) });
    await r.fulfill({ response: resp });
  });
  if (routes) await routes(context);
  const page = await context.newPage();
  page.close_ = () => browser.close();
  await page.goto(URL_, { waitUntil: "load" });
  return page;
}
const status = (page) => page.textContent("#status");
const until = (page, fn, ms = 120_000, arg) => page.waitForFunction(fn, arg, { timeout: ms, polling: 100 });
const ready = (page) => until(page, () => /^Ready/.test(document.getElementById("status").textContent)
  && document.getElementById("model").options.length > 0, 180_000);
const settled = (page, ms = 90_000) => until(page, () => /^(Done|Ready|Error|Waiting)/.test(document.getElementById("status").textContent), ms);

async function useFakeOllama(page) {
  await page.click("#ollama-use");
  await until(page, () => /models from your Ollama/.test(document.getElementById("model-note").textContent), 20_000);
  await page.selectOption("#model", "ollama:fake:1b");
}
async function runTask(page, task) {
  await page.fill("#task", task);
  await page.press("#task", "Enter");
}
// a task run to its end with nothing pressed: it must not stop to ask what to do instead
async function cleanRun(page, task) {
  const n = await page.evaluate(() => window.__in.length);
  await runTask(page, task);
  await until(page, () => /^(Done|Error|Waiting)/.test(document.getElementById("status").textContent), 90_000);
  const asked = await page.evaluate((n) => window.__in.slice(n).filter((t) => /^(ask|review)/.test(t)), n);
  return { status: await status(page), asked };
}

async function check(name, fn) {
  const t0 = Date.now();
  let page = null;
  try {
    const note = await fn((p) => (page = p));
    results.push([name, true, note || ""]);
    console.log(`PASS  ${name}  (${((Date.now() - t0) / 1000).toFixed(0)} s)${note ? "  " + note : ""}`);
  } catch (e) {
    results.push([name, false, e.message]);
    console.log(`FAIL  ${name}: ${e.message.split("\n")[0]}`);
  } finally {
    await page?.close_();
  }
}
function expect(ok, what) { if (!ok) throw new Error(what); }

// ---- the checks --------------------------------------------------------------------------------------------

// 1. "Stop & correct" while the arm moves pauses that run at once (the worker is busy in the motion and reads
// messages only after it, so the page writes the shared flag), and the next task runs without a pause.
await check("1. Stop & correct during a motion pauses it; the next task is not paused", async (use) => {
  const page = use(await fresh());
  await ready(page);
  await useFakeOllama(page);
  // press the button as soon as the arm starts to move (in the page: a click from here can wait for a frame)
  await page.evaluate(() => {
    const s = document.getElementById("status");
    new MutationObserver((_, ob) => {
      if (/^Moving/.test(s.textContent)) { ob.disconnect(); window.__pressed = performance.now(); document.getElementById("interrupt").click(); }
    }).observe(s, { childList: true, characterData: true, subtree: true });
  });
  await runTask(page, "move the arm");
  await settled(page);
  const first = await status(page), question = await page.textContent("#review-text");
  expect(/^Waiting/.test(first) && /Paused/.test(question), `after Stop & correct during the motion: "${first}"`);
  const ms = await page.evaluate(() => Math.round(performance.now() - window.__pressed));
  await page.press("#correction", "Enter");        // empty: no correction
  await until(page, () => /^(Done|Error)/.test(document.getElementById("status").textContent), 60_000);
  const next = await cleanRun(page, "move the arm again");
  expect(/^Done/.test(next.status) && !next.asked.length, `next task: "${next.status}", asked: ${next.asked}`);
  return `paused ${ms} ms after the click`;
});

// 1b. An interrupt pressed just as a run ends, or with nothing running, does not reach the next task.
await check("1b. Escape as a run ends or while idle leaves the next task alone", async (use) => {
  const page = use(await fresh());
  await ready(page);
  await useFakeOllama(page);
  // Escape in the moment the run has ended in the worker but the page still shows it running
  await page.evaluate(() => {
    window.__onMessage = (d) => {
      if (d.type === "status" && d.state === "done" && !window.__late) {
        window.__late = Atomics.load(window.__flags, 1) + 1;
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
        window.__late = [window.__late - 1, Atomics.load(window.__flags, 1)];
      }
    };
  });
  const first = await cleanRun(page, "move the arm");
  expect(/^Done/.test(first.status), `first task: "${first.status}"`);
  const [before, after] = await page.evaluate(() => window.__late);
  expect(after === 1, `the late Escape did not set the interrupt flag (${before} -> ${after}): the check missed its moment`);
  await page.press("#say", "Escape");              // idle: nothing to interrupt
  const next = await cleanRun(page, "move the arm again");
  expect(/^Done/.test(next.status) && !next.asked.length, `next task: "${next.status}", asked: ${next.asked}`);
  return "flag left at 1 by the late Escape, cleared by the next task";
});

// 2. The Robot and Scene menus show what is loaded: locked while a task runs, and back on the loaded robot
// when a switch fails.
await check("2. Robot and Scene menus match the scene (locked while running; a failed switch reverts)", async (use) => {
  const page = use(await fresh({ routes: (c) => c.route(/agilex_piper\/.*\.stl/, (r) => r.fulfill({ status: 404, body: "not found" })) }));
  await ready(page);
  await useFakeOllama(page);
  await runTask(page, "move the arm");
  await until(page, () => /^(Thinking|Moving)/.test(document.getElementById("status").textContent), 30_000);
  const locked = await page.evaluate(() => document.getElementById("embodiment").disabled && document.getElementById("scene").disabled);
  expect(locked, "the menus can be changed while a task runs");
  await until(page, () => /^(Done|Error)/.test(document.getElementById("status").textContent), 60_000);
  const open = await page.evaluate(() => !document.getElementById("embodiment").disabled && !document.getElementById("scene").disabled);
  expect(open, "the menus stay locked after the task");
  await page.selectOption("#embodiment", "aloha");
  await until(page, () => window.__scene?.emb === "aloha" && /^Ready/.test(document.getElementById("status").textContent), 120_000);
  expect(await page.inputValue("#embodiment") === "aloha", "menu and scene disagree after a switch to ALOHA");
  // a robot whose files don't download: the page says which file, and the menu goes back to the loaded robot
  await page.selectOption("#embodiment", "piper");
  await until(page, () => /^Error/.test(document.getElementById("status").textContent), 60_000);
  const r = await page.evaluate(() => ({ menu: document.getElementById("embodiment").value, scene: window.__scene.emb,
    status: document.getElementById("status").textContent }));
  expect(/couldn't download .*\.stl \(404\)/.test(r.status), `status after a failed switch: "${r.status.slice(0, 200)}"`);
  expect(r.menu === r.scene, `menu shows "${r.menu}", scene has "${r.scene}"`);
  return `after the failed switch the menu shows "${r.menu}"`;
});

// 3. A robot file that fails on the first load: the fail panel names it and says to reload, whether the
// download fails (404) or the file arrives broken and the world can't be built (after the menus were filled).
for (const [how, reply] of [["404", { status: 404, body: "not found" }], ["a broken file", { status: 200, body: "this is not an STL file" }]]) {
  await check(`3. A Panda file that fails on first load (${how}) ends in the fail panel`, async (use) => {
    const page = use(await fresh({ routes: (c) => c.route(/franka_emika_panda\/assets\/link0\.stl/, (r) => r.fulfill(reply)) }));
    await until(page, () => !document.getElementById("fail").hidden, 120_000);
    await page.waitForTimeout(2000);                // nothing later may replace the cause with another error
    const r = await page.evaluate(() => ({ why: document.getElementById("fail-why").textContent, status: document.getElementById("status").textContent }));
    expect(/link0\.stl/.test(r.why), `fail panel: "${r.why.slice(0, 200)}"`);
    expect(!/NoneType|Traceback/.test(r.why + r.status), `status: "${r.status.slice(0, 200)}"`);
    if (how === "404") expect(/\(404\).*reload/i.test(r.why), `fail panel gives no way forward: "${r.why}"`);
    return `"${r.why.slice(0, 110)}"`;
  });
}

// 4. The relations on the scene belong to the scene: a robot or scene switch clears the last task's.
await check("4. Relations clear on a scene or robot switch", async (use) => {
  const page = use(await fresh());
  await ready(page);
  await runTask(page, "put the red cube on the blue cube");        // the mock model
  await until(page, () => /^(Done|Error)/.test(document.getElementById("status").textContent), 90_000);
  expect(/cube/.test(await page.textContent("#relations")), "no relations shown after the task");
  await page.selectOption("#scene", "kitchen");
  await until(page, () => window.__scene?.scene === "kitchen" && /^Ready/.test(document.getElementById("status").textContent), 120_000);
  const kitchen = await page.textContent("#relations");
  expect(!kitchen, `relations over the kitchen: "${kitchen}"`);
  await page.selectOption("#scene", "cubes");
  await until(page, () => window.__scene?.scene === "cubes" && /^Ready/.test(document.getElementById("status").textContent), 120_000);
  await runTask(page, "put the red cube on the blue cube");
  await until(page, () => /^(Done|Error)/.test(document.getElementById("status").textContent), 90_000);
  await page.selectOption("#embodiment", "aloha");
  await until(page, () => window.__scene?.emb === "aloha" && /^Ready/.test(document.getElementById("status").textContent), 120_000);
  const robot = await page.textContent("#relations");
  expect(!robot, `relations after a robot switch: "${robot}"`);
});

fake.close();
const failed = results.filter(([, ok]) => !ok);
console.log(`\n${results.length - failed.length}/${results.length} passed`);
process.exit(failed.length ? 1 : 0);

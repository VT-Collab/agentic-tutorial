// Headless runner for the browser showcase's Python: Pyodide + MuJoCo in Node, set up like the worker.
//   node run_py.mjs script.py          (from site/frontend/tests, after npm install)
import fs from "node:fs";
import path from "node:path";
import { loadPyodide } from "pyodide";
import loadMujoco from "@mujoco/mujoco";
import { createHost } from "../src/mj/sim_host.js";

const here = path.dirname(new URL(import.meta.url).pathname);
const PY = path.join(here, "../src/mj/py");
const ROBOTS = path.join(here, "../public/mujoco");

const host = createHost(await loadMujoco());
globalThis.simHost = host;
const py = await loadPyodide();
await py.loadPackage(["numpy"]);

const walk = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
  e.isDirectory() ? walk(path.join(dir, e.name)) : [path.join(dir, e.name)]);
for (const f of walk(PY).filter((f) => /\.(py|md)$/.test(f))) {
  const dst = "/home/pyodide/" + path.relative(PY, f);
  py.FS.mkdirTree(path.dirname(dst));
  py.FS.writeFile(dst, fs.readFileSync(f, "utf8"));
}
for (const robot of fs.readdirSync(ROBOTS).filter((d) => fs.statSync(path.join(ROBOTS, d)).isDirectory())) {
  for (const f of walk(path.join(ROBOTS, robot))) {
    const rel = path.relative(ROBOTS, f);
    if (f.endsWith(".xml")) {
      py.FS.mkdirTree("/mujoco/" + path.dirname(rel));
      py.FS.writeFile("/mujoco/" + rel, fs.readFileSync(f, "utf8"));
    } else if (/\.(stl|obj|msh|png)$/.test(f)) {
      host.addFile("robots/" + rel, new Uint8Array(fs.readFileSync(f)));
    }
  }
}
await py.runPythonAsync("import sys; sys.path.insert(0, '/home/pyodide')");
const t0 = Date.now();
await py.runPythonAsync(fs.readFileSync(process.argv[2], "utf8"));
console.log(`(ran in ${((Date.now() - t0) / 1000).toFixed(1)} s)`);

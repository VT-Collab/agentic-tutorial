// Runs tutorial cells (a .py file) headlessly: Pyodide + the tutorial runtime, no model.
//   node tutorial/run_tut.mjs tutorial/paper_cells.py      (from site/frontend/tests)
import { loadPyodide } from "pyodide";
import fs from "node:fs";
const events = [];
globalThis.postMessage = (s) => events.push(JSON.parse(s));
globalThis.stopRequested = false;
globalThis.llm = async () => { throw new Error("no model in tests"); };
const py = await loadPyodide();
await py.loadPackage(["numpy", "shapely", "micropip"]);
await py.pyimport("micropip").install("pymunk==7.3.1");
for (const f of ["pusht.py", "runtime.py"]) py.FS.writeFile(`/home/pyodide/${f}`, fs.readFileSync(new URL(`../../src/tutorial/${f}`, import.meta.url), "utf8"));
await py.runPythonAsync("import sys; sys.path.insert(0, '/home/pyodide')\nfrom runtime import *");     // as worker.js does
try {
  await py.runPythonAsync(fs.readFileSync(process.argv[2], "utf8"));
} catch (e) {
  console.log("PYTHON ERROR:\n" + String(e.message).split("\n").slice(-12).join("\n"));
  process.exitCode = 1;
}
const c = {}; for (const e of events) c[e.type] = (c[e.type] || 0) + 1;
console.log("events", c);

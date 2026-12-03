// The page's "Download script", from the original cells: prints the exported .py.
//   node tutorial/export.mjs > tutorial.py      (from site/frontend/tests)
// With --steps: Steps 1-6 only (sections 1-3, without the cells that just print), the repo's agentic_policy.py.
//   node tutorial/export.mjs --steps > ../../../agentic_policy.py
import fs from "node:fs";
import { buildScript } from "../../src/tutorial/script.js";

const page = fs.readFileSync(new URL("../../tutorial/index.html", import.meta.url), "utf8");
const byId = {}, parts = [];
let section = "";
const re = /<h2><span>(\d+)<\/span>\s*([^<]*)<\/h2>|<section[^>]*>|<div class="cell([^"]*)"([^>]*)>(?:<script type="text\/x-python">\n([\s\S]*?)<\/script>)?<\/div>/g;
let diy = false;
for (const m of page.matchAll(re)) {
  if (m[1]) { section = `${m[1]} ${m[2].trim()}`; continue; }
  if (m[0].startsWith("<section")) { diy = m[0].includes('id="diy"'); continue; }
  const cls = m[3], attrs = Object.fromEntries([...m[4].matchAll(/data-(\w+)="([^"]*)"/g)].map((a) => [a[1], a[2]]));
  let code = (m[5] || "").replace(/\s+$/, "");
  if (attrs.restore) code = attrs.restore.split(/\s+/).map((id) => byId[id]).join("\n\n");
  if (attrs.id) byId[attrs.id] = code;
  if (diy || cls.includes("optional")) continue;
  parts.push({ section, code, local: cls.includes("local") });
}

const STEPS = `"""Agentic policies on Push-T: Steps 1 to 6 of the tutorial, the paper's code in one script.
https://agenticpolicies.org/tutorial/

Setup (Python 3.12):
    pip install gym-pusht==0.1.8 imageio==2.38.2
    pip install torch==2.15.0 transformers==5.23.0
Run: python agentic_policy.py    (prints each decision, saves agentic_policy.gif)

Another model: set MODEL to a chat model on Hugging Face that writes tool calls
(e.g. "Qwen/Qwen3-4B"). For a model behind an API (OpenAI-compatible, Ollama),
rewrite pi() alone: it gets the task, the prompt, the context and the tools,
and returns the model's text. execute() runs the JSON tool call in that text.
"""
`;
if (process.argv[2] === "--steps") {
  // the paper's numbering: the page splits its Section 2 (Implementing an Agentic Policy) into Sections 2 and 3
  const paper = { 3: "2 Implementing an Agentic Policy" };
  const steps = parts.filter((p) => Number(p.section.split(" ")[0]) <= 3 && !p.local)
    .map((p) => ({ ...p, section: paper[p.section.split(" ")[0]] ?? p.section }));
  process.stdout.write(buildScript(steps).replace(/^"""[\s\S]*?"""\n/, STEPS));
} else {
  process.stdout.write(buildScript(parts));
}

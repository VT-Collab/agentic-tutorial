// The page's "Download script", from the original cells: prints the exported .py.
//   node tutorial/export.mjs > tutorial.py      (from site/frontend/tests)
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
  parts.push({ section, code });
}
process.stdout.write(buildScript(parts));

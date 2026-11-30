"""Write the tutorial page's Python cells, in order, to one script for run_tut.mjs.
Restore cells get the code of the cells they name; in Push-A the worked solution replaces the reader's
skeleton; the model is the stand-in.
    python3 page_cells.py > /tmp/cells.py"""
import re
from pathlib import Path

page = (Path(__file__).parents[2] / "tutorial" / "index.html").read_text()
byid, out = {}, []
for attrs, code in re.findall(r'<div class="cell[^"]*"([^>]*)>(?:<script type="text/x-python">\n(.*?)</script>)?</div>', page, re.S):
    a = dict(re.findall(r'data-(\w+)="([^"]*)"', attrs))
    if "restore" in a:
        code = "\n\n".join(byid[i] for i in a["restore"].split())
        out.append(f"print('=== {a['scope']}')\n" + code)
        continue
    if "id" in a:
        byid[a["id"]] = code
    if "Describe what this tool does" in code:
        continue
    out.append(re.sub(r'^MODEL(\s*)=\s*\S+', r'MODEL\1= STAND_IN', code, flags=re.M))
print("\n# ----\n".join(out))

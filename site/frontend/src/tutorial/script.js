// The page's cells as one Python script that runs outside the browser, with the paper's packages.
// parts: [{ section, code }] in page order. The browser-only pieces are swapped back: the model runs with
// transformers, pi is a plain function, and runtime's helpers come from torch and transformers.
const HEADER = `"""The agentic-policies tutorial, exported from the tutorial page with your edits.

Setup (Python 3.12):
    pip install gym-pusht==0.1.8 imageio==2.38.2
    pip install torch==2.15.0 transformers==5.23.0
Then: python agentic_policy_tutorial.py
"""

# ---- What the page provides, with the paper's libraries ----------------------
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"    # render without a display
import torch
from torch import manual_seed
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import get_json_schema as tool_schema

MODEL_ID = "MultiverseComputingCAI/LittleLamb-ToolCalling"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
model = model.to("cuda" if torch.cuda.is_available() else "cpu")

# The page's generate(): one model call, with the tool descriptions added by the tokenizer.
def generate(name, messages, tools=None, enable_thinking=False, max_new_tokens=64,
             temperature=0.7, top_p=0.8, top_k=20):
    x = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True,
        enable_thinking=enable_thinking, return_dict=True, return_tensors="pt")
    x = x.to(model.device)
    y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=True,
                       temperature=temperature, top_p=top_p, top_k=top_k)
    return tokenizer.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
`;

export function buildScript(parts) {
  const out = [HEADER];
  let section = null;
  for (const { section: s, code } of parts) {
    if (s !== section) {
      section = s;
      out.push(`\n# ${`---- ${s} `.padEnd(78, "-")}`);
    }
    out.push(code
      .replace(/^from runtime import .*\n?/gm, "")
      .replace(/^MODEL(\s*)=\s*.*$/m, "MODEL$1= MODEL_ID")
      .replace(/\basync def /g, "def ")
      .replace(/\bawait /g, "")
      .trimEnd() + "\n");
  }
  return out.join("\n");
}

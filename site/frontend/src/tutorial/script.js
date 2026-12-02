// The page's cells as one Python script that runs outside the browser, with the paper's packages. The cells
// are the paper's code, so they go in as they are; each episode after the first starts from a fresh
// simulator and seed, as the page does (and as running the script again would).
const HEADER = `"""The agentic-policies tutorial, exported from the tutorial page with your edits.

Setup (Python 3.12):
    pip install gym-pusht==0.1.8 imageio==2.38.2
    pip install torch==2.15.0 transformers==5.23.0
Then: python agentic_policy_tutorial.py
"""
`;
const NEW_EPISODE = "sim.reset(seed=SEED); frames = [sim.render()]; torch.manual_seed(SEED)    # a new episode\n\n";

// parts: [{ section, code, episode }] in page order
export function buildScript(parts) {
  const out = [HEADER];
  let section = null, episodes = 0;
  for (const { section: s, code, episode } of parts) {
    if (s !== section) {
      section = s;
      out.push(`\n# ${`---- ${s} `.padEnd(78, "-")}`);
    }
    out.push((episode && episodes++ ? NEW_EPISODE : "") + code.trimEnd() + "\n");
  }
  return out.join("\n");
}

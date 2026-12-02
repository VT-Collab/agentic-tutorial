# Agentic policies playground

Public site where visitors pick an embodiment, a scene and a method (TrajGen, MEMO, DROC,
MEMO-agentic, opencode agent, ...), give a task, watch it run in simulation, and interrupt
or correct it mid-run.

## Architecture

```
browser (three.js + vanilla JS, Vite)
   │  WebSocket /ws  (scene once, then link poses at 30 Hz; logs; review/ask prompts)
   ▼
backend (FastAPI)  ── one worker *process* per visitor, capped by MAX_SESSIONS (rest queue)
   │                  worker = headless PyBullet world + robot API + policy + sandboxed exec
   ▼
LLM_BASE_URL (OpenAI-compatible)
   dev:  mock (no model) | ollama | llama-server on the laptop
   both: llm-relay container (holds the key) ─► VT ARC hosted API (gpt-oss-120b, DeepSeek-V4.1-Flash, GLM-5.3)
```

- Physics runs on the server and the browser only renders. The backend sends each body's
  visual shapes (primitives + mesh URLs) taken from PyBullet, so a new URDF needs no frontend work.
- Corrections: `interrupt` (stops the robot at the next physics step), free-text `say` at any
  time, and review windows (MEMO-style: silence = approval after N s). Every method sees
  the same human channel, so they can be compared directly.
- Methods implement one interface (`policies/base.py`): `run(task, robot, human, llm, log)`.
- opencode agent: per session `opencode run` with the robot exposed as an MCP server over
  HTTP from the worker. Heavier, so its concurrency is capped separately.

## Security (public site that runs LLM-written code)
- The worker process is the boundary: non-root, rlimits (memory, CPU), no secrets in env,
  restricted builtins in exec. The restricted builtins only stop accidents; the real limits come from the container.
- Prod: backend container read-only rootfs, internal network only reaches the gateway,
  gateway holds the API keys and rate-limits per session. Caddy terminates TLS.
- Per-session skillbooks by default. A shared skillbook is opt-in and read-only to visitors.

## Paper figures, v15 (2026-12-02)
Data: claude_work/paper_figures/data = paper_check runs/gpu (the manuscript's code boxes, all 21 identical to v15, run locally in paper-check on the laptop GPU).
- [x] Fig 3 (episode): actions in the code font (LM Mono, as \texttt)
- [x] Fig 4 (keep-out): seed 0 (Dylan's local run fails on seed 0 too; rerun 2026-12-02 reproduces it), code font, waypoints, less text
- [x] Site: browser (CPU) seed 0 misses the region in the keep-out loop but matches the paper in the stop loop, so keep-out stays SEED = 22 (text says the paper uses 0), stop is SEED = 0. Built, not committed.
- [x] Fig 5 (showcase): tools panel as vector text, nothing cut off
- [x] export pdf/svg to for_overleaf, paste-guide entry
- [ ] Ben: upload (paste guide 11), pick episode.pdf or alternatives/episode_waypoints.pdf

## Link preview and SEO (2026-12-02)
- [x] img/preview.png (1200x630, showcase image + title); Open Graph / Twitter tags on all three pages (absolute URLs)
- [x] Titles (<= 60 chars) and descriptions (<= 160) per page with the search terms (agentic policies, LLM/VLM robot
      control, tool calling, MuJoCo); canonical; robots max-image-preview:large; author
- [x] JSON-LD: home = WebSite + LearningResource (authors, labs, NSF, teaches) + SoftwareSourceCode; tutorial =
      LearningResource/TechArticle + breadcrumb; showcase = WebApplication + breadcrumb
- [x] Home: h1 "Agentic Policies: A Tutorial", eyebrow = the preview's line, "What is an agentic policy?" paragraph,
      image sizes; no service worker on home (no reload on a first visit); sitemap.xml with lastmod
- [ ] Push, then check the Slack unfurl (Slack caches old unfurls for a while)
- [ ] Ben/Dylan: Google Search Console for collab.me.vt.edu (submit agentic-tutorial/sitemap.xml); GitHub repo
      description, website link and topics; link the site from the arXiv abstract and the lab pages

## Slack round 2 (2026-12-02)
- [x] Loading from the cache was announced as "Downloading" (Dylan, Brave): now "Loading ... from this browser: N%";
      the model card says "It's stored in this browser" when it is
- [x] Homepage footer: "Questions or issues? Contact benc00@vt.edu"; NSF logo (from Ben's prelim slides; the official
      file is behind a license on mediahub.nsf.gov) linking to award 2337884, "Funded in part by the U.S. National
      Science Foundation, grant #2337884" (NSF: spell out the name on first mention)
- [x] Safety section on seed 22 (website): a setup cell per scope (hazard, stop) re-seeds and resets
      Browser CPU: hazard run = the GPU run up to the violation (clearances 53, 31, 32, -18, -32, 17), then 17
      decisions, 0.97; stop run diverges at decision 2, never enters, completes (19 decisions); report correct
- [x] Safety example on seed 22 (paper): paste guide 4-8 (numbers from paper_check runs/gpu seed22; v12 policy code
      = v14), keep-out figure redrawn (decisions 2-4 of the hazard run; stop run in a line below), seed-0 copy kept
- [x] GitHub: agentic_policy.py at the root (Steps 1-6, from the page's cells: tests/tutorial/export.mjs --steps),
      README points to it first. Ran it on the CPU with the pinned packages: 13 decisions, coverage 0.93
- [x] Commit and push (Ben: yes)

## Slack round (2026-12-01, evening)
Simon (Firefox, macOS): "Error in input stream" while LittleLamb downloads; each re-run downloads 1.5 GB again.
Likely cause: coi-serviceworker relayed the download, and Firefox can stop a worker mid-stream.
- [x] coi-serviceworker: cross-origin CORS requests bypass the worker (they pass COEP as they are)
- [x] tjs_worker: weights in 64 MB pieces with HTTP ranges, each cached as it lands; retries and re-runs resume
- [x] models.js: "input stream" errors are retried
- [x] Push-A sentence: "once you have programmed observe, T, and rho" (Dylan)
- [x] Intro note under the model card: full-size text in an orange-edged box, not muted (Dylan: read as a footnote)
- [x] Tests (LittleLamb CPU, fresh profiles): Chromium reload at 31% resumed at 471 MB, then the Step 6 loop ran
      (14 decisions, coverage 0.92); Firefox 161 download + same episode (14, 0.92); Firefox restart: from cache, no download
- [x] Load the model from a folder (Simon asked): "Have the model files?" under the model card. models.importFolder
      copies an `hf download` folder into the caches the libraries read (transformers-cache; webllm/config +
      webllm/model), keyed by the URLs they would download. Checks: LittleLamb model.onnx size = pinned; Qwen config
      (qwen3, 2560 hidden, q4f16/q4f32) and every shard's size from tensor-cache.json; q4f16 refused without
      shader-f16. WebLLM now uses q4f32 if that is the one cached. Commands shown on the page are the tested ones.
- [x] Tests (Chromium, fresh profile): LittleLamb folder -> stored in 3 s, loaded with no download, Step 6 = 14
      decisions, 0.92; q4f16 folder refused on a GPU without shader-f16; folder without config.json refused
- [x] Qwen3-4B q4f32 folder: stored in 4 s, loaded onto WebGPU from the cache with no download. Generation not
      checked: headless Chromium here has only a software GPU (SwiftShader), too slow for a 4B model

## Tutorial code = paper code (2026-12-01)
Why they differed: the browser can't run torch/transformers, so the page used runtime.generate (async, awaited),
plus page-only lines (sim.reset per episode cell, sim.keep_out, T re-bound) and a split runtime cell.
- [x] runtime.py: stand-in torch and transformers modules (tokenizer/model/generate/decode/manual_seed) on the page's
      model; synchronous model calls (worker blocks on a SharedArrayBuffer, page writes the reply; Stop via the buffer)
- [x] Cells = the paper's code blocks verbatim (v14); page logic re-runs setup + model cells before an episode cell;
      keep-out drawn when observe reports clearance; "rest of Step 4" folded cell after the second rotate_block
- [x] Site-only cells (first decision, loops in later sections, Push-A) in the same synchronous style
- [x] Download script = the cells as written (+ a reset line before each later episode); Step 1 text updated
- [x] Checks: all 18 code blocks of v14 verbatim on the page (3 output listings shown live instead); cells run in
      Python with a fake js (all sections); browser: bridge error path, Run all with the stand-in (no errors, 6
      episodes), LittleLamb CPU through the bridge: 14 decisions, coverage 0.92 (paper GPU: 11, 0.98)

## Site round 3 (2026-12-01)
- [x] Home: cards are the links (no Start/Open/GitHub lines); no "Run it on your machine"; no diagram image;
      top buttons = arXiv, Collab, TEA Lab
- [x] Tutorial: side nav (sections, subsections, steps; sticky; current part highlighted; green once all its cells
      ran since their last edit); Home at the top of the nav, fixed in the corner below 1250 px
- [x] Showcase: re-vendored every robot at <= 8000 faces per mesh (was 2000; 19 -> 39 MB, G1 14 MB) and the viewer
      uses crease-angle normals (30 deg) instead of smoothing every shared vertex. Tests 35 pass
- [ ] arXiv button: needs the paper's arXiv ID (shows "arXiv (soon)" until then)

Paper: Ben did not take the [H] figure fix (v14 stays as is).

## Dylan's comments (2026-12-01)
Site (built into docs/, not committed yet):
- [x] Look: GitHub dark palette (#0d1117 / #161b22 / #30363d / #e6edf3) with Palatino and the orange accent; radii <= 6 px;
      dark 3D backdrop, dark Push-T arena, GitHub-dark editor colours; logos on light plates
- [x] Copy button on every code cell, the pseudocode and the sources
- [x] Run says what a cell defined ("Ran. Defines TOL, observe, complete."); an edit marks later cells to run again
- [x] "Your Turn: Push-A" moved to the end (section 7); intro says so
- [x] Section titles in Title Case
- [x] Home button on the tutorial and showcase; the paper's block diagram (recoloured, text as paths) replaces the
      homepage loop; new showcase card image (ALOHA, dark)
Paper (claude_work/paste_guide.md, figures in claude_work/for_overleaf):
- [x] Fig 1: labels beside the objects, panels 12 pt apart, larger Start/End, "11 decisions, goal coverage 0.98" inside
- [x] Fig 3 and 4: "decision k = n," / "action call(args)" under each panel; Fig 3 caption explains k = 9 and k = 10
- [x] Fig 4 placed after the stop example and cited there (and where the region is introduced)
- [x] Optional orange links: entry 12
- [x] v13 checked: it has the first-round figures/captions; Section 6 typos fixed by Dylan. paste_guide.md rewritten
      against v13 (replace figures, two captions, move Figure 4 after Code 20 and cite it there); Figure 5
      recaptured in the dark theme. Test build: claude_work/v13_with_new_figures.pdf
- [ ] Figure 5's tools panel prints at ~5 pt: crop it to a few tools at a larger size, or redraw it as text (ask Ben)

## Paper figures (planned 2026-11-30; made 2026-11-30)
- [x] Four figures as SVG + PDF (Palatino embedded) in claude_work/paper_figures (make_figs.py, from the GPU traces
      copied to data/ and showcase screenshots in img/); Overleaf layout in claude_work/for_overleaf;
      claude_work/paste_guide.md has the figure environments, captions, the site link and the Section 6 typos.
- [ ] Ben pastes and checks; the remaining text edits below (GPU, docstring claims, 63 of 72, Code/ docstrings,
      load_memory) are not drafted yet
Ben: all four figures, short captions, keep a paste guide (claude_work/paste_guide.md) of every insertion and text
change; he edits the .tex himself. Figures as editable SVG (Palatino, orange accent) + PDF for LaTeX.
1. fig:front (Introduction cites it; undefined in the .tex): Push-T seed 0 start, labelled robot / T-block / goal;
   maybe a second panel with the finished state.
2. Seed-0 episode (Step 6): ~6 panels from the paper's own run (claude_work/paper_check/runs/gpu/base/seed00 in the
   ex-arc worktree: 11 decisions, 0.98), robot path per panel, tool call underneath. NOT the browser run in
   claude_work/paper_figures/pusht_seed0 (a different episode).
3. Keep-out (Section 5): region on the arena; block 27 px inside after the first rotation (centre of mass outside);
   the stop variant ending there. Seed 0, paper's run (runs/gpu/hazard and stop_report).
4. Try it yourself (Section 6): 2x2 robots from the finished showcase + one screenshot with the tools panel open.
   Caption: site URL (collab.me.vt.edu/agentic-tutorial/) and the pip install line; fills both "link to come".
Text edits for the paste guide: the two links; runs used a CUDA GPU; soften prose around the tool docstrings'
claims (push "within 15 px" holds 58%, rotate shift ~13 px not 45); "63 of 72" raw-record reports have no printed
code; Code/ docstrings name files not in the zip; memory script's load_memory differs from the .tex; Section 6
typos ("thee model", "though connected devices in found", "Projects like ... lets", "its designs" -> "it designs",
"what to house"). Details: claude_work/paper_check/results_gpu.md (ex-arc worktree).

## More robots in the MuJoCo showcase (2026-11-30)
Ben picked: bimanual (Piper x2, YAM x2, ALOHA) and G1 + mobile kitchen. Each robot: vendored from Menagerie
@370c43965323 (licenses ok), an Embodiment, and a scripted pick-and-place test (cubes and sort) locally
(code/tests) before the site. Same code in the browser and the package.
- [x] Vendored agilex_piper, i2rt_yam, aloha, unitree_g1, stanford_tidybot (~19 MB; the worker should fetch per robot)
- [x] Bimanual Piper, YAM, ALOHA: scripted pick-and-place passes in cubes and sort (code/tests, 18 pass). Fixes that
      also help the Panda and the browser: stiff arm actuators (kp 1500, dampratio 1; Menagerie kp 10-80 lagged
      2-3 cm), slow straight-down approach (0.1 m/s), IK continues along a path (no seed search unless > 2 cm),
      IK error counts orientation (0.02 m/rad, host.py and sim_host.js), best_down_quat keeps the nearer flip,
      robot root position from the compiled model, XML includes inlined, host passes only used robots' meshes
- [x] Showcase = the paper's agentic policy only (arm/policies/agentic.py): tools get_scene, move_to, top_grasp,
      open/close_gripper, execute(code), ask_human, done, stop; "Save skills" adds save_skill and every saved skill
      becomes a tool (and a function in execute). Tool calls in Qwen's text format, parsed like the paper's runtime.
      The scene's panel shows Tools / Robot API / Skills (delete one or all). MEMO, DROC, TrajGen, the skillbook and
      the MEMO-agentic tools removed from the package and the site; scripted kept for tests. CLI: --skills, several
      tasks per session. Mock plays the policy (execute, save_skill, reuse). Worker fetches robot files per robot.
      Tests 19 pass; browser: YAM saved put_on in task 1 and called it as a tool in task 2.
- [x] G1 with hands at the table: pelvis fixed (free joint dropped), hands attach what they close on (no finger
      contact; hand subtree doesn't collide), per-arm shoulder as its base. cubes and sort pass.
- [x] Kitchen in MuJoCo (arm/sim/kitchen.py, same sizes as the PyBullet one): oven (bottom hinge), top drawer,
      cabinet, microwave, fridge as hinge/slide units; island, counter, back wall; coloured primitives for the YCB
      objects. A handle grasp is a connect (ball joint) at the tool point, so the gripper keeps its orientation
      while the door turns (host.weld got a point argument, py and js). Base: x/y/yaw position actuators, BFS path
      on a 5 cm grid (only geometry below the base's height counts), go_to parks in front (beside swinging doors,
      15 cm in from a counter edge, clear of things on it; the holding arm faces the target).
      TidyBot: Kinova on a 0.4 m riser (from the stock 0.335 m mount it can't point down at a 0.9 m counter),
      home pose 0.35 m ahead at 1 m. G1: planar joints instead of the free joint, leg swing while driving.
      Mobile drawers open by backing the base up. Tall objects are grasped 3.5 cm below the top.
      Agentic policy in the kitchen: go_to tool, prompt says kitchen/floor. Mock opens units.
      Geometry changed from the PyBullet kitchen so both robots can open everything: a wall oven in a tall unit
      (door 0.72-1.24 m, handle 1.16 m; the G1 can't reach below ~0.7 m), a 0.4 m cabinet (a 0.6 m door swung
      into TidyBot's base) with a 0.7 m drawer unit, island 0.25 m further back (TidyBot backs up to pull the
      drawer). Beside a narrow low door the base parks clear of its sweep; a swung door blocks only its slab
      in path planning. The gripper approaches a handle along the line from the base (<= 60 deg off the front).
      move_tcp: if the straight line leaves the IK branch but the goal solves, finish in joint space.
      go_to tucks free arms before driving.
      Results (fresh world, mock or scripted): TidyBot and G1 each 5/5 pick-place and open drawer, cabinet,
      fridge, oven, microwave. Chained in one session, open doors/drawers can block a later stance (e.g. the
      open drawer under the coffee can). Tests: 35 pass.
- [x] Site: kitchen in the scene picker (TidyBot, G1); docs rebuilt; Pages-style test: mock runs apple->bowl
      and the drawer on TidyBot, the fridge on G1
- [ ] Screenshots for the paper (with the figures below)

## main = static site + Python package (2026-11-30)
`code/` is a pip package, `agentic-policies` (import agentic_policies), linked from the homepage.
- [x] Browser engine moved to code/agentic_policies/arm; robot files to arm/assets/mujoco; the site loads both from
      code/ (Vite alias @code, public/mujoco symlink, compose mounts ../code at /code)
- [x] arm/sim/host.py: Python port of sim_host.js on mujoco==3.17.0; world.py runs unchanged in both
- [x] Core: models.py (mock, hf:, ollama:, openrouter:, openai:; tool calls always come back as <tool_call> text),
      tools.py (docstring -> schema), policy.py (AgenticPolicy: the paper's loop, retrieve/warn hooks, stop)
- [x] pusht.py: the paper's harness on gym-pusht, variants base/structured/rotate-below/memory/keep-out/stop; CLI
- [x] arm/run.py: local runner (terminal corrections, MuJoCo viewer); CLI `agentic-policies arm`
- [x] Tests: code/tests 10 pass (mock). `agentic-policies pusht --seed 0` with LittleLamb on GPU = the paper's
      seed-0 run call for call (11 calls, 0.98). Fresh non-editable install in python:3.12-slim: CLI runs, assets ship
- [x] Site checked as Pages serves it (showcase runs the package's Python); dev server serves code/ too
- [x] Homepage: hero, loop, three cards with images (Push-T start, MuJoCo showcase, terminal), install block, logos
- [ ] Push main; Ben: Pages from main /docs; a LICENSE for the repo/package (none yet)

## Branch static (2026-11-30): GitHub Pages, no backend
Worktree ../agentic-policies-static. Everything runs in the visitor's browser: tutorial (Pyodide), showcase on the
MuJoCo engine (Panda; cubes and sort scenes; MEMO, DROC, TrajGen, scripted), models from models.js (Qwen3-4B on
WebGPU, Sign in with OpenRouter, local Ollama). Removed: site/backend (PyBullet, MEMO-agentic/opencode, the other
robots and the kitchen), prod compose, Caddy, the showcase's WebSocket mode.
Served from ./docs by GitHub Pages at https://collab.me.vt.edu/agentic-tutorial/ (org site VT-Collab/vt-collab.github.io).
- [x] Build to ./docs with base /agentic-tutorial/ (vite.config.js); relative page links; robot files via BASE_URL
- [x] Cross-origin isolation on Pages: public/coi-serviceworker.js (MIT, v0.1.7), first script in each page
- [x] .nojekyll; package-lock.json; compose project `agentic-tutorial` (own subnet, so it can run beside ex-arc)
- [x] Checked as Pages serves it (python http.server, no COOP/COEP): home, tutorial (stand-in), showcase MEMO/mock
      Done; all three pages crossOriginIsolated; no failed requests
- [ ] Ben: commit docs/, push `static`, then repo Settings > Pages > Deploy from branch `static`, folder /docs
- [ ] Rebuild docs/ after every frontend change (site/README.md has the command)
- [ ] More robots in the browser showcase (Phase 3), an in-browser MEMO-agentic (Phase 2)

## Branch ex-arc (2026-11-30): no ARC, models from the visitor's browser
The server holds no keys and calls no model. Every model request goes over the session's WebSocket to the page,
which runs it and streams back OpenAI-format chunks. Providers, all in the browser:
Qwen3-4B on WebGPU (WebLLM), "Sign in with OpenRouter" (OAuth PKCE; CORS ok; billed to the visitor; free models
too), and the visitor's local Ollama (cloud models after `ollama signin`; needs OLLAMA_ORIGINS for a deployed origin).
ollama.com itself can't be used from a page: no OAuth for third-party sites, and its API refuses CORS preflights.
- [x] Backend: BrowserLLM + bridge (llm/bridge.py; worker <-> WS), llm_request/llm_chunk/llm_done/llm_error/llm_cancel
- [x] opencode proxy over the bridge (passthrough, tools included; merges chunks for stream: false); MEMO-agentic
      refuses models without tool calls (WebLLM)
- [x] models.js: stream() for webllm / openrouter / ollama; OpenRouter PKCE sign-in (key in localStorage); Ollama
      models + capabilities; chat() takes remote models too (tutorial and MuJoCo path)
- [x] Showcase UI: model groups (No model / GPU / OpenRouter / Your Ollama), sign in/out, "Use local Ollama",
      "Other OpenRouter model…"; start sends vision/tools; answers llm_request, aborts on llm_cancel
- [x] Removed llm_relay.py, ARC sbatch, relay services, LLM_* env, openai dependency
- [x] Tests: backend 58 pass (test_bridge.py: bridge, errors, stop -> cancel, proxy tool-call merge, WS episode
      with the test as the page). Browser: mock Done; Qwen3-4B WebGPU TrajGen ran (picked up, didn't place);
      Ollama qwen3:8b TrajGen ran; MEMO-agentic made a real tool call through the proxy, then answered in prose
- [ ] Ben: try Sign in with OpenRouter (couldn't test headless without your account), then one episode each with
      gpt-oss-120b, DeepSeek-V4.1-Flash (vision) and a free model
- [ ] Static hosting (GitHub Pages) for tutorial + MuJoCo showcase: OpenRouter works there as is; add coi-serviceworker
- Dev: `docker compose up --remove-orphans` drops the old llm-relay container; ARC lines in site/.env can go

## Phases

### Site structure (2026-11-13)
- [x] `/` home (two cards + loop diagram), `/showcase` (the playground), `/tutorial` (notebook). Vite multi-page.
- [x] `/tutorial` (2026-11-16, replaced the earlier toy-table notebook and its `/api/tutorial` ARC endpoint): the
      paper's section 4 Push-T example, built step by step. Runs entirely in the visitor's browser; no backend.
      Pyodide 314.0.7 in a module worker (Chrome 157 rejects importScripts of 314's classic loader) + pymunk 7.3.1 wheel
      from PyPI + `src/tutorial/pusht.py` (gym-pusht 0.1.8 port: same physics and seeded start poses; matches real
      gym-pusht step for step). Setup, simulator, motion and model plumbing live in `runtime.py`; learners fill in
      observe(), a skill guard, a tool description and the loop (the Colab notebook's), with checks, hints, answers
      and a harness checklist. MAX_TURNS 40.
- [x] /tutorial rewritten (2026-11-18) to follow the paper (sections 1-3, paper's Steps 1-7 and its code from
      `Code/paper_example_local.py`: pi(tau, rho, h, tools), docstring tools, T, execute, h). No exercises; setup
      cells folded; running a cell runs unrun cells above it. `runtime.py` = browser plumbing only (generate,
      tool_schema like transformers' get_json_schema, show_episode, stand-in). Section 4 "Your turn: Push-A":
      `PushTEnv(shape="A")`; reader writes the harness; folded worked solution. Checked: done's description
      matches the paper byte for byte; first action and context match the paper's examples; stand-in solves T
      (0.91) and A with the worked solution (0.91). Test: `python3 tests/tutorial/page_cells.py > c.py`, then
      `node tutorial/run_tut.mjs c.py` from site/frontend/tests (node:22).
      BUDGET = 40 (paper: 25). Coverage now merges the block's pieces (the A's overlap).
- [x] Models (`src/tutorial/models_config.js`): Qwen3-4B via WebLLM 0.2.87 (WebGPU, 2.3 GB); LittleLamb-0.3B
      (ONNX export, pinned commit) via Transformers.js 4.3.2 on WebGPU (330 MB) or CPU (380 MB, ~12 s per decision,
      single-threaded); stand-in without a model. Prompts use Qwen3's chat template (same for both). Downloads retry.
- [x] Matches `NanoAgenticPolicy.ipynb`: replaying its 18 tool calls gives the same 452 frames; arena drawn like
      gym-pusht's renderer (colors, outline, cross); animations 4-6x the GIF's 10 fps.
- [x] /tutorial synced to manuscript v12 (2026-11-30): Steps 1-6 are the paper's code (scripted policy dropped);
      runtime.py shims gymnasium/gym_pusht/imageio so those lines run as printed; deviations: async pi + await,
      MODEL from the menu, a reset line atop each loop, Step 6 split into execute + loop. Sections 5-7 = the
      paper's challenge code (structured tool, rotate from below, memory, keep-out + stop + report). Each section
      starts with a read-only "restore" cell (re-runs the paper's Steps 2, 4, 5, 6a); running a cell only runs
      unrun cells of its own section plus base definitions. Stand-in passes every cell (page_cells.py + run_tut.mjs,
      node 18 works). Backup of the old page: claude_work/tutorial_backup_2026-11-30/
- [x] (fixed: fp32) LittleLamb q4f16 (WebGPU) often writes two tool calls per reply -> execute's JSON parse fails; the q8 CPU build
      solved seed 0 (20 decisions, 0.95). Consider fp16 on WebGPU to match the paper's fp32 model
- [x] 2026-11-30 follow-up (fp32, seeding, verify paper)
  - [x] LittleLamb fp32 ONNX (model.onnx, 1.5 GB) on GPU and CPU
  - [x] Transformers.js 4.3.2 ignores top_p (TopPLogitsWarper unused): own top-k/top-p processor in tjs_worker
  - [x] Seeded sampling: runtime.manual_seed(SEED) (Step 3, and atop each loop) -> random.seed in the worker,
        seed on WebLLM's first request. Reproducible on the page (checked), but not the paper's torch stream
  - [x] Every page section run with fp32 LittleLamb on WebGPU: all end with done (stop: 2 decisions, -27 px)
  - [x] Paper's Python code, pinned versions, in docker (claude_work/paper_check/, results_gpu.md): reproduces
  - [x] Re-render seed-0 figures from the fp32 seeded page
  - [x] Run all (skips Your turn; CPU models confirm first, ~60 decisions x 5.3 s measured) and Run section buttons
  - [x] Seed-0 start pose + legend before anything runs; log shows name(arg=...) and tags refused/error
  - [x] Edits kept in localStorage per cell (key includes a hash of the original), Reset all edits
  - [x] Download script (src/tutorial/script.js): page cells minus Your turn, async/await removed, model via
        transformers. tests/tutorial/export.mjs prints it; ran in the paper-check image: all sections end with the
        model, the base episode equals the paper's seed-0 run call for call
  - 8-bit CPU model tried and dropped: 4.3 s vs 5.3 s per decision, and it fails seed 0
  - Laptop limit: one LittleLamb at a time on the GPU. 4 docker runs + the browser model froze the laptop
- [x] Paper figures in claude_work/paper_figures/ (pusht_seed0: SVG+PNG from a LittleLamb-CPU run; showcase: PNGs)
- [x] (manuscript v12 is fine; gym-pusht 0.1.8 pins pymunk<7) Paper/notebook fixes spotted while porting: the paper's `observe()` is missing two closing parens; `push_block`
      relies on pymunk 6 (`segment_query` misses return alpha 1.0; pymunk 7 returns None)
- [ ] Colab link (`COLAB_URL` in `src/tutorial/tt.js`)
- [ ] CPU speed: COOP/COEP headers would let the WASM backend use threads
- [ ] LittleLamb ONNX is a third-party export; convert and host under VT-Collab if it should stay
- [ ] Advisor review of tutorial wording vs the paper; the paper's example boxes can reuse these cells
- [ ] Self-host Pyodide instead of jsDelivr if the site must work without third-party CDNs

### Browser showcase (started 2026-11-16): no server
Goal: the showcase runs entirely in the visitor's browser, so the site can be static (GitHub Pages) with no VPS.
(a) MuJoCo instead of PyBullet, (b) MEMO-agentic as our own agent loop with opencode's tools, (c) evaluate Qwen3-4B.

Design
- One worker per visitor: Pyodide (Python 3.14) + MuJoCo WASM (`@mujoco/mujoco` 3.17.0, official). Python calls
  MuJoCo synchronously through `js`. The existing policies, memory, sandbox and agent tools move over nearly as-is;
  the PyBullet `World` is replaced by a MuJoCo `World` with the same public API.
- Robots from MuJoCo Menagerie, pinned commit 370c43965323: franka_emika_panda, kuka_iiwa_14, ufactory_xarm7
  (replaces xArm6), agilex_piper, i2rt_yam, unitree_g1, stanford_tidybot (replaces mobile Panda). Bimanual = two
  instances. Check each robot's license and keep it next to its files.
- Model calls become `await` (the browser can't block); the human channel (review windows, corrections) too.
- Same message protocol as today (scene/frame/log/status/...), over postMessage instead of a WebSocket, so the
  showcase UI and viewer change little.
- Interrupts need SharedArrayBuffer -> cross-origin isolation (COOP/COEP). GitHub Pages can't set headers; use a
  service worker shim (coi-serviceworker) or Cloudflare Pages. Also enables MuJoCo MT and threaded ORT on CPU.

Phase 1, vertical slice (Panda + three cubes, one method, browser models)
- [x] Vendor Menagerie Panda (+ license) into the frontend's static files: `site/frontend/scripts/vendor_menagerie.py`
      (decimates to binary STL, keeps mesh names; 36.6 MB -> 2.6 MB) -> `site/frontend/public/mujoco/franka_emika_panda/`
- [x] MuJoCo WASM 3.17.0 + Pyodide 314.0.7 in Node: `site/frontend/tests/run_py.mjs <script.py>` (npm install there;
      run in node:22). Tests: `pick_place.py` (cube tower + checkpoint), `sort_scene.py` (bowls).
- [x] `site/frontend/src/mj/sim_host.js`: compile, step, DLS IK (<1 ms), contacts, grasp welds, save/load, render
      geoms + poses. Tested: pick and lift a cube with the Panda, restore a checkpoint.
      Binding quirks: enums need `.value`; `new DoubleBuffer(n)`, `.GetView()`; robots attach with MJCF
      `<model>` + `<attach prefix>` (no getDefault for mjs_addSite); Menagerie meshes are named after their files.
      gravcomp=1 on robot bodies (else ~7 mm sag): targets within 0.2 mm. Weld eq_data stride is 12 in 3.17, not 11.
- [x] MuJoCo World (`site/frontend/src/mj/py/app/sim/world.py`): same API as the PyBullet one; robot API, scenes,
      tasks, sandbox copied with two small patches. Scripted pick-and-place: cube tower, block and cylinder into
      bowls; relations from contacts; checkpoints. ~23x real time in Pyodide. Grasp: weld once both fingers touch,
      then hold at the object's width (squeezing into a welded object wedges it on the finger).
- [x] Methods async (`py/app/policies`): model calls and the human channel (`human.py`) await; scripted, TrajGen,
      MEMO, DROC pass with the mock model through `py/app/session.py` (`tests/methods_mock.py`). DROC's colors via
      `World.rgba`. Model client: `BrowserLLM` (the page's models, 8192-token context) + MockLLM.
- [x] Browser: `src/mj/worker.js` (MuJoCo + Pyodide, robot files from `public/mujoco/*/SOURCE.json`, Python
      sources bundled by Vite); `/showcase/?engine=mujoco` uses it (main.js transport switch; models via
      `src/tutorial/models.js`). Viewer draws MuJoCo geoms (inline mesh arrays, flat pose arrays).
      Dev server sends COOP/COEP (vite.config.js): shared memory for stop/interrupt flags and real-time pacing
      (Atomics.wait in the worker). Tested headless: loads in ~5 s, mock episodes run at real-time speed.
      Vendoring fix: merge OBJ vertices before decimating (else simplification shreds the meshes).
- [ ] (c) Qwen3-4B on the showcase tasks. PAUSED 2026-11-16 to reevaluate; don't resume without deciding first.
      Driver: `claude_work/qwen_eval/eval.mjs MODEL` (headless Chromium with WebGPU on CDP :9334). Mock: 5/6.
      Partial Qwen3-4B result (1 of 6 episodes, logs in claude_work/qwen_eval/logs/):
      TrajGen, cubes: failed. Waypoints all repeat the start pose; never used the detected positions.
      MEMO, cubes (stopped mid-run): plausible code, wrong grasp height (closes 10 cm above the cube); then
      repeats PLACE with nothing held, auto-approved each time. DROC and the bowl task not run.
      Open questions: is 4B enough for the showcase methods at all? Thinking on (needs more context/memory)?
      A bigger in-browser model? Or the hybrid (browser models only for the tutorial)?
Phase 2: MEMO-agentic as an in-browser agent loop with opencode's tools (file read/write/edit/list/glob/grep,
  todowrite, robot tools), files in a per-session in-memory folder; DROC
Phase 3: the other robots, bimanual, the sort scene, the kitchen (MjSpec, articulated units, YCB meshes)
Phase 4: showcase UI on the worker, cross-origin isolation, static build, retire the backend for the showcase

### 1. Local skeleton (this commit)
- [x] Plan
- [x] Backend: FastAPI, session workers, WS protocol, PyBullet world, multi-embodiment registry
- [x] Embodiments: Panda, xArm6, KUKA iiwa (pybullet_data URDFs)
- [x] Robot API (embodiment-agnostic: move_to, top_grasp, open/close, get_object, get_state)
- [x] Policies: scripted (no LLM), TrajGen, MEMO (subtasks, skillbook, review window, rollback)
- [x] Mock LLM so everything runs without a model
- [x] Frontend: viewer, method/embodiment/scene pickers, task box, log, interrupt + correction
- [x] docker compose (dev)
- [ ] Ben: open http://localhost:5173, check that Panda/xArm/iiwa meshes line up with their links
- [ ] Decimate Panda meshes (1 MB per link .obj from pybullet_data); lmp site pipeline in
      `lmp_r1/claude_work/panda_mesh/` already does this

Notes
- Grasping is a fixed constraint when the tool point is within 3 cm of an object (2 cm for suction).
  Reliable on every arm. Friction grasps can come later if a method needs them.
- pybullet IK matches the link-frame position but the *inertial*-frame orientation; `World._ik`
  corrects for it (xArm's gripper inertial frame is rotated 8 deg).
- IK runs on a physics-free copy of the robot, iterates, and retries from home / neutral /
  mirrored-other-arm seeds. pybullet's null-space IK is only used for Panda and iiwa.
- Top grasps try yaw and yaw+180 deg (same grasp for a parallel gripper); Piper's wrist limits need it.
- G1 hand and wrist links don't collide; grasps attach objects directly.
- `site/deploy/` (prod compose, Caddy, ARC sbatch) are drafts, not yet run.

### 2. Methods
- [x] DROC (arXiv 2311.10678): planner, CaP skill code, correction handler (context a/b/c -> high/low ->
      replan / new code from current state), knowledge extractor, LLM task retrieval + "visual" match on
      object color/size. Prompts written from the paper's description. Deviations in `policies/droc.py`.
- [x] Live check on ARC (Panda, "put the red cube on the blue cube"), all succeeded:
      | method | gpt-oss-120b | DeepSeek-V4.1-Flash |
      | MEMO-agentic | 122 s | 21-55 s (used `look`) |
      | MEMO | 123 s | 36 s |
      | DROC | 620 s (6-step plan, 3 code errors recovered) | 265 s |
      | TrajGen | 102 s | 54 s |
- [x] MEMO-agentic = MEMO through opencode 1.19.5 (binary in the backend image). `agentic/tools.py` (ported
      from nesy), `agentic/mcp.py` (MCP over localhost HTTP; tool calls run on the worker's main thread),
      `policies/memo_agentic.py`. opencode's own bash/file tools are off. `agentic/mock_openai.py` scripts
      opencode for the mock model (no key, works offline). Tested: corrections, rollback, curator, WebSocket.
- [x] Cap concurrent opencode sessions separately (~200 MB RAM each): `MAX_AGENTIC` (default 2), shared semaphore;
      extra MEMO-agentic starts get a "busy" message
- [x] Per-session workspace for MEMO-agentic: opencode read/write/edit/glob/grep allowed only there
      (`external_directory: deny`, verified: config, parent dir, /tmp, /etc, glob / all refused). Config + HOME
      live outside it; workspace opencode.json/.opencode are deleted before each run. `skills/*.py` are loaded
      into the execute namespace and listed at start_task. DeepSeek wrote its own skill + notes.md unprompted.
- [x] LLM proxy (`agentic/proxy.py`): opencode never sees the API key; streams relayed to the site
- [x] Live view: reasoning + text stream for every method (thinking folds away when the answer starts)
- [x] Visualizations: plan checklist (opencode todos), motion-target markers (all methods), highlighted objects
      + met/not-met chips for `expect`, relation chips over the view, rollback toast, simulate() ghost replay
- [ ] Ben: look at the visualizations in the browser (marker size, ghost color, chip placement)
- [x] Sandbox hardening (2026-11-13): model code is AST-checked before exec (no `_` attributes, no dunder names,
      no file/ctypes/format attributes), numpy is a numeric-only stand-in, builtins whitelisted. Regression tests
      in `site/backend/tests/test_sandbox.py`. Earlier version leaked the key via a dunder walk; fixed.
- [ ] Optional next layer: run model code in a separate process (seccomp, no fds) that talks to the sim over a pipe
- [x] Skillbook retrieval without MiniLM: `app/memory.py`, action/context word lists, MEMO's 0.75/0.25 weights
- [x] MEMO follows `nesy-tutorial/related/memo/main.py`: phases 1-4, prompts ported (`prompts/memo_*.md`),
      MEMO keys (subtask + object types), feedback/GENERAL/TEMPLATE retrieval. Deviations in `policies/memo.py`.
- [x] TrajGen follows `LLMp@testing/irl_new_subtasks:LMTrajGen_baseline/`: MAIN_PROMPT, detect_object,
      execute_trajectory waypoints (`World.follow`), print-output loop, stop on error / task_completed().
      Deviations in `policies/trajgen.py` (sim perception, `arm=` for bimanual, feedback appended to next prompt).
- [x] Show each method's deviations on the site: `Policy.differs`, shown under the method picker
- [x] Live matrix (2026-11-14): 4 methods x 7 robot/scene/task cases with DeepSeek, `claude_work/matrix/results.md`.
      After fixes: MEMO-agentic 7/7, MEMO 6/7, DROC 6/7, TrajGen 3/7. Fixed: max_tokens 6000 -> 16000 (empty replies),
      kitchen unit bounds (base link only), TrajGen handle detection.
- [ ] Same matrix with gpt-oss-120b; repeat each cell 3x for variance
- [ ] Live check with real corrections from the browser
- [x] Prompts as editable markdown in `site/backend/app/prompts/`

### 3. Embodiments and scenes
- [x] Kitchen (`sim/kitchen.py`): counter run with oven (bottom hinge), drawer unit, cabinet with shelf;
      fridge; microwave on the counter; island; no walls. Floor at z=0, counters at 0.9.
- [x] Kitchen objects are 23 scanned YCB items (CC BY 4.0), vendored by `site/backend/scripts/vendor_ycb.py` from
      VT-Collab/ycb_urdfs: textured GLB for the browser (4k faces, 512 px JPEG; 2.8 MB total), convex parts for
      physics. Island: bowl, plate, apple, banana, mug. Counter: coffee can, cracker box, sugar box, sponge,
      pitcher. Drawer: spoon, fork, knife. Cabinet: soup can, tuna can (shelf), gelatin + pudding box (floor).
      Fridge: mustard, lemon, orange, pear (shelf), peach, strawberry (floor).
- [x] Kitchen robots: Mobile Panda (generic base URDF + Panda) and G1. `move_base` / `go_to` with a grid
      path planner (5 cm cells); G1 swings its legs while the base slides. Scene picker filters robots.
- [x] API: `side_grasp(yaw, pitch)`, unit info (handle, hinge, axis, open_fraction), per-scene `robot.doc()`;
      reference skill `open_unit` (drawer: pull along the normal; door: arc around the hinge, gripper turns with it)
- Status (scripted): Mobile Panda opens drawer 0.76, cabinet 0.96, microwave 0.59, fridge 0.58, oven 0.45
  (can't reach lower than ~0.45 m from its mast). G1 drives, places on the island, opens the drawer;
  [ ] G1 can't open hinged doors yet (low handles + no hand orientation; 29-DoF waist model may fix it)
- [ ] Ben: look at the kitchen in the browser (colors, camera, door motion)
- [x] Bimanual YAM (I2RT station URDF), bimanual Piper (two AgileX arms), Unitree G1 with Dex3 hands
      (`site/backend/scripts/vendor_robot.py` copies URDF + decimated meshes into `site/backend/assets/robots/`)
- [x] Robot API takes `arm=`; `best_arm`, `can_reach`; across-the-table moves hand over at mid-table
- [ ] Ben: check the new robots in the browser (colors, mesh alignment, G1 hand pose)
- [ ] G1: explicit mirrored home, position-only IK pulled toward it, point attachment so held objects stay level.
      Reach is short (~0.25 m past the hands), so its scene objects shift 12 cm toward it (`scene_offset`).
      Arms don't collide with anything. Next step if needed: 29-DoF model with a waist so it can lean.
- [ ] SO-101 (blupe parity) and a mobile manipulator
- [ ] Scene YAML format; port MEMO user-study scenes (cubes, drawer, microwave)
- [ ] Physical corrections: drag the end effector in the browser (teleop override)

### 4. LLM backend
- [x] VT ARC hosts an OpenAI-compatible gateway: `https://llm-api.arc.vt.edu/api/v1`, personal key from
      llm.arc.vt.edu (Settings > Account > API keys). Models: `gpt-oss-120b` (+ `-thinking-low/-high`),
      `DeepSeek-V4.1-Flash` (+ `-thinking-low/-max`, vision, 1M context), `GLM-5.3` (+ `-thinking-high`, text only). Limits: 10 concurrent per model per user,
      20 total, 8k output tokens non-streaming; 429/503 when busy (client retries).
- [x] Vision: `LLM_VISION_MODELS` get a CPU-rendered front view (640x480 PNG) on every request; shown in the log
- [x] ARC key goes in `site/.env` (gitignored)
- [x] Relay fix (2026-11-14): ARC started gzipping responses; the relay now decodes them. Dev relay mounts the source.
- [ ] (moot on ex-arc: no keys on the server) Public site: ARC terms forbid sharing keys. Ask ARC (help ticket) whether a project/service key may back a
      public demo, and what rate limits apply. Until then the public site runs mock only or a per-visitor key.
- [x] Key isolation: only the `llm-relay` container holds the ARC key (dev and prod). The backend, which runs
      model-written code, has just RELAY_TOKEN. (Replaced the litellm gateway, whose master key the backend held.)
- [ ] Self-hosted fallback if needed: vLLM job on ARC (`site/deploy/arc_gptoss.sbatch`, same pattern as nesy's
      `scripts/arc/serve_and_run.sbatch`, models in `/common/data/models`) behind a reverse tunnel
- [ ] Prompt the DeepSeek runs with the image in mind (methods currently treat it as extra context)

### 5. Deploy (IONOS VPS)
- [ ] `site/docker-compose.prod.yml`: caddy (TLS), built frontend, backend, llm-relay (not yet run on a VPS)
- [ ] Session cap sized to the VPS (approx. 1 core per active session)
- [ ] Logging of episodes (opt-in) for the paper: events.jsonl per run
- [ ] CI: build images + run backend tests on push

## Open questions
- Domain name and who owns the IONOS account
- Which hosted fallback (and whose key) when ARC is down
- Shared vs per-visitor skillbooks for MEMO/DROC demos

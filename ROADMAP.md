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

## Phases

### Site structure (2026-11-13)
- [x] `/` home (two cards + loop diagram), `/showcase` (the playground), `/tutorial` (notebook). Vite multi-page.
- [x] Tutorial: cells run Python in the browser (Pyodide 0.26.4 from jsDelivr, in a worker); toy table world
      (`site/frontend/src/tutorial/nano.py`); chapters follow the paper (tools, Exec, context, prompt, model, loop,
      grounding, skills, corrections, safety). Offline `scripted_model` or real models via `/api/tutorial/chat`
      (key stays on the server, 60 calls / 10 min per client). Tested headless: scripted and gpt-oss both solve it.
- [ ] Advisor review of tutorial wording vs the paper; the paper's example boxes can reuse these cells
- [ ] Self-host Pyodide instead of jsDelivr if the site must work without third-party CDNs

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
- [x] Tutorial endpoint: rate limit keyed on the proxy-appended client address (not the forgeable first
      X-Forwarded-For entry), plus a site-wide daily cap. Tutorial Python runs in the visitor's browser only.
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
- [ ] Public site: ARC terms forbid sharing keys. Ask ARC (help ticket) whether a project/service key may back a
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

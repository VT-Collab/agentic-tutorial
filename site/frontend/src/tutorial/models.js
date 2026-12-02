// Models for the page. On this page: Qwen3-4B on WebLLM (WebGPU); LittleLamb on Transformers.js, on WebGPU or the
// CPU, each in its own worker (weights download once and stay cached). Off this page, called from the browser:
// OpenRouter with the visitor's own key ("openrouter:<id>", Sign in with OpenRouter) and the visitor's local
// Ollama ("ollama:<name>"). No server sees a key.
import { MODELS, WEBLLM } from "./models_config.js";

const HF = "https://huggingface.co";
const RETRIES = 4;
const STALL_MS = 90_000;    // no progress for this long: restart the download
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const engines = {};         // name -> { chat(req), stop() }
const loading = {};         // name -> Promise
let gpu;

export async function gpuInfo() {
  if (gpu !== undefined) return gpu;
  gpu = null;
  try {
    const a = navigator.gpu && (await navigator.gpu.requestAdapter());
    if (a) gpu = { f16: a.features.has("shader-f16"), name: a.info?.description || a.info?.vendor || "" };
  } catch {}
  return gpu;
}

export const loaded = (name) => !!engines[name];

// Dropped connections are common on a large download, and neither library retries. Finished files stay in
// the browser cache, so each retry resumes where the last one stopped.
// opts.context: context window in tokens (WebLLM's default is 4096; longer prompts need more GPU memory)
export function load(name, onProgress, opts = {}) {
  if (loading[name]) return loading[name];
  const spec = MODELS[name];
  if (!spec) return Promise.reject(new Error(`Unknown model "${name}". Use one of ${Object.keys(MODELS).join(", ")}, or STAND_IN.`));
  loading[name] = (async () => {
    const g = await gpuInfo();
    if (!g && spec.device !== "wasm") throw new Error("This browser has no WebGPU. Pick LittleLamb on the CPU, or the stand-in.");
    const once = spec.engine === "webllm" ? loadWebLLM : loadTransformers;
    for (let attempt = 1; ; attempt++) {
      try {
        engines[name] = await withWatchdog((arm) => once(name, spec, g, (p) => { arm(); onProgress?.(p); }, opts));
        return engines[name];
      } catch (err) {
        if (/compatible GPU/i.test(String(err?.message || err)) || gpuLost(err)) throw gpuFail(`${name} couldn't start on the GPU.`);
        if (attempt > RETRIES || !retryable(err)) throw new Error(describe(err));
        onProgress?.({ progress: 0, text: `The download was interrupted (${describe(err)}). Retrying, attempt ${attempt + 1} of ${RETRIES + 1}…` });
        await sleep(2000 * attempt);
      }
    }
  })();
  loading[name].catch(() => { delete loading[name]; });
  return loading[name];
}

async function withWatchdog(start) {
  let timer, fail;
  const stalled = new Promise((_, reject) => { fail = reject; });
  const arm = () => { clearTimeout(timer); timer = setTimeout(() => fail(new Error("the download stalled")), STALL_MS); };
  arm();
  try {
    return await Promise.race([start(arm), stalled]);
  } finally {
    clearTimeout(timer);
  }
}

// --- WebLLM ----------------------------------------------------------------------------------
async function loadWebLLM(name, spec, g, onProgress, opts) {
  const { CreateWebWorkerMLCEngine, hasModelInCache } = await import(/* @vite-ignore */ WEBLLM);
  // the f16 weights need shader-f16; any GPU runs the f32 ones, so use those if they're the ones in the cache
  let id = spec.ids[g.f16 ? 0 : 1];
  if (g.f16 && !(await hasModelInCache(id).catch(() => false)) && (await hasModelInCache(spec.ids[1]).catch(() => false))) id = spec.ids[1];
  const worker = new Worker(new URL("./llm_worker.js", import.meta.url), { type: "module" });
  try {
    const engine = await CreateWebWorkerMLCEngine(worker, id, {
      initProgressCallback: (r) => onProgress({ progress: r.progress || 0, text: webllmText(name, r) }),
    }, opts.context ? { context_window_size: opts.context } : undefined);
    let queue = Promise.resolve();       // one generation at a time: overlapping ones share GPU buffers
    const one = (job) => { const run = queue.then(job); queue = run.catch(() => {}); return run; };
    return {
      chat: (req) => one(async () => {
        const r = await engine.chat.completions.create({
          messages: req.messages, max_tokens: req.max_tokens, temperature: req.temperature, top_p: req.top_p,
          ...(req.seed != null && { seed: req.seed }),
          extra_body: { enable_thinking: req.enable_thinking ?? false },
        });
        // with thinking off, Qwen's reply starts with an empty think block; transformers drops it too
        return (r.choices[0].message.content || "").replace(/^\s*<think>\s*<\/think>\s*/, "");
      }),
      async stream(req, onChunk, signal) {
        if (req.tools?.length) throw new Error(`${name} on this page can't call tools. Pick an OpenRouter or Ollama model.`);
        const chunks = await engine.chat.completions.create({
          messages: req.messages, max_tokens: Math.min(req.max_tokens || 4096, 4096), temperature: req.temperature,
          top_p: req.top_p, stream: true, extra_body: { enable_thinking: req.enable_thinking ?? false },
        });
        const stop = () => engine.interruptGenerate();
        signal?.addEventListener("abort", stop);
        let head = "";          // held back until the empty think block (thinking off) is out of the way
        try {
          for await (const c of chunks) {
            const d = c.choices?.[0]?.delta;
            if (head !== null && d?.content) {
              head += d.content;
              if (/^\s*<think>/.test(head) && !/<\/think>/.test(head)) continue;
              if (head.length < 7 && "<think>".startsWith(head.trimStart())) continue;
              d.content = head.replace(/^\s*<think>\s*<\/think>\s*/, "");
              head = null;
            }
            onChunk(c);
          }
        } finally {
          signal?.removeEventListener("abort", stop);
        }
      },
      stop: () => engine.interruptGenerate(),
      dispose: () => { try { engine.unload(); } catch {} worker.terminate(); },
    };
  } catch (err) {
    worker.terminate();
    throw err;
  }
}

function webllmText(name, r) {
  const pct = Math.round((r.progress || 0) * 100);
  const mb = /([\d.]+)\s*MB/.exec(r.text)?.[1];
  if (/^Fetching param cache/.test(r.text)) return `Downloading ${name}: ${mb ? `${mb} MB, ` : ""}${pct}%`;
  if (/^Loading model from cache/.test(r.text)) return `Loading ${name} onto your GPU: ${pct}%`;
  if (/^Start to fetch/.test(r.text)) return "Starting the download…";
  return r.text.replace(/\[.*?\]\s*/, "").slice(0, 160);
}

// --- Transformers.js ---------------------------------------------------------------------------
function loadTransformers(name, spec, g, onProgress) {
  const worker = new Worker(new URL("./tjs_worker.js", import.meta.url), { type: "module" });
  let files = {};            // file -> [loaded, total] bytes
  let cached = false;        // the weights are in the cache: progress is a read from disk
  let nextId = 0;
  const pending = new Map();
  return new Promise((resolve, reject) => {
    worker.onerror = (e) => { worker.terminate(); reject(new Error(e.message || "the model worker crashed")); };
    worker.onmessage = ({ data: m }) => {
      if (m.type === "cached") {
        cached = true;
        files = {};
      } else if (m.type === "progress") {
        const p = m.p;
        if (p.status === "progress" && p.total) files[p.file] = [p.loaded, p.total];
        const [got, all] = Object.values(files).reduce(([a, b], [x, y]) => [a + x, b + y], [0, 0]);
        if (p.status === "progress" && all) {
          const pct = Math.round((100 * got) / all);
          onProgress({ progress: got / all, text: cached ? `Loading ${name} from this browser: ${pct}%`
            : `Downloading ${name}: ${Math.round(got / 1e6)} MB, ${pct}%` });
        } else if (p.status === "done" && all && got >= all) {
          onProgress({ progress: 1, text: `Loading ${name}…` });
        }
      } else if (m.type === "loaded") {
        resolve({
          chat: (req) => new Promise((res, rej) => {
            const id = ++nextId;
            pending.set(id, { res, rej });
            worker.postMessage({ type: "generate", id, messages: req.messages, max_tokens: req.max_tokens, temperature: req.temperature,
              top_p: req.top_p, top_k: req.top_k, seed: req.seed, enable_thinking: req.enable_thinking });
          }),
          stop: () => worker.postMessage({ type: "interrupt" }),
        });
      } else if (m.type === "reply" || (m.type === "error" && m.id)) {
        const p = pending.get(m.id);
        pending.delete(m.id);
        if (m.type === "reply") p?.res(m.text);
        else p?.rej(new Error(m.error));
      } else if (m.type === "error") {
        worker.terminate();
        reject(new Error(m.error));
      }
    };
    worker.postMessage({ type: "load", repo: spec.repo, revision: spec.revision, device: spec.device || "webgpu",
      dtype: spec.dtypes[g?.f16 ? 0 : 1] });
  });
}

// Whether the model's weights are already in this browser's cache (downloaded or copied from a folder).
export async function stored(name) {
  const spec = MODELS[name];
  try {
    if (spec?.engine === "transformers") {
      const url = `${HF}/${spec.repo}/resolve/${spec.revision}/${spec.weights.path}`;
      const store = await caches.open("transformers-cache");
      return !!((await store.match(url)) || (await store.match(`${url}?parts`)));
    }
    if (spec?.engine === "webllm") {
      const store = await caches.open("webllm/model");
      for (const id of spec.ids) if (await store.match(`${HF}/mlc-ai/${id}/resolve/main/tensor-cache.json`)) return true;
    }
  } catch {}
  return false;
}

// --- the visitor's own copy -----------------------------------------------------------------------
// A folder from `hf download` (or copied from someone who ran it). Its files go into the browser cache under the
// URLs the libraries would download them from, so loading the model finds them there. Returns the menu names it serves.
const hidden = (path) => path.split("/").some((part) => part.startsWith("."));

export async function importFolder(fileList, onProgress) {
  const files = new Map();
  for (const f of fileList) {
    const path = (f.webkitRelativePath || f.name).split("/").slice(1).join("/") || f.name;   // drop the folder's own name
    if (!hidden(path) && path !== "README.md") files.set(path, f);
  }
  const missing = (need) => need.filter((p) => !files.has(p));
  let plan, names;
  if (files.has("mlc-chat-config.json")) {
    const cfg = JSON.parse(await files.get("mlc-chat-config.json").text());
    const spec = MODELS["Qwen3-4B"];
    const id = spec.ids.find((i) => i.includes(`-${cfg.quantization}-`));
    if (cfg.model_type !== "qwen3" || cfg.model_config?.hidden_size !== 2560 || !id) {
      throw new Error(`This folder holds a different model (${cfg.model_type} ${cfg.quantization}). It needs ${spec.ids.join(" or ")}.`);
    }
    if (id === spec.ids[0] && !(await gpuInfo())?.f16) throw new Error(`This GPU can't run ${id}. It needs ${spec.ids[1]}.`);
    const lost = missing(["tensor-cache.json", "tokenizer.json"]);
    if (lost.length) throw new Error(`The folder is missing ${lost.join(", ")}.`);
    const records = JSON.parse(await files.get("tensor-cache.json").text()).records;
    const bad = records.filter((r) => files.get(r.dataPath)?.size !== r.nbytes).map((r) => r.dataPath);
    if (bad.length) throw new Error(`${bad.length} weight files are missing or incomplete (${bad.slice(0, 3).join(", ")}${bad.length > 3 ? ", …" : ""}).`);
    const base = `${HF}/mlc-ai/${id}/resolve/main/`;
    plan = [...files].map(([p, f]) => ({ cache: p === "mlc-chat-config.json" ? "webllm/config" : "webllm/model", key: base + p, file: f }));
    names = ["Qwen3-4B"];
  } else if ([...files.keys()].some((p) => p.startsWith("onnx/"))) {
    const spec = MODELS["LittleLamb-0.3B"];
    const w = files.get(spec.weights.path);
    if (!w) throw new Error(`The folder has no ${spec.weights.path} (the fp32 weights).`);
    if (w.size !== spec.weights.bytes) {
      throw new Error(`${spec.weights.path} is ${w.size} bytes; the pinned LittleLamb is ${spec.weights.bytes}. Download revision ${spec.revision.slice(0, 7)}.`);
    }
    const lost = missing(["config.json", "tokenizer.json", "tokenizer_config.json"]);
    if (lost.length) throw new Error(`The folder is missing ${lost.join(", ")}.`);
    const base = `${HF}/${spec.repo}/resolve/${spec.revision}/`;
    plan = [...files].filter(([p]) => !p.startsWith("onnx/") || p === spec.weights.path)
      .map(([p, f]) => ({ cache: "transformers-cache", key: base + p, file: f }));
    names = ["LittleLamb-0.3B", "LittleLamb-0.3B-CPU"];
  } else {
    throw new Error("This folder holds neither LittleLamb (onnx/model.onnx) nor Qwen3-4B (mlc-chat-config.json).");
  }

  const total = plan.reduce((a, { file }) => a + file.size, 0);
  let copied = 0;
  for (const { cache, key, file } of plan) {
    const store = await caches.open(cache);
    const counted = file.stream().pipeThrough(new TransformStream({
      transform(chunk, out) {
        copied += chunk.length;
        onProgress?.({ progress: copied / total, text: `Copying ${names[0]} into this browser: ${Math.round(copied / 1e6)} MB, ${Math.round((100 * copied) / total)}%` });
        out.enqueue(chunk);
      },
    }));
    try {
      await store.put(key, new Response(counted, { headers: { "content-length": String(file.size), "content-type": "application/octet-stream" } }));
    } catch (err) {
      throw new Error(`The browser couldn't keep ${file.name} (${err.message}). It needs ${(total / 1e9).toFixed(1)} GB free on disk.`);
    }
    if (cache === "transformers-cache") {             // pieces of an earlier, unfinished download
      for (const r of await store.keys()) if (r.url.startsWith(`${key}?part`)) await store.delete(r);
    }
  }
  return names;
}

// --- off this page ------------------------------------------------------------------------------
const OPENROUTER = "https://openrouter.ai/api/v1";
const OLLAMA = "http://localhost:11434";
const remote = (name) => /^(openrouter|ollama):/.test(name || "");
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch {} },
  del: (k) => { try { localStorage.removeItem(k); } catch {} },
};
const b64url = (bytes) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");

// Sign in with OpenRouter: OAuth PKCE, no server and no client secret (openrouter.ai/docs/guides/overview/auth/oauth).
// The key belongs to the visitor, stays in this browser, and their usage is billed to them.
export const openrouter = {
  key: () => store.get("openrouter_key"),
  signOut: () => store.del("openrouter_key"),
  async signIn() {
    const verifier = b64url(crypto.getRandomValues(new Uint8Array(32)));
    const challenge = b64url(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier))));
    sessionStorage.setItem("openrouter_verifier", verifier);
    sessionStorage.setItem("openrouter_return", location.href);
    const q = new URLSearchParams({ callback_url: location.origin + location.pathname, code_challenge: challenge,
      code_challenge_method: "S256" });
    location.href = `https://openrouter.ai/auth?${q}`;
  },
  // Call on load: if OpenRouter just sent the visitor back with ?code=, trade it for their key.
  async finishSignIn() {
    const url = new URL(location.href), code = url.searchParams.get("code");
    const verifier = sessionStorage.getItem("openrouter_verifier");
    if (!code || !verifier) return false;
    sessionStorage.removeItem("openrouter_verifier");
    url.searchParams.delete("code");
    history.replaceState(null, "", url);
    const r = await fetch(`${OPENROUTER}/auth/keys`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code, code_verifier: verifier, code_challenge_method: "S256" }) });
    if (!r.ok) throw new Error(`OpenRouter sign-in failed (${r.status}).`);
    store.set("openrouter_key", (await r.json()).key);
    const back = sessionStorage.getItem("openrouter_return");
    sessionStorage.removeItem("openrouter_return");
    if (back && back !== location.href) location.replace(back);      // e.g. ?engine=mujoco, dropped by the callback
    return true;
  },
  // id -> { vision, tools }, from OpenRouter's public model list
  info: (() => {
    let list = null;
    return () => (list ??= fetch(`${OPENROUTER}/models`).then((r) => r.json()).then((j) => Object.fromEntries(j.data.map((m) => [m.id, {
      vision: (m.architecture?.input_modalities || []).includes("image"),
      tools: (m.supported_parameters || []).includes("tools"),
    }]))).catch((e) => { list = null; throw e; }));
  })(),
};

// The visitor's own Ollama (ollama signin gives it cloud models). A deployed site needs OLLAMA_ORIGINS to include it.
export const ollama = {
  async models() {
    const r = await fetch(`${OLLAMA}/api/tags`, { signal: AbortSignal.timeout(3000) });
    return (await r.json()).models.map((m) => m.name);
  },
  async capabilities(name) {
    try {
      const r = await fetch(`${OLLAMA}/api/show`, { method: "POST", body: JSON.stringify({ model: name }) });
      return (await r.json()).capabilities || [];
    } catch {
      return [];
    }
  },
};

async function sse(res, onChunk) {
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line.startsWith("data:")) continue;          // e.g. ": OPENROUTER PROCESSING" keep-alives
      const data = line.slice(5).trim();
      if (data === "[DONE]") return;
      const chunk = JSON.parse(data);
      if (chunk.error) throw new Error(chunk.error.message || JSON.stringify(chunk.error));
      onChunk(chunk);
    }
  }
}

async function streamRemote(req, onChunk, signal) {
  const or = req.model.startsWith("openrouter:");
  const key = or && openrouter.key();
  if (or && !key) throw new Error("Sign in with OpenRouter to use its models.");
  const { context, enable_thinking, ...body } = req;
  let res;
  try {
    res = await fetch(or ? `${OPENROUTER}/chat/completions` : `${OLLAMA}/v1/chat/completions`, {
      method: "POST", signal,
      headers: { "Content-Type": "application/json",
        ...(or && { Authorization: `Bearer ${key}`, "HTTP-Referer": location.origin, "X-Title": "Agentic Policies" }) },
      body: JSON.stringify({ ...body, model: req.model.slice(req.model.indexOf(":") + 1), stream: true }),
    });
  } catch (e) {
    if (or || e.name === "AbortError") throw e;
    throw new Error(`Can't reach Ollama at ${OLLAMA}. Is it running, with OLLAMA_ORIGINS allowing ${location.origin}?`);
  }
  if (!res.ok) {
    let msg = `${res.status}`;
    try { const j = await res.json(); msg = j.error?.message || j.error || msg; } catch {}
    if (or && res.status === 401) { openrouter.signOut(); msg += ". Sign in with OpenRouter again."; }
    if (or && res.status === 402) msg += ". Add credits on openrouter.ai, or pick a free model.";
    throw new Error(`${or ? "OpenRouter" : "Ollama"}: ${msg}`);
  }
  await sse(res, onChunk);
}

// --- all models ------------------------------------------------------------------------------------
// One request, streamed as OpenAI chunks: onChunk(chunk). req.model picks the model.
export async function stream(req, onChunk, { signal, onProgress } = {}) {
  if (remote(req.model)) return streamRemote(req, onChunk, signal);
  const engine = await load(req.model, onProgress, { context: req.context });
  if (engine.stream) return engine.stream(req, onChunk, signal);
  if (req.tools?.length) throw new Error(`${req.model} on this page can't call tools.`);
  onChunk({ choices: [{ index: 0, delta: { content: await engine.chat(req) }, finish_reason: "stop" }] });
}

// The GPU can drop a model mid-reply (memory pressure, a driver reset): WebGPU then fails with "Buffer unmapped"
// or "device lost". The weights are in the browser cache, so reload and try the request once more.
const gpuLost = (err) => /buffer unmapped|device.{0,12}lost|lost.{0,12}device|mapAsync/i.test(String(err?.message || err));

function drop(name) {
  engines[name]?.dispose?.();
  delete engines[name];
  delete loading[name];
}

// What to suggest when the GPU keeps failing; each page sets its own
let gpuAdvice = "Reload the page, or pick a model that doesn't run on the GPU.";
export const setGpuAdvice = (text) => { gpuAdvice = text; };
const gpuFail = (msg) => Object.assign(new Error(`${msg} ${gpuAdvice}`), { gpu: true });
const MAX_DROPS = 3;
let drops = 0;           // this session, all requests

// After a GPU crash the browser can withhold the GPU for a few seconds, or for the rest of the session.
async function gpuBack() {
  for (let i = 0; i < 10; i++) {
    try { if (await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" })) return true; } catch {}
    await sleep(1000);
  }
  return false;
}

export async function chat(req, onProgress) {
  if (!remote(req.model)) {
    for (;;) {
      const engine = await load(req.model, onProgress, { context: req.context });
      try {
        return await engine.chat(req);
      } catch (err) {
        if (!gpuLost(err)) throw err;
        drop(req.model);
        if (++drops >= MAX_DROPS) throw gpuFail(`The GPU has dropped ${req.model} ${drops} times.`);
        onProgress?.({ progress: 0, text: `The GPU dropped ${req.model}. Reloading it…` });
        if (!(await gpuBack())) throw gpuFail(`The GPU dropped ${req.model} and the browser hasn't given it back.`);
      }
    }
  }
  let text = "";
  await streamRemote(req, (c) => { text += c.choices?.[0]?.delta?.content || ""; });
  return text;
}

export const stop = () => Object.values(engines).forEach((e) => e.stop());

const retryable = (err) => /NS_ERROR_NET|NetworkError|Failed to fetch|network|stalled|partial|ERR_|aborted|terminated|load failed|input stream/i
  .test(String(err?.message || err));

function describe(err) {
  const s = String(err?.message || err);
  if (/PARTIAL_TRANSFER|partial/i.test(s)) return "the connection dropped mid-file";
  if (/NS_ERROR_NET|NetworkError|Failed to fetch|ERR_|input stream/i.test(s)) return "a network error";
  return s.replace(/^\[Exception\.\.\.\s*"?/, "").slice(0, 160);
}

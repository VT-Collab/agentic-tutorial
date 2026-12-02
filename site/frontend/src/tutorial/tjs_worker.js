// Transformers.js (ONNX on WebGPU or the CPU), in its own worker so generation never blocks the page.
import { TRANSFORMERS } from "./models_config.js";

let T = null;
let tok = null;
let model = null;
let stopper = null;
let template;          // Qwen3's chat template; some exports keep it in chat_template.jinja, not the tokenizer config
let TopKTopP = null;

// The weights come down in 64 MB pieces, each kept in the browser cache as it lands, so a dropped connection, a
// retry or a re-run picks up where it stopped instead of starting the 1.5 GB file again.
const CHUNK = 64 << 20;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// A failed piece is tried again (the page is told, so the card does not just stand still): six tries for a dropped
// connection or a server error, with a longer wait when the server limits downloads (429). A 4xx that cannot pass
// (403, 404, 416) fails at once.
const passes = (status) => !status || status >= 500 || status === 408 || status === 429;
async function piece(url, a, b, onBytes) {
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await fetch(url, { headers: { Range: `bytes=${a}-${b}` } });
      if (r.status === 200) { r.body?.cancel(); return null; }       // no ranges: let Transformers.js download it
      if (r.status !== 206) throw Object.assign(new Error(`HTTP ${r.status} for ${url}`), { status: r.status });
      const total = Number(r.headers.get("content-range")?.split("/")[1]);
      const want = Math.min(b, total - 1) - a + 1;
      const reader = r.body.getReader(), parts = [];
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        got += value.length;
        onBytes(got, total);
      }
      if (got !== want) throw new Error("the connection dropped mid-file (partial)");
      return { blob: new Blob(parts), total };
    } catch (err) {
      if (attempt >= 5 || !passes(err.status)) throw err;
      postMessage({ type: "retrying", error: String(err.message || err) });
      await sleep(err.status === 429 ? 15_000 : 1000 * 2 ** attempt);
    }
  }
}

// Fetches url into the cache piece by piece; returns false if the server can't send pieces.
// If the browser refuses a piece (a private window, or little space), that piece and the later ones stay in memory
// for this visit, as the whole file would without the cache: the model still loads, and the page says it was not kept.
const unkept = new Map();      // key -> Response parts held in memory
async function prefetch(store, url, file) {
  if ((await store.match(url)) || (await store.match(`${url}?parts`))) return true;
  let total = Infinity;
  for (let i = 0, start = 0; start < total; i++, start += CHUNK) {
    const key = `${url}?part=${i}`;
    const kept = unkept.get(key) || (await store.match(key));
    if (kept) {
      total = Number(kept.headers.get("x-total"));
    } else {
      const progress = (got, all) => postMessage({ type: "progress", p: { status: "progress", file, loaded: start + got, total: all } });
      const p = await piece(url, start, start + CHUNK - 1, progress);
      if (!p) return false;
      total = p.total;
      const part = () => new Response(p.blob, { headers: { "x-total": String(total) } });
      try {
        if (unkept.size) throw new Error("not kept");
        await store.put(key, part());
      } catch {
        if (!unkept.size) postMessage({ type: "unkept" });
        unkept.set(key, part());
      }
    }
    postMessage({ type: "progress", p: { status: "progress", file, loaded: Math.min(start + CHUNK, total), total } });
  }
  const index = () => new Response(String(Math.ceil(total / CHUNK)), { headers: { "x-total": String(total) } });
  if (unkept.size) unkept.set(`${url}?parts`, index());
  else await store.put(`${url}?parts`, index()).catch(() => { postMessage({ type: "unkept" }); unkept.set(`${url}?parts`, index()); });
  return true;
}

// Transformers.js reads its files through this: whole files as before, or the pieces of one as a single file.
function pieceCache(store) {
  return {
    async match(key) {
      const whole = await store.match(key);
      if (whole) return whole;
      const get = async (k) => unkept.get(k)?.clone() || (await store.match(k));
      const index = await get(`${key}?parts`);
      if (!index) return undefined;
      const n = Number(await index.text()), total = index.headers.get("x-total");
      const blobs = [];
      for (let i = 0; i < n; i++) {
        const r = await get(`${key}?part=${i}`);
        if (!r) return undefined;
        blobs.push(await r.blob());
      }
      return new Response(new Blob(blobs), { headers: { "content-length": total, "content-type": "application/octet-stream" } });
    },
    put: (key, response) => store.put(key, response),
  };
}

// A stored model loads without the network. Transformers.js 4.3.2 asks the repository's main branch whether
// tokenizer_config.json exists on every load; the pinned commit answers instead, and from the cache when the file is
// there (after a download or a folder import).
function pinnedFetch(store, repo, revision) {
  return async (url, init) => {
    url = String(url).replace(`/${repo}/resolve/main/`, `/${repo}/resolve/${encodeURIComponent(revision)}/`);
    return (await store?.match(url)) || fetch(url, init);
  };
}

// transformers' top_k then top_p filter (Transformers.js 4.3.2 defines TopPLogitsWarper but never applies it)
function topKTopP(T) {
  return class extends T.LogitsProcessor {
    constructor(top_k, top_p) { super(); this.top_k = top_k; this.top_p = top_p; }
    _call(input_ids, logits) {
      const V = logits.dims.at(-1), data = logits.data;
      for (let row = 0; row < data.length / V; row++) {
        const x = data.subarray(row * V, (row + 1) * V);
        const k = this.top_k > 0 ? Math.min(this.top_k, V) : V;
        const best = [];                                     // indices of the k largest, descending
        for (let i = 0; i < V; i++) {
          if (best.length === k && x[i] <= x[best[k - 1]]) continue;
          let j = best.length === k ? k - 1 : best.length;
          while (j > 0 && x[best[j - 1]] < x[i]) { best[j] = best[j - 1]; j--; }
          best[j] = i;
        }
        let keep = best;
        if (this.top_p < 1) {
          const m = x[keep[0]];
          const p = keep.map((i) => Math.exp(x[i] - m));
          const z = p.reduce((a, b) => a + b, 0);
          let cum = 0, n = 0;
          while (n < keep.length && cum < this.top_p) cum += p[n++] / z;    // keep until the mass reaches top_p
          keep = keep.slice(0, Math.max(1, n));
        }
        const kept = new Set(keep);
        for (let i = 0; i < V; i++) if (!kept.has(i)) x[i] = -Infinity;
      }
      return logits;
    }
  };
}

self.onmessage = async ({ data: m }) => {
  let tokens;            // the prompt's length, told with an error: the page tells a prompt too long for the CPU build
  try {
    if (m.type === "load") {
      T = T || (await import(/* @vite-ignore */ TRANSFORMERS));
      TopKTopP = topKTopP(T);
      const progress_callback = (p) => postMessage({ type: "progress", p });
      let store = null;
      try { store = await caches.open(T.env.cacheKey); } catch {}     // no Cache API (private windows): plain download
      T.env.fetch = pinnedFetch(store, m.repo, m.revision);
      if (store) {
        const file = `onnx/model${m.dtype === "fp32" ? "" : `_${m.dtype}`}.onnx`;
        const url = `${T.env.remoteHost.replace(/\/$/, "")}/${m.repo}/resolve/${encodeURIComponent(m.revision)}/${file}`;
        if (await prefetch(store, url, file)) {
          Object.assign(T.env, { useCustomCache: true, customCache: pieceCache(store) });
          postMessage({ type: "cached" });       // from here on the weights are read from the cache, not downloaded
        }
      }
      tok = await T.AutoTokenizer.from_pretrained(m.repo, { revision: m.revision, progress_callback });
      model = await T.AutoModelForCausalLM.from_pretrained(m.repo, { revision: m.revision, dtype: m.dtype, device: m.device, progress_callback });
      if (!tok.chat_template) {
        const url = `${T.env.remoteHost.replace(/\/$/, "")}/${m.repo}/resolve/${m.revision}/chat_template.jinja`;
        let r = store && (await store.match(url));
        if (!r) {
          r = await fetch(url);
          if (!r.ok) throw new Error(`no chat template in ${m.repo} (${r.status})`);
          await store?.put(url, r.clone()).catch(() => {});
        }
        template = await r.text();
      }
      unkept.clear();                            // the model holds its own copy of the weights now
      stopper = new T.InterruptableStoppingCriteria();
      postMessage({ type: "loaded" });
    } else if (m.type === "generate") {
      if (m.seed != null) T.random.seed(m.seed);          // in place of torch.manual_seed: the sampling restarts
      const inputs = tok.apply_chat_template(m.messages, {
        add_generation_prompt: true, return_dict: true, enable_thinking: m.enable_thinking ?? false, ...(template && { chat_template: template }),
      });
      tokens = inputs.input_ids.dims[1];
      stopper.reset();
      const out = await model.generate({
        ...inputs, max_new_tokens: m.max_tokens, do_sample: true, temperature: m.temperature, top_k: m.top_k,
        logits_processor: [new TopKTopP(m.top_k, m.top_p ?? 1)],
        stopping_criteria: stopper,
      });
      const n = inputs.input_ids.dims[1];
      const text = tok.batch_decode(out.slice(null, [n, null]), { skip_special_tokens: true })[0];
      postMessage({ type: "reply", id: m.id, text });
    } else if (m.type === "interrupt") {
      stopper?.interrupt();
    }
  } catch (err) {
    postMessage({ type: "error", id: m.id, error: String(err?.message || err), tokens });
  }
};

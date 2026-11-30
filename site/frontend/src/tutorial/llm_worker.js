// WebLLM's engine, in its own worker so generation never blocks the page.
import { WEBLLM } from "./models_config.js";

let handler = null;
const early = [];
self.onmessage = (m) => (handler ? handler.onmessage(m) : early.push(m));
import(/* @vite-ignore */ WEBLLM).then(({ WebWorkerMLCEngineHandler }) => {
  handler = new WebWorkerMLCEngineHandler();
  for (const m of early.splice(0)) handler.onmessage(m);
});

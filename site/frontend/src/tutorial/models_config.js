export const WEBLLM = "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.87/lib/index.js";
export const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

// Models that run on the visitor's GPU. Both use Qwen3's chat template, so the prompts are identical.
export const MODELS = {
  "Qwen3-4B": {
    engine: "webllm",
    ids: ["Qwen3-4B-q4f16_1-MLC", "Qwen3-4B-q4f32_1-MLC"],   // with shader-f16, without
    size: "2.3 GB",
  },
  "LittleLamb-0.3B": {
    // ONNX export of MultiverseComputingCAI/LittleLamb-ToolCalling, pinned to a commit. fp32 like the paper:
    // the 4-bit export often writes two tool calls in one reply
    engine: "transformers",
    repo: "jromarllegue/LittleLamb-ToolCalling-ONNX",
    revision: "0648c524e97cf8c19a190d474427bd986710fda3",
    dtypes: ["fp32", "fp32"],
    weights: { path: "onnx/model.onnx", bytes: 1504918912 },
    size: "1.5 GB",
  },
  "LittleLamb-0.3B-CPU": {
    // the same model on the CPU (WebAssembly), for browsers without WebGPU
    engine: "transformers",
    repo: "jromarllegue/LittleLamb-ToolCalling-ONNX",
    revision: "0648c524e97cf8c19a190d474427bd986710fda3",
    device: "wasm",
    dtypes: ["fp32", "fp32"],
    weights: { path: "onnx/model.onnx", bytes: 1504918912 },
    size: "1.5 GB",
    secondsPerDecision: 5.3,      // measured on a laptop CPU (Step 6 loop, seed 0)
  },
  "LittleLamb-0.3B-8bit": {
    // phones only: loading the fp32 weights takes about three copies of them in memory, more than a phone gives a tab
    engine: "transformers",
    repo: "jromarllegue/LittleLamb-ToolCalling-ONNX",
    revision: "0648c524e97cf8c19a190d474427bd986710fda3",
    device: "wasm",
    dtypes: ["q8", "q8"],
    weights: { path: "onnx/model_quantized.onnx", bytes: 378057639 },
    size: "380 MB",
    phone: true,
    secondsPerDecision: 5.3,
  },
};

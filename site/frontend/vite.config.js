import { resolve } from "node:path";
import { defineConfig } from "vite";

// The build goes to ./docs at the repo root, which GitHub Pages serves at agenticpolicies.org (public/CNAME).
// The showcase's Python and robot files live in the package at code/ (public/mujoco links there).
const CODE = resolve(__dirname, "../../code");
const SCRIPT = resolve(__dirname, "../../agentic_policy.py");     // the paper's code as one script, offered for download

export default defineConfig(({ command }) => ({
  base: process.env.BASE || "/",
  resolve: { alias: [{ find: "@code", replacement: CODE }, { find: /^@script(?=\?|$)/, replacement: SCRIPT }] },
  server: {
    port: 5173,
    fs: { allow: [__dirname, CODE, SCRIPT] },
    // cross-origin isolation: shared memory for the showcase (stop button, real-time pacing). Pages can't send
    // these headers, so public/coi-serviceworker.js adds them there.
    headers: { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" },
  },
  build: {
    outDir: process.env.OUT_DIR || resolve(__dirname, "../../docs"),
    emptyOutDir: true,
    rollupOptions: {
      input: {
        home: resolve(__dirname, "index.html"),
        showcase: resolve(__dirname, "showcase/index.html"),
        tutorial: resolve(__dirname, "tutorial/index.html"),
      },
    },
  },
}));

import { resolve } from "node:path";
import { defineConfig } from "vite";

// The build goes to ./docs at the repo root, which GitHub Pages serves at collab.me.vt.edu/agentic-tutorial/.
export default defineConfig(({ command }) => ({
  base: process.env.BASE || (command === "build" ? "/agentic-tutorial/" : "/"),
  server: {
    port: 5173,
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

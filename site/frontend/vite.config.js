import { resolve } from "node:path";
import { defineConfig } from "vite";

const backend = process.env.BACKEND_URL || "http://localhost:8000";

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      "/api": backend,
      "/assets": backend,
      "/ws": { target: backend.replace("http", "ws"), ws: true },
    },
  },
  build: {
    rollupOptions: {
      input: {
        home: resolve(__dirname, "index.html"),
        showcase: resolve(__dirname, "showcase/index.html"),
        tutorial: resolve(__dirname, "tutorial/index.html"),
      },
    },
  },
});

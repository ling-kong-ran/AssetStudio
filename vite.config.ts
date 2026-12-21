import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
// @ts-expect-error Node-only development middleware.
import core from "./vite.core.mjs";

export default defineConfig({
  base: "./",
  plugins: [react(), core],
  server: {
    watch: {
      ignored: ["**/.cache/**", "**/.review/**", "**/.venv/**", "**/release/**", "**/deliverables/**", "**/__pycache__/**"],
    },
  },
  build: {
    outDir: "dist",
    rollupOptions: {
      input: {
        main: resolve(__dirname, "index.html"),
      },
      output: {
        manualChunks(id) {
          if (id.includes("/three/build/three.core")) return "three-math";
          if (id.includes("/three/build/three.module")) return "three-renderer";
          if (id.includes("/node_modules/react")) return "react";
        },
      },
    },
  },
});

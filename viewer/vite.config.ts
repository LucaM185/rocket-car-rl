import { resolve } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  server: {
    port: 5173,
    host: "127.0.0.1",
  },
  build: {
    outDir: "dist",
    assetsDir: "assets",
    target: "es2022",
    rollupOptions: {
      input: {
        playground: resolve(__dirname, "index.html"),
        train: resolve(__dirname, "train.html"),
      },
    },
  },
});

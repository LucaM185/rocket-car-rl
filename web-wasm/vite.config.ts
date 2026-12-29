import { defineConfig, type Plugin } from "vite";

function wasmMimePlugin(): Plugin {
  return {
    name: "wasm-mime-header",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (req.url && req.url.split("?")[0].endsWith(".wasm")) {
          res.setHeader("Content-Type", "application/wasm");
        }
        next();
      });
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [wasmMimePlugin()],
  server: {
    port: 5174,
    host: "127.0.0.1",
  },
  build: {
    outDir: "dist",
    assetsDir: "assets",
    target: "es2022",
  },
});

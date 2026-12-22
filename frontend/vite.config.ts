import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";

// In dev, Vite serves the UI on :5173 and proxies /api to FastAPI on :8000,
// so the browser sees a single origin (no CORS round-trips during development).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(__dirname, "src") } },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/metrics": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/docs": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/openapi.json": { target: "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
  build: {
    chunkSizeWarningLimit: 600, // recharts + d3 is ~500 kB minified (140 kB gzip), loaded once and cached
    rollupOptions: {
      output: {
        // Split heavy, rarely-changing libraries into their own long-cacheable chunks.
        manualChunks: (id) => (id.includes("recharts") || id.includes("d3-") ? "charts" : id.includes("node_modules") ? "vendor" : undefined),
      },
    },
  },
});

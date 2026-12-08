import { defineConfig } from "vitest/config";

// The API has no CORS headers, so in dev and preview the browser calls /api on this
// origin and Vite forwards it to the local API (`make run-api`).
const apiProxy = {
  "/api": {
    target: "http://localhost:8000",
    changeOrigin: true,
    rewrite: (path: string) => path.replace(/^\/api/, ""),
  },
};

export default defineConfig({
  server: { proxy: apiProxy },
  preview: { proxy: apiProxy },
  test: { environment: "happy-dom" },
});

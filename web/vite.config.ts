import { readFile } from "node:fs/promises";
import path from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig, type Connect, type Plugin } from "vite";

// In production nginx serves the daily job's output at /data/ (see nginx.conf). This does the
// same for `npm run dev` and `npm run preview`. Set DASHBOARD_DATA to try another folder.
const dataFolder = process.env.DASHBOARD_DATA ?? path.resolve(import.meta.dirname, "../reports/live/public");

const serveData: Connect.NextHandleFunction = async (_req, res) => {
  try {
    const body = await readFile(path.join(dataFolder, "comparison.json"));
    res.setHeader("Content-Type", "application/json");
    res.setHeader("Cache-Control", "no-cache");
    res.end(body);
  } catch {
    res.statusCode = 404;
    res.end();
  }
};

const dashboardData: Plugin = {
  name: "dashboard-data",
  configureServer: (server) => void server.middlewares.use("/data/comparison.json", serveData),
  configurePreviewServer: (server) => void server.middlewares.use("/data/comparison.json", serveData),
};

export default defineConfig({ plugins: [react(), dashboardData] });

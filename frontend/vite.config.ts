import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development Vite serves the app on :5173 and forwards API + WebSocket
// traffic to the Python server on :8000.
const backend = process.env.RL_LAB_BACKEND ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": backend,
      "/ws": { target: backend.replace(/^http/, "ws"), ws: true },
    },
  },
});

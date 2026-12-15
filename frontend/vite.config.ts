import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    {
      // uPlot 1.6.32 forwards navigator.language to Intl at import time.
      // Some Linux shells expose "en-US@posix", which otherwise blanks the app.
      // Let Intl choose a valid browser default, without mutating globals.
      name: "flora-uplot-default-locale",
      enforce: "pre",
      transform(code, id) {
        if (!id.split("?")[0].endsWith("/uplot/dist/uPlot.esm.js")) return
        return code.replace("new Intl.NumberFormat(domEnv ? nav.language : 'en-US')", "new Intl.NumberFormat()")
      },
    },
  ],
  optimizeDeps: { exclude: ["uplot"] },
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": { target: "http://127.0.0.1:8765" },
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
  build: { chunkSizeWarningLimit: 2600 },
})

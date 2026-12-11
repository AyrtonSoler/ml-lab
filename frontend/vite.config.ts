import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development the UI talks to a local backend through this proxy (same origin, so cookies stay SameSite=Strict).
const backend = process.env.MLLAB_BACKEND ?? 'http://127.0.0.1:8700'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: backend, ws: true, changeOrigin: false },
    },
  },
  build: { sourcemap: false, chunkSizeWarningLimit: 1500 },
})

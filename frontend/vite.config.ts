import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// VITE_API_PROXY_TARGET selects the backend the Vite dev-server proxies to.
// Default: http://127.0.0.1:8001  (local development — DataLens backend on BACKEND_PORT=8001)
// Docker:  http://backend:8000    (set via VITE_API_PROXY_TARGET in docker-compose.yml)
const API_PROXY_TARGET = process.env.VITE_API_PROXY_TARGET ?? 'http://127.0.0.1:8001'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    tailwindcss(),
    react(),
  ],
  server: {
    port: 5173,
    proxy: {
      // Proxy API calls to FastAPI backend during development
      '/api': {
        target: API_PROXY_TARGET,
        changeOrigin: true,
      },
    },
  },
})

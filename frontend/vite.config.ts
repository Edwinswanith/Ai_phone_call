import { fileURLToPath, URL } from 'node:url'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// PORT and BACKEND_URL let the dashboard run beside another app on the default ports.
const port = Number(process.env.PORT) || 5173
const backend = process.env.BACKEND_URL || 'http://127.0.0.1:8000'

// The frontend never sees provider credentials: it only talks to the local
// FastAPI backend through this dev proxy.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  build: {
    rolldownOptions: { input: ['index.html', 'hospital.html'] },
  },
  server: {
    port,
    strictPort: true,
    proxy: {
      '/api/voice-lab/sana/microphone': { target: backend, changeOrigin: false, ws: true },
      '/api/mira/simulation/voice': { target: backend, changeOrigin: false, ws: true },
      '/api': { target: backend, changeOrigin: false },
    },
  },
})

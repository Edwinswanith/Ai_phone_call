import { fileURLToPath, URL } from 'node:url'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The frontend never sees provider credentials: it only talks to the local
// FastAPI backend through this dev proxy.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api/voice-lab/sana/microphone': { target: 'http://127.0.0.1:8000', changeOrigin: false, ws: true },
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: false },
    },
  },
})

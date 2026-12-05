import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 127.0.0.1, not "localhost": Node may resolve that to ::1, where uvicorn is not listening.
const backend = 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true, // the backend's CORS allow-list names this port
    proxy: {
      '/api': backend,
      '/health': backend,
      '/ready': backend,
      '/diagnose': backend,
    },
  },
})

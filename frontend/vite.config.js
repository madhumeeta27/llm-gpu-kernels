import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: './',
  // Preserve the browser's Host so POST requests pass the local origin check.
  server: { proxy: { '/api/live': { target: 'http://127.0.0.1:8765', changeOrigin: false } } },
  build: { chunkSizeWarningLimit: 2000 },
})

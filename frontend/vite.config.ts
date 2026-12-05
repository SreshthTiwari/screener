import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
// Static (GitHub Pages) build:  VITE_STATIC=1 VITE_BASE=/screener/ npm run build
export default defineConfig({ base: process.env.VITE_BASE || '/', plugins: [react()], server: { proxy: { '/api': 'http://127.0.0.1:8000' } } })

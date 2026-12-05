import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// Dev: Vite serves the SPA on 5173 and proxies the API to the FastAPI process on
// 8000, so the browser sees a single origin in both development and production.
// Prod: `npm run build` emits ../backend/frontend_dist, which FastAPI serves at "/".
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {
        target: process.env.VITE_API_TARGET ?? 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: '../backend/frontend_dist',
    emptyOutDir: true,
    sourcemap: false,
    target: 'es2020',
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        // Only split the two heavy, route-specific trees. React and its peers are
        // left to Rollup: forcing them into a manual chunk created a cycle between
        // the vendor and react chunks.
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined
          if (id.includes('three') || id.includes('@react-three')) return 'three'
          if (id.includes('framer-motion')) return 'motion'
          return undefined
        },
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
  },
})

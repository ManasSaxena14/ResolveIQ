/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv, type Plugin } from 'vite'

// During development the API runs on uvicorn (make api); Vite forwards API calls to it.
const API = process.env.RESOLVEIQ_API_URL ?? 'http://127.0.0.1:8000'
const API_PATHS = ['/analyze', '/batch', '/feedback', '/health', '/requests', '/stats']

/**
 * On free hosting the API sleeps when nobody uses it and takes up to a minute to start.
 * This puts a small script at the top of the page that asks the API for /health while
 * the page is still loading, so the API starts waking the moment someone opens the link,
 * before the app's own code has downloaded. The app reads that first answer (see
 * getHealth) instead of asking again. A preconnect opens the connection even earlier.
 */
function wakeApi(base: string): Plugin {
  const origin = /^https?:\/\//.test(base) ? new URL(base).origin : ''
  const url = JSON.stringify(`${base.replace(/\/$/, '')}/health`).replace(/</g, '\\u003c')
  return {
    name: 'resolveiq-wake-api',
    transformIndexHtml: () => [
      ...(origin
        ? [{ tag: 'link', attrs: { rel: 'preconnect', href: origin, crossorigin: '' }, injectTo: 'head' as const }]
        : []),
      {
        tag: 'script',
        children: `window.__resolveiqWake=fetch(${url},{cache:'no-store'});window.__resolveiqWake.catch(function(){})`,
        injectTo: 'head',
      },
    ],
  }
}

export default defineConfig(({ mode }) => ({
  plugins: [react(), wakeApi(loadEnv(mode, process.cwd(), 'VITE_').VITE_API_BASE ?? '')],
  server: {
    port: 5173,
    proxy: Object.fromEntries(API_PATHS.map((path) => [path, API])),
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    // File sync tools (iCloud) leave copies such as "App 2.tsx"; never test them.
    exclude: ['**/node_modules/**', '**/dist/**', '**/* [0-9]*'],
    css: false,
  },
}))

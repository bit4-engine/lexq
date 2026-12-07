import { defineConfig } from 'astro/config';
import react from '@astrojs/react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  site: 'https://bit4-engine.github.io',
  base: process.env.ASTRO_BASE || (process.env.GITHUB_ACTIONS ? '/lexq' : '/'),
  integrations: [react()],
  vite: {
    plugins: [tailwindcss()],
    optimizeDeps: {
      exclude: ['lexq_wasm'],
    },
  },
});

import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    // 开发期代理到后端，避免跨域问题（生产由 Nginx 或 serve.py 托管）
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8039',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
    },
  },
  build: {
    outDir: 'dist',
    chunkSizeWarningLimit: 2000,
    rollupOptions: {
      output: {
        // 手动分包：React 运行时、AntD、G6 等各自独立 chunk，避免单包过大并利用浏览器缓存
        manualChunks(id) {
          if (id.includes('node_modules')) {
            if (id.includes('@antv') || id.includes('g6') || id.includes('@ant-design')) {
              return 'vendor-g6-antd';
            }
            if (
              id.includes('react') ||
              id.includes('react-dom') ||
              id.includes('react-router') ||
              id.includes('scheduler')
            ) {
              return 'vendor-react';
            }
            if (id.includes('axios')) return 'vendor-axios';
          }
        },
      },
    },
  },
});

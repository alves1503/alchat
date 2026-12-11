import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Em desenvolvimento (npm run dev), /api é repassado ao backend em localhost:8000.
// Em produção, o nginx do container faz o mesmo proxy.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(__dirname, "src") } },
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
  build: {
    rollupOptions: {
      output: {
        // Separa bibliotecas grandes que mudam pouco: o navegador as mantém em cache entre versões do app.
        manualChunks: {
          react: ["react", "react-dom", "react-router-dom", "@tanstack/react-query"],
          markdown: ["react-markdown", "remark-gfm", "rehype-highlight"],
          // Só é baixado quando o robô da tela inicial aparece (import dinâmico no ChatPage).
          three: ["three"],
        },
      },
    },
  },
});

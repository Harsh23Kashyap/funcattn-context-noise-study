import { defineConfig, type Plugin } from "vite";
import { readFileSync } from "node:fs";

// Writes each claim's text from public/data.json into its slot in the page at build time, so the reading text does not
// wait for data.json, nothing shifts when it arrives, and the claims scan of dist/ sees every number the page prints.
function inlineClaims(): Plugin {
  const escape = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return {
    name: "inline-claims",
    transformIndexHtml(html) {
      const claims: { id: string; text: string }[] = JSON.parse(readFileSync(new URL("./public/data.json", import.meta.url), "utf8")).claims;
      const byId = new Map(claims.map((c) => [c.id, c.text]));
      return html.replace(/<span data-claim="(C\d+)"><\/span>/g, (_m, id: string) => {
        const text = byId.get(id);
        if (text === undefined) throw new Error(`claim ${id} is not in data.json`);
        return `<span data-claim="${id}">${escape(text).replace(/\d+(?:\.\d+)?e-\d+/g, (n) => `<span class="nowrap">${n}</span>`)}</span>`;
      });
    },
  };
}

// SITE_BASE is the path the host serves the site under; Codex sets it at deploy time.
export default defineConfig({
  base: process.env.SITE_BASE ?? "./",
  plugins: [inlineClaims()],
  build: { outDir: "dist", emptyOutDir: true, assetsInlineLimit: 0, rollupOptions: { input: { main: "index.html", notfound: "404.html" } } },
});

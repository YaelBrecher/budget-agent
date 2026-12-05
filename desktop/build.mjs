// Bundles the React UI into ../agent/web (served by the FastAPI sidecar). No Vite needed.
import * as esbuild from "esbuild";
import { copyFileSync, mkdirSync } from "node:fs";

const out = new URL("../agent/web/", import.meta.url).pathname;
mkdirSync(out, { recursive: true });
copyFileSync(new URL("index.html", import.meta.url), `${out}index.html`);

const options = {
  entryPoints: [new URL("src/main.jsx", import.meta.url).pathname],
  bundle: true,
  minify: true,
  format: "esm",
  target: ["es2020", "safari15"],
  jsx: "automatic",
  loader: { ".css": "css" },
  outfile: `${out}app.js`,
  define: { "process.env.NODE_ENV": '"production"' },
  nodePaths: process.env.NODE_PATH ? process.env.NODE_PATH.split(":") : [],
  logLevel: "info",
};

if (process.argv.includes("--watch")) {
  const ctx = await esbuild.context(options);
  await ctx.watch();
} else {
  await esbuild.build(options);
}

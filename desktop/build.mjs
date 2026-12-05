// Bundles the React UI into ../agent/web (served by the FastAPI sidecar). No Vite needed.
import * as esbuild from "esbuild";
import { copyFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

// fileURLToPath gives a valid path on Windows too (URL.pathname would be "/D:/...").
const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.join(here, "..", "agent", "web");
mkdirSync(out, { recursive: true });
copyFileSync(path.join(here, "index.html"), path.join(out, "index.html"));

const options = {
  entryPoints: [path.join(here, "src", "main.jsx")],
  bundle: true,
  minify: true,
  format: "esm",
  target: ["es2020", "safari15"],
  jsx: "automatic",
  loader: { ".css": "css" },
  outfile: path.join(out, "app.js"),
  define: { "process.env.NODE_ENV": '"production"' },
  nodePaths: process.env.NODE_PATH ? process.env.NODE_PATH.split(path.delimiter) : [],
  logLevel: "info",
};

if (process.argv.includes("--watch")) {
  const ctx = await esbuild.context(options);
  await ctx.watch();
} else {
  await esbuild.build(options);
}

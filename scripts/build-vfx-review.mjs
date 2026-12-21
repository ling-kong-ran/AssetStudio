// Build only. A preview can only be requested by the VFX workflow.
import {build} from "esbuild";
import path from "node:path";
import fs from "node:fs/promises";
import {fileURLToPath} from "node:url";
const root = fileURLToPath(new URL("../", import.meta.url));
const dir = path.join(root, ".cache", "vfx-render");
await fs.mkdir(dir, {recursive:true});
const result = await build({
  absWorkingDir: root,
  entryPoints: ["src/vfxReview.ts"],
  platform: "browser",
  format: "iife",
  globalName: "StudioReview",
  bundle: true,
  loader: { ".glsl": "text" },
  write: false,
  minify: true,
  target: "chrome124",
  define: { "import.meta.env.DEV":"false", "import.meta.env.PROD":"true", "process.env.NODE_ENV":'"production"' },
  // The worker has no UI. Do not include the editor's twelve translation dictionaries.
  plugins: [{
    name: "skip-locale-dictionaries",
    setup(b) {
      b.onLoad({filter:/[\\/]locales[\\/].+\.json$/}, () => ({loader:"json",contents:"{}"}));
    },
  }],
});
const temp = path.join(dir, "review-" + process.pid + ".js");
await fs.writeFile(temp, result.outputFiles[0].contents);
await fs.rename(temp, path.join(dir, "review.js"));

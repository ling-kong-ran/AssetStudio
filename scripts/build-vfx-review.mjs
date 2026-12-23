// The page behind core_daemon/vfx/stage.py, which takes pictures of effects and scenes.
import {build} from "esbuild";
import path from "node:path";
import fs from "node:fs/promises";
import {fileURLToPath} from "node:url";
const root = fileURLToPath(new URL("../", import.meta.url));
const dir = path.join(root, ".cache", "vfx-render");
await fs.mkdir(dir, {recursive:true});
const result = await build({
  absWorkingDir: root,
  entryPoints: ["src/vfx/review.ts"],
  platform: "browser",
  format: "iife",
  globalName: "StudioReview",
  bundle: true,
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
  }, {
    // The kernels of the gas solver, which Vite imports the same way.
    name: "raw-text",
    setup(b) {
      b.onResolve({filter:/\?raw$/}, (a) => ({path:path.join(a.resolveDir, a.path.slice(0, -4)),namespace:"raw"}));
      b.onLoad({filter:/.*/,namespace:"raw"}, async (a) => ({loader:"text",contents:await fs.readFile(a.path, "utf8")}));
    },
  }],
});
const temp = path.join(dir, "review-" + process.pid + ".js");
await fs.writeFile(temp, result.outputFiles[0].contents);
await fs.rename(temp, path.join(dir, "review.js"));

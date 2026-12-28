// The pages the daemon opens in a browser without a window (core_daemon/headless.py):
//   vfx    pictures of effects and their gas, for core_daemon/vfx/stage.py and gas.py
//   scene  pictures of scenes, for core_daemon/vfx/stage.py
//   ui     pictures and measurements of interfaces, for core_daemon/ui_design/look.py
//   model  the workshop's studio lighting for per-component material review
// node scripts/build-pages.mjs [page...]    all of them without a name
import {build} from "esbuild";
import path from "node:path";
import fs from "node:fs/promises";
import {fileURLToPath} from "node:url";
const root = fileURLToPath(new URL("../", import.meta.url));
const PAGES = {
  vfx: {entry:"src/vfx/review.ts", globalName:"StudioReview", file:"review.js"},
  scene: {entry:"src/scene/picture/page.tsx", globalName:"ScenePage", file:"scene.js"},
  ui: {entry:"src/uivector/page.tsx", globalName:"InterfacePage", file:"page.js"},
  model: {entry:"src/model/inspectPage.ts", globalName:"ModelPage", file:"inspect.js"},
};
for (const name of process.argv.length > 2 ? process.argv.slice(2) : Object.keys(PAGES)) {
  const page = PAGES[name];
  if (!page) throw new Error(`No page ${name}; there are ${Object.keys(PAGES).join(", ")}`);
  const dir = path.join(root, ".cache", `${name}-render`);
  await fs.mkdir(dir, {recursive:true});
  const result = await build({
    absWorkingDir: root,
    entryPoints: [page.entry],
    platform: "browser",
    format: "iife",
    globalName: page.globalName,
    bundle: true,
    write: false,
    minify: true,
    jsx: "automatic",
    target: "chrome124",
    define: { "import.meta.env.DEV":"false", "import.meta.env.PROD":"true", "process.env.NODE_ENV":'"production"' },
    // These pages have no text of their own. Do not include the editor's translation dictionaries.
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
  const temp = path.join(dir, `${process.pid}-${page.file}`);
  await fs.writeFile(temp, result.outputFiles[0].contents);
  await fs.rename(temp, path.join(dir, page.file));
}

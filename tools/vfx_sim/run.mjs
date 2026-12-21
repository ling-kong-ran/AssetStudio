#!/usr/bin/env node
// Runs one solver preset in Chromium's WebGPU and writes everything to one
// folder. No interactive steps; see docs/VFX_SIM.md.
//
//   node tools/vfx_sim/run.mjs --preset campfire --size 128 --frames 64 --out .cache/vfx_sim/campfire
//
// Options: --preset NAME  --size CELLS  --frames N  --out DIR  --scale N
//   --fields [--downsample F]  --no-bake  --shade  --stats  --bake-volumes
//   --no-confirm  --warmup S  --no-loop  --reference  --probe  --adapter auto|gpu|swiftshader
//   --browser PATH  --headed  --timeout MINUTES  --check-divergence
//   solver overrides: --vcycles N --jacobi N --smooth N --coarse-sweeps N
//   --cfl X --max-substeps N
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { connect } from "node:net";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve, sep } from "node:path";
import { homedir, platform } from "node:os";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "../..");

function parse(argv) {
  const o = { preset: "campfire", size: 48, adapter: "auto", timeout: 240, bake: true, confirm: true };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const value = () => {
      if (i + 1 >= argv.length) fail(`${a} needs a value`);
      return argv[++i];
    };
    if (a === "--preset") o.preset = value();
    else if (a === "--size") o.size = Number(value());
    else if (a === "--frames") o.frames = Number(value());
    else if (a === "--scale") o.scale = Number(value());
    else if (a === "--downsample") o.downsample = Number(value());
    else if (a === "--out") o.out = value();
    else if (a === "--adapter") o.adapter = value();
    else if (a === "--browser") o.browser = value();
    else if (a === "--timeout") o.timeout = Number(value());
    else if (a === "--fields") o.fields = true;
    else if (a === "--no-bake") o.bake = false;
    else if (a === "--shade") o.shade = true;
    else if (a === "--stats") o.stats = true;
    else if (a === "--bake-volumes") o.bakeVolumes = true;
    else if (a === "--no-confirm") o.confirm = false;
    else if (a === "--headed") o.headed = true;
    else if (a === "--probe") o.probe = true;
    else if (a === "--reference") o.reference = true;
    else if (a === "--check-divergence") o.checkDivergence = true;
    else if (a === "--mgtest") o.mgtest = true;
    else if (a === "--warmup") o.warmup = Number(value());
    else if (a === "--no-loop") o.loop = false;
    else if (["--vcycles", "--jacobi", "--smooth", "--coarse-sweeps", "--cfl", "--max-substeps"].includes(a))
      (o.solver ??= {})[a.slice(2).replace(/-(\w)/g, (_, c) => c.toUpperCase())] = Number(value());
    else if (a === "--help" || a === "-h") {
      console.log(readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").slice(1, 12).join("\n"));
      process.exit(0);
    } else fail(`Unknown argument ${a}`);
  }
  // Small run for checking another host number by number: no warmup and no
  // loop blending, so frame f is the plain state at t = f / fps.
  if (o.reference) Object.assign(o, { preset: "campfire", size: 32, frames: 16, warmup: 0, loop: false, fields: true, bakeVolumes: true, shade: true, stats: true, downsample: 1 });
  if (!o.out) o.out = join(".cache", "vfx_sim", o.reference ? "reference" : `${o.preset}_${o.size}`);
  o.out = resolve(o.out);
  return o;
}

function fail(message, code = 2) {
  console.error(`vfx-sim: ${message}`);
  process.exit(code);
}

async function bundle() {
  let esbuild;
  try {
    esbuild = await import("esbuild");
  } catch {
    fail("esbuild is missing; run npm install in the project first.");
  }
  const raw = {
    name: "raw",
    setup(b) {
      b.onResolve({ filter: /\?raw$/ }, (args) => ({ path: resolve(args.resolveDir, args.path.slice(0, -4)), namespace: "raw" }));
      b.onLoad({ filter: /.*/, namespace: "raw" }, (args) => ({ contents: readFileSync(args.path, "utf8"), loader: "text" }));
    },
  };
  const result = await esbuild.build({
    entryPoints: [join(HERE, "main.ts")], bundle: true, write: false, format: "esm", target: "es2022", plugins: [raw], logLevel: "silent",
  });
  return result.outputFiles[0].text;
}

function serve(script, out) {
  const page = readFileSync(join(HERE, "index.html"), "utf8").replace('src="./main.ts"', 'src="/main.js"');
  const server = createServer((req, res) => {
    const url = new URL(req.url, "http://localhost");
    if (req.method === "GET" && url.pathname === "/") {
      res.writeHead(200, { "content-type": "text/html" }).end(page);
    } else if (req.method === "GET" && url.pathname === "/main.js") {
      res.writeHead(200, { "content-type": "text/javascript" }).end(script);
    } else if (req.method === "PUT" && url.pathname.startsWith("/out/")) {
      const target = resolve(out, decodeURIComponent(url.pathname.slice(5)));
      if (!target.startsWith(out + sep)) return res.writeHead(400).end();
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        mkdirSync(dirname(target), { recursive: true });
        writeFileSync(target, Buffer.concat(chunks));
        res.writeHead(204).end();
      });
    } else if (url.pathname === "/favicon.ico") res.writeHead(204).end();
    else res.writeHead(404).end();
  });
  return new Promise((ok) => server.listen(0, "127.0.0.1", () => ok(server)));
}

function playwrightCaches() {
  const list = [process.env.PLAYWRIGHT_BROWSERS_PATH];
  if (platform() === "win32") list.push(join(process.env.LOCALAPPDATA ?? "", "ms-playwright"));
  else if (platform() === "darwin") list.push(join(homedir(), "Library", "Caches", "ms-playwright"));
  else list.push(join(homedir(), ".cache", "ms-playwright"));
  return list.filter((p) => p && existsSync(p));
}

async function findBrowser(chromium, wanted) {
  if (wanted) return existsSync(wanted) ? wanted : fail(`Browser not found at ${wanted}`);
  for (const env of ["VFX_SIM_BROWSER", "PLAYWRIGHT_CHROMIUM_EXECUTABLE"])
    if (process.env[env] && existsSync(process.env[env])) return process.env[env];
  try {
    if (existsSync(chromium.executablePath())) return chromium.executablePath();
  } catch {}
  // Any installed Playwright Chromium, newest first; the full browser before the headless shell.
  const names = { win32: ["chrome-win64/chrome.exe", "chrome-win/chrome.exe"], darwin: ["chrome-mac/Chromium.app/Contents/MacOS/Chromium", "chrome-mac-arm64/Chromium.app/Contents/MacOS/Chromium"] };
  const full = names[platform()] ?? ["chrome-linux64/chrome", "chrome-linux/chrome"];
  const shell = platform() === "win32" ? ["chrome-headless-shell-win64/chrome-headless-shell.exe"] : ["chrome-headless-shell-linux64/chrome-headless-shell", "chrome-headless-shell-mac-arm64/chrome-headless-shell", "chrome-headless-shell-mac-x64/chrome-headless-shell"];
  for (const [prefix, files] of [["chromium-", full], ["chromium_headless_shell-", shell]])
    for (const cache of playwrightCaches()) {
      const dirs = readdirSync(cache).filter((d) => d.startsWith(prefix) && /\d+$/.test(d)).sort((a, b) => Number(b.split("-").pop()) - Number(a.split("-").pop()));
      for (const d of dirs) for (const f of files) if (existsSync(join(cache, d, f))) return join(cache, d, f);
    }
  for (const p of ["/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"])
    if (existsSync(p)) return p;
  fail("No Chromium found. Install one with `npx playwright install chromium` or pass --browser PATH.");
}

// Chromium's GPU process needs an X display on Linux even when headless;
// without one WebGPU reports no adapter. Start a private Xvfb if needed.
function xAlive(name) {
  const m = /^:(\d+)/.exec(name ?? "");
  if (!m) return Promise.resolve(Boolean(name));
  return new Promise((ok) => {
    const s = connect(`/tmp/.X11-unix/X${m[1]}`);
    s.on("connect", () => { s.destroy(); ok(true); });
    s.on("error", () => ok(false));
  });
}

async function display() {
  if (platform() !== "linux" || (await xAlive(process.env.DISPLAY))) return null;
  const xvfb = ["/usr/bin/Xvfb", "/usr/local/bin/Xvfb"].find(existsSync);
  if (!xvfb) {
    console.warn("vfx-sim: no DISPLAY and no Xvfb; WebGPU may report no adapter.");
    return null;
  }
  for (let n = 90 + (process.pid % 50); n < 200; n++) {
    if (existsSync(`/tmp/.X11-unix/X${n}`) || existsSync(`/tmp/.X${n}-lock`)) continue;
    const proc = spawn(xvfb, [`:${n}`, "-screen", "0", "1280x1024x24", "-nolisten", "tcp"], { stdio: "ignore" });
    await new Promise((ok) => setTimeout(ok, 600));
    if (proc.exitCode === null) return { proc, display: `:${n}` };
  }
  console.warn("vfx-sim: could not start Xvfb.");
  return null;
}

const FLAGS = {
  gpu: ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist", ...(platform() === "linux" ? ["--enable-features=Vulkan"] : [])],
  swiftshader: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--use-webgpu-adapter=swiftshader"],
};

async function probe(page) {
  return page.evaluate(async () => {
    if (!navigator.gpu) return null;
    const a = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!a) return null;
    const i = a.info ?? {};
    return { vendor: i.vendor, architecture: i.architecture, description: i.description, maxTextureDimension3D: a.limits.maxTextureDimension3D, maxStorageTexturesPerShaderStage: a.limits.maxStorageTexturesPerShaderStage, maxBufferSize: a.limits.maxBufferSize, features: [...a.features] };
  });
}

async function main() {
  const o = parse(process.argv.slice(2));
  let chromium;
  try {
    ({ chromium } = await import("playwright"));
  } catch {
    fail("playwright is missing; run npm install in the project first.");
  }
  mkdirSync(o.out, { recursive: true });
  const script = await bundle();
  const server = await serve(script, o.out);
  const base = `http://127.0.0.1:${server.address().port}/`;
  const executablePath = await findBrowser(chromium, o.browser);
  const x = await display();
  const env = { ...process.env, ...(x ? { DISPLAY: x.display } : {}) };
  let browser, page, adapter, mode;
  const cleanup = async () => {
    await browser?.close().catch(() => {});
    server.close();
    x?.proc.kill();
  };
  const modes = o.adapter === "auto" ? ["gpu", "swiftshader"] : [o.adapter];
  for (const m of modes) {
    if (!FLAGS[m]) fail(`--adapter must be auto, gpu or swiftshader`);
    browser = await chromium.launch({ executablePath, headless: !o.headed, args: FLAGS[m], env });
    page = await browser.newPage();
    await page.goto(base + "?probe");
    adapter = await probe(page).catch(() => null);
    if (adapter) { mode = m; break; }
    await browser.close();
    browser = null;
  }
  if (!adapter) {
    await cleanup();
    fail(`No WebGPU adapter in ${executablePath} (tried ${modes.join(", ")}). On Linux a DISPLAY or Xvfb is needed; on a machine without a GPU use --adapter swiftshader.`, 3);
  }
  console.log(`vfx-sim: browser ${executablePath}`);
  console.log(`vfx-sim: adapter (${mode}) ${JSON.stringify(adapter)}`);
  if (/swiftshader/i.test(`${adapter.architecture} ${adapter.description}`))
    console.warn("vfx-sim: WARNING this is SwiftShader, Chromium's CPU fallback: results are correct but timings say nothing about a GPU.");
  if (o.probe) {
    writeFileSync(join(o.out, "adapter.json"), JSON.stringify({ mode, executablePath, adapter }, null, 1) + "\n");
    await cleanup();
    return;
  }
  page.on("console", (m) => {
    const t = m.text();
    if (t.startsWith("[vfx-sim] ")) console.log(t.slice(10));
    else if (m.type() === "error") console.error("page: " + t);
  });
  page.on("pageerror", (e) => console.error("page error: " + e.message));
  let crashed = "";
  page.on("crash", () => { crashed = "the page crashed (renderer or GPU process died, often out of memory)"; });
  browser.on("disconnected", () => { crashed ||= "the browser exited unexpectedly"; });
  const q = new URLSearchParams({ preset: o.preset, size: String(o.size), sink: "1" });
  for (const k of ["frames", "scale", "downsample", "warmup"]) if (o[k] !== undefined) q.set(k, String(o[k]));
  if (o.loop === false) q.set("loop", "0");
  for (const k of ["fields", "shade", "stats", "bakeVolumes", "checkDivergence"]) if (o[k]) q.set(k, "1");
  for (const [k, v] of Object.entries(o.solver ?? {})) q.set(k, String(v));
  if (!o.bake) q.set("bake", "0");
  if (!o.confirm) q.set("confirm", "0");
  if (o.mgtest) q.set("mgtest", "1");
  const started = Date.now();
  await page.goto(base + "?" + q);
  let result;
  try {
    await page.waitForFunction(() => window.__vfx && window.__vfx.state !== "running", null, { timeout: o.timeout * 60000, polling: 500 });
    result = await page.evaluate(() => ({ state: window.__vfx.state, error: window.__vfx.error }));
  } catch (e) {
    result = { state: "error", error: crashed || `timed out after ${o.timeout} min (${e.message.split("\n")[0]})` };
  }
  await cleanup();
  if (result.state !== "done") fail(`run failed: ${result.error}`, 1);
  if (o.mgtest) return;
  const report = JSON.parse(readFileSync(join(o.out, "report.json"), "utf8"));
  report.browser = { executablePath, mode, wallSeconds: (Date.now() - started) / 1000 };
  writeFileSync(join(o.out, "report.json"), JSON.stringify(report, null, 1) + "\n");
  console.log(`vfx-sim: ${o.preset} at ${report.grid.join("x")}, timings (ms) ${JSON.stringify(report.timingMs)}`);
  console.log(`vfx-sim: wrote ${o.out}`);
}

main().catch((e) => fail(e?.stack ?? String(e), 1));

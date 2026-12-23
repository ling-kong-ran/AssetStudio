import { defineConfig, chromium } from "@playwright/test";
import { existsSync } from "node:fs";
import { join } from "node:path";

function findBrowser() {
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE)
    return process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;
  if (existsSync(chromium.executablePath())) return chromium.executablePath();
  const programFolders = [
    process.env["ProgramFiles(x86)"],
    process.env.ProgramFiles,
    process.env.LOCALAPPDATA,
  ];
  const edge = programFolders
    .filter((folder): folder is string => Boolean(folder))
    .map((folder) =>
      join(folder, "Microsoft", "Edge", "Application", "msedge.exe"),
    );
  return edge.find((browser) => existsSync(browser));
}

// A dev server already listening on the port is reused, whatever checkout it serves: when several checkouts
// run browser tests on one machine, give each its own PLAYWRIGHT_PORT.
const port = Number(process.env.PLAYWRIGHT_PORT) || 4177;
const baseURL = `http://127.0.0.1:${port}`;
export default defineConfig({
  testDir: "./tests",
  globalSetup: "./tests/global-setup.ts",
  workers: 1,
  // Limits for something that never happens, not for how fast it is: the browser draws WebGL in software, and with twice as much
  // work on the machine as it has cores, opening a workshop took 40 s, one click 28 s and reading a value 17 s.
  timeout: 300_000,
  expect: { timeout: 60_000 },
  use: {
    browserName: "chromium",
    baseURL,
    viewport: { width: 1440, height: 900 },
    // Tests assert the Chinese source text; the app picks its first-run language from the browser.
    locale: "zh-CN",
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
    launchOptions: { executablePath: findBrowser() },
  },
  webServer: {
    command: `npm run dev -- --port ${port} --strictPort`,
    url: baseURL,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
    env: {
      ...process.env,
      // Use reproducible prompt plans without requiring an external AI provider.
      ASSET_STUDIO_PLANNER_MODE: process.env.ASSET_STUDIO_PLANNER_MODE || "offline",
      ASSET_STUDIO_DATA_DIR: join(process.cwd(), ".cache", "pw-data"),
    },
  },
});

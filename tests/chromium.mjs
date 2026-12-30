import "./test-temp.mjs";
import { realpathSync, statSync } from "node:fs";
import { basename } from "node:path";
import { chromium } from "@playwright/test";

// Browser tests, including the warm-up and the standalone editor check, must never
// fall through to a system browser or a different revision from a cache search.
export function testChromium() {
  const setting = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;
  const executable = setting ?? chromium.executablePath();
  const check = file => {
    if (["msedge", "msedge.exe", "microsoft edge", "microsoft-edge", "microsoft-edge-stable"].includes(basename(file).toLowerCase()))
      throw new Error("Edge cannot run AssetStudio browser tests. Set PLAYWRIGHT_CHROMIUM_EXECUTABLE to standalone Chromium.");
  };
  check(executable);
  if (!statSync(executable, { throwIfNoEntry: false })?.isFile())
    throw new Error(setting === undefined ? "Run npx playwright install chromium --no-shell" : "Check PLAYWRIGHT_CHROMIUM_EXECUTABLE.");
  const real = realpathSync(executable);
  check(real);
  return real;
}

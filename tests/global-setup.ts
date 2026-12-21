import { chromium, type FullConfig } from "@playwright/test";

// The dev server compiles the app on its first page load, which on a busy machine takes longer than one test's
// timeout and used to fail whichever spec ran first. Load the app once here, with room to spare.
export default async function warmUp(config: FullConfig) {
  const { baseURL, launchOptions } = config.projects[0].use;
  const browser = await chromium.launch(launchOptions);
  try {
    const page = await browser.newPage();
    await page.goto(baseURL!, { timeout: 300_000, waitUntil: "load" });
    await page.locator("#root > *").first().waitFor({ timeout: 300_000 });
  } finally {
    await browser.close();
  }
}

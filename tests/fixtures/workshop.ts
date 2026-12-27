import { expect, type Page } from "@playwright/test";

/** Goes to one of the places of the app. The navigation is redrawn while the app loads (the language file, the lazy workshop), so this
 *  clicks until it took. */
export async function goTo(page: Page, name: string) {
  const nav = page.getByRole("button", { name, exact: true });
  await expect(async () => {
    await nav.click({ timeout: 20_000 });
    await expect(nav).toHaveAttribute("aria-current", "page", { timeout: 10_000 });
  }).toPass({ timeout: 120_000 });
}

/** Opens the app and goes there. */
export async function openIn(page: Page, name: string) {
  await page.goto("/");
  await goTo(page, name);
}

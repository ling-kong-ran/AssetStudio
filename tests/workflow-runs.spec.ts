import { expect, test, type Route } from "@playwright/test";
import { Fake, openWith, SLOW, STANDARD } from "./fixtures/workflows";

/* The runs of a project as the page finds them by itself: the one that is under way, the list in the top bar, and what a
   review proposes beside its pictures. */

/** A daemon that is still starting while the page is open already. */
class Starting extends Fake {
  up = false;
  misses = 0;
  async handle(route: Route) {
    if (!this.up && new URL(route.request().url()).pathname.endsWith("/workflow/runs")) {
      this.misses++;
      return route.fulfill({ status: 503, json: { message: "starting" } });
    }
    return super.handle(route);
  }
}

test("打开时服务还没起来：起来以后，正在做的那一个自己显示出来", async ({ page }) => {
  const fake = new Starting(STANDARD);
  fake.runs = [fake.run("run-1", "sfx.standard")];
  fake.ask({ kind: "audio_review", title: "试听确认", options: [{ action: "approve", label: "入库", style: "primary" }] });
  await openWith(page, fake, "音效工坊");
  await expect.poll(() => fake.misses, { timeout: SLOW }).toBeGreaterThan(3);
  fake.up = true;
  await expect(page.getByRole("dialog", { name: "试听确认" })).toBeVisible({ timeout: 20_000 });
});

test("运行列表打开着的时候不换位置：新增的排在最后，点哪一行就是哪一行", async ({ page }) => {
  const fake = new Fake(STANDARD), now = Date.now() / 1000;
  fake.runs = [
    fake.run("a", "vfx.standard", { title: "甲", updatedAt: now - 10 }),
    fake.run("b", "sfx.standard", { title: "乙", updatedAt: now - 20 }),
    fake.run("c", "scene.standard", { title: "丙", updatedAt: now - 30, status: "completed", passed: true }),
  ];
  await openWith(page, fake, "UI 矢量");
  const button = page.getByRole("button", { name: "工作流任务" }), rows = page.getByRole("menuitem");
  const places = () => rows.evaluateAll((all) => all.map((one) => ({ name: one.querySelector("span")!.textContent!, y: one.getBoundingClientRect().top })));
  await expect(button).toContainText("2");
  await button.click();
  const before = await places();
  expect(before.slice(0, 3).map((one) => one.name)).toEqual(["甲", "乙", "丙"]);

  const [a, b] = fake.runs;
  Object.assign(a, { status: "completed", passed: true });
  Object.assign(b, { updatedAt: now + 50, currentLabel: "混音" });
  fake.runs.unshift(fake.run("d", "motion.standard", { title: "丁", updatedAt: now + 60 }));
  await expect(rows.last()).toContainText("丁", { timeout: 20_000 });
  expect((await places()).slice(0, -1)).toEqual(before);
  await expect(rows.nth(0)).toContainText("已完成");
  await expect(rows.nth(1)).toContainText("混音");
  await rows.nth(1).click();
  await expect(page.getByRole("button", { name: "音效工坊", exact: true })).toHaveAttribute("aria-current", "page", { timeout: SLOW });

  await button.click();
  expect((await places()).slice(0, 4).map((one) => one.name)).toEqual(["丁", "乙", "甲", "丙"]);
});

test("整机复核建议改材质：写明每种材质改什么、用在哪些部件，一次答复就采用", async ({ page }) => {
  const fake = new Fake(STANDARD), entry = ["aabbcc", 0.25, 0.2, { clearcoat: [0.6, 0.1] }, 0, 1, 1];
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  fake.ask({
    kind: "viewport_review", title: "整机高模定版", summary: "复核评分 7.0", options: [{ action: "approve", label: "定版", style: "primary" }, { action: "revise", label: "返工选中的件", style: "secondary" }],
    data: { finishes: [{ id: "skin", entry, changes: { color: ["445566", "aabbcc"], roughness: [0.55, 0.25], surface: [{}, { clearcoat: [0.6, 0.1] }] }, parts: [{ id: "a", label: "船身" }, { id: "c", label: "c" }] }] },
  });
  await openWith(page, fake, "3D 模型");
  const proposed = page.getByRole("region", { name: "复核建议改的材质" });
  await expect(proposed).toContainText(/skin.*#445566 → .*#aabbcc.*粗糙度 0\.55 → 0\.25.*表面细节也会变.*用在 船身 \/ c/, { timeout: SLOW });
  await proposed.getByRole("button", { name: "按建议改材质" }).click();
  await expect.poll(() => fake.answers).toEqual([{ interruptId: "q-1", action: "revise", formValues: { palettePatch: { skin: entry } }, selectedParts: ["a", "c"] }]);
});

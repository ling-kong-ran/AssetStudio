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

test("切到另一任务时立即撤下上一任务的操作，等详情回来再显示", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const now = Date.now() / 1000;
  fake.runs = [
    fake.run("first", "sfx.standard", { title: "先前的任务", updatedAt: now, status: "failed", error: "上一份失败记录", recoverable: true }),
    fake.run("later", "sfx.standard", { title: "尚未读完的任务", updatedAt: now - 3, status: "failed", error: "新的失败记录", recoverable: true }),
  ];
  await openWith(page, fake, "音效工坊");
  await expect(page.getByText("上一份失败记录", {exact: true})).toBeVisible({timeout: SLOW});
  const retry = page.getByRole("button", {name: "重试", exact: true});
  await expect(retry).toBeVisible();
  let unblock!: () => void;
  const requested = new Promise<void>(done => { unblock = done; });
  await page.route("**/__studio/api/workflow/runs/later", async route => {
    await requested;
    await fake.handle(route);
  });
  try {
    await page.getByRole("button", {name: "工作流任务"}).click();
    await page.getByRole("menuitem", {name: /尚未读完的任务/}).click();
    await expect(page.getByRole("status").filter({hasText: "读取中…"})).toBeVisible();
    await expect(page.getByText("上一份失败记录", {exact: true})).toHaveCount(0);
    await expect(retry).toHaveCount(0);
  } finally {
    unblock();
  }
  await expect(page.getByText("新的失败记录", {exact: true})).toBeVisible();
  await expect(retry).toBeVisible();
});

test("顶栏任务的长标题和状态在窗口内换行，缩窄后也能滚到最后一项", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const text = "半途" + "Q".repeat(96) + "一整行的最后一段";
  const latest = Date.now() / 1000;
  fake.runs = [fake.run("long", "vfx.standard", { title: "半途", requestText: text, updatedAt: latest }),
    ...Array.from({length: 9}, (_, i) => fake.run("extra-" + i, "sfx.standard", { title: "特殊记录" + i + "长".repeat(65), updatedAt: latest - i - 1 }))];
  await openWith(page, fake, "UI 矢量");
  const button = page.getByRole("button", {name: "工作流任务"});
  await expect(button).toContainText("10", {timeout: SLOW});
  await button.click();
  const menu = page.getByRole("menu", {name: "工作流任务"});
  const first = menu.getByRole("menuitem").filter({ hasText: text });
  await expect(first).toHaveCount(1);
  for (const width of [1440, 1024, 820]) {
    await page.setViewportSize({ width, height: 560 });
    await expect.poll(() => menu.evaluate(el => {
      const r = el.getBoundingClientRect();
      return r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight &&
        el.scrollWidth === el.clientWidth && el.scrollHeight > el.clientHeight &&
        [...el.querySelectorAll("button")].every(b => b.scrollWidth <= b.clientWidth && b.scrollHeight <= b.clientHeight);
    })).toBe(true);
    await first.scrollIntoViewIfNeeded();
    await expect(first.locator(".meta")).toBeInViewport({ ratio: 1 });
  }
  const last = menu.getByRole("menuitem").last();
  await first.press("End");
  await expect(last).toBeFocused();
  await expect(last).toBeInViewport({ratio: 1});
  await last.press("Home");
  await expect(first).toBeFocused();
  await expect(first.locator(".meta")).toBeInViewport({ratio: 1});
  await first.press("ArrowUp");
  await expect(last).toBeFocused();
  await expect(last).toBeInViewport({ratio: 1});
  await last.press("Escape");
  await expect(button).toBeFocused();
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

test("两个任务使用相同的问题编号，切换复核和新建仍各有自己的草稿", async ({page}) => {
  const fake = new Fake(STANDARD);
  for (const [id, title] of [["two", "第二个音效"], ["one", "第一个音效"]]) {
    fake.runs.unshift(fake.run(id, "sfx.standard", {title, updatedAt: id === "one" ? 20 : 10}));
    fake.ask({ title: "试听确认", summary: title, options: [
      {action: "revise", label: "按意见修改", style: "secondary", requiresNote: true},
      {action: "approve", label: "确认", style: "primary"},
    ] });
  }
  await openWith(page, fake, "音效工坊");
  const input = page.getByRole("textbox", {name: /AI 指令栏$/});
  const tasks = page.getByRole("button", {name: "工作流任务"});
  const open = async (title: string) => {
    await tasks.click();
    await page.getByRole("menuitem", {name: new RegExp(title)}).click();
    await expect(page.getByText(title, {exact: true}).first()).toBeVisible();
  };
  await expect(tasks).toContainText("待确认 2");
  await expect(page.getByText("第一个音效", {exact: true}).first()).toBeVisible();
  await input.fill("保留第一个的尾音");
  await page.getByRole("button", {name: "新建任务", exact: true}).click();
  await expect(input).toHaveValue("");
  await input.fill("新做一段");
  await page.getByRole("button", {name: "答复「试听确认」"}).click();
  await expect(input).toHaveValue("保留第一个的尾音");
  await open("第二个音效");
  await expect(input).toHaveValue("");
  await input.fill("只修改第二个");
  await open("第一个音效");
  await expect(input).toHaveValue("保留第一个的尾音");
  await page.getByRole("button", {name: "新建任务", exact: true}).click();
  await expect(input).toHaveValue("新做一段");
  await open("第二个音效");
  await expect(input).toHaveValue("只修改第二个");
  const sent = page.waitForRequest("**/workflow/runs/two/resume");
  await input.press("Enter");
  expect((await sent).postDataJSON()).toMatchObject({ interruptId: "q-1", note: "只修改第二个" });
  expect(fake.started).toHaveLength(0);
  await open("第一个音效");
  await expect(input).toHaveValue("新做一段");
  await page.getByRole("button", {name: "答复「试听确认」"}).click();
  await expect(input).toHaveValue("保留第一个的尾音");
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

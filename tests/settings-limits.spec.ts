import { expect, test, type Page } from "@playwright/test";

type Row = { id: string; name: string; value: number; standard: number; unit: string; why: string; whole: boolean; fixed: boolean };

const rows = (): { id: string; name: string; limits: Row[] }[] => [
  { id: "wait", name: "最长等待时间", limits: [
    { id: "wait.blender", name: "Blender 的一个步骤", value: 10, standard: 10, unit: "分钟", why: "Blender 卡住时不会自己退出，到时间就停下并报错。文件越大，程序会自动多等一些", whole: false, fixed: false },
    { id: "wait.answer", name: "模型回答一次", value: 7, standard: 7, unit: "分钟", why: "模型要先思考再回答；连接断了却没有报错时，靠这个时间停下来", whole: false, fixed: false }] },
  { id: "again", name: "自动重来", limits: [
    { id: "again.answer", name: "不合格的回答退回修改", value: 2, standard: 2, unit: "次", why: "每退一次就多问一次模型，要花时间和额度；改了几次还不对，一般再问也不会对。3D 模型的部件做得不合格时也这样退回", whole: true, fixed: false }] },
  { id: "disk", name: "磁盘占用", limits: [
    { id: "disk.gas", name: "气体的模拟结果", value: 2, standard: 2, unit: "GB", why: "留着就不用重新模拟。超过时先删最久没用的，再用到时会重新算", whole: false, fixed: false }] },
  { id: "format", name: "格式和显卡的上限", limits: [
    { id: "format.texture_side", name: "贴图的边长", value: 16384, standard: 16384, unit: "像素", why: "显卡和游戏引擎打不开更大的贴图", whole: true, fixed: true }] },
];

async function open(page: Page, { locale = "zh-CN", theme = "dark", unreadable = null as string | null, broken = false } = {}) {
  const groups = rows();
  const sent: { id: string; value: number | null }[] = [];
  const state = { broken };
  await page.addInitScript(([loc, look]) => {
    localStorage.setItem("asset-studio.theme", look);
    localStorage.setItem("assetstudio.locale", loc);
  }, [locale, theme]);
  await page.route("**/__studio/api/production/limits", (r) => state.broken
    ? r.fulfill({ status: 500, json: { detail: "读不出来" } }) : r.fulfill({ json: { groups, unreadable } }));
  await page.route("**/__studio/api/production/limits/*", async (r) => {
    const id = new URL(r.request().url()).pathname.split("/").pop()!;
    const { value } = r.request().postDataJSON() as { value: number | null };
    sent.push({ id, value });
    if (value === 0) return r.fulfill({ status: 422, json: { detail: "要填大于 0 的数" } });
    const row = groups.flatMap((g) => g.limits).find((l) => l.id === id)!;
    row.value = value ?? row.standard;
    await r.fulfill({ json: { groups, unreadable: null } });
  });
  await page.goto("/");
  await expect.poll(async () => {
    await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "limits" } })));
    return page.locator('.sw-window[data-pane="limits"]').count();
  }).toBeGreaterThan(0);
  return { sent, state, pane: page.locator('.sw-window[data-pane="limits"] .sw-pane') };
}

test("改一项：离开输入框就保存，可以恢复默认，由格式决定的只显示", async ({ page }) => {
  const { sent, pane } = await open(page);
  await expect(pane.getByText("全部是默认值")).toBeVisible();
  const blender = pane.getByLabel("Blender 的一个步骤");
  await blender.fill("12.5");
  expect(sent).toEqual([]);
  await blender.press("Enter");
  await expect(pane.getByText("改过 1 项")).toBeVisible();
  await expect(blender).toHaveValue("12.5");
  await pane.getByRole("button", { name: "恢复默认（10 分钟）" }).click();
  await expect(blender).toHaveValue("10");
  await expect(pane.getByText("全部是默认值")).toBeVisible();
  expect(sent).toEqual([{ id: "wait.blender", value: 12.5 }, { id: "wait.blender", value: null }]);
  await expect(pane.getByText("16384 像素")).toBeVisible();
  await expect(pane.getByLabel("贴图的边长")).toHaveCount(0);
  if (process.env.WF_SHOTS) {
    await blender.fill("20");
    await blender.press("Enter");
    await expect(pane.getByText("改过 1 项")).toBeVisible();
    await page.screenshot({ path: `${process.env.WF_SHOTS}/limits-dark.png` });
  }
});

test("不能用的数写明原因，填的内容还在", async ({ page }) => {
  const { pane } = await open(page, { theme: "light", unreadable: "改过的限制读不出来（limits.json：不是数字），现在按默认值执行。" });
  await expect(pane.getByText("现在按默认值执行", { exact: false })).toBeVisible();
  const blender = pane.getByLabel("Blender 的一个步骤");
  await blender.fill("0");
  await blender.press("Enter");
  await expect(pane.getByRole("alert")).toHaveText("要填大于 0 的数");
  await expect(blender).toHaveValue("0");
  if (process.env.WF_SHOTS) await page.screenshot({ path: `${process.env.WF_SHOTS}/limits-light.png` });
  await blender.fill("6");
  await blender.press("Enter");
  await expect(pane.getByRole("alert")).toHaveCount(0);
  await expect(blender).toHaveValue("6");
});

test("读不到时说出原因，可以重试", async ({ page }) => {
  const { state, pane } = await open(page, { broken: true });
  await expect(pane.getByRole("alert")).toContainText("读不出来");
  state.broken = false;
  await pane.getByRole("button", { name: "重试" }).click();
  await expect(pane.getByLabel("模型回答一次")).toHaveValue("7");
});

test("长的语言里不溢出", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  const { pane } = await open(page, { locale: "de" });
  await expect(pane.locator(".sw-row")).toHaveCount(5);
  expect(await pane.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
  const widths = await pane.locator(".nf").evaluateAll((all) => all.map((one) => one.getBoundingClientRect().width));
  expect(new Set(widths).size, `${widths}`).toBe(1); // whatever the unit is
  if (process.env.WF_SHOTS) await page.screenshot({ path: `${process.env.WF_SHOTS}/limits-de.png` });
});

import { expect, test, type Page } from "@playwright/test";

/** A request the daemon refuses because of an attachment gives the files back, so that the retry does not go without them. */

async function openDrawer(page: Page) {
  await expect(async () => {
    if (!(await page.locator(".as-agent-input-row").isVisible())) await page.keyboard.press("Control+k");
    await expect(page.locator(".as-agent-input-row")).toBeVisible({ timeout: 2000 });
  }).toPass();
  return page.locator("aside").filter({ has: page.locator(".as-agent-input-row") });
}

test("附件被拒绝后回到输入框，移除打不开的文件后重试会带上其余附件", async ({ page }) => {
  const sent: { message: string; context: { attachments?: { name: string }[] } }[] = [];
  await page.route("**/__studio/api/production/agent-attachments?*", (r) => {
    const name = new URL(r.request().url()).searchParams.get("name")!;
    return r.fulfill({ json: { ok: true, attachment: { id: name, name, path: `/library/agent_attachments/${name}`, size: 4, mime: "", kind: "file" } } });
  });
  await page.route("**/__studio/api/production/ai/agent/turn", (r) => {
    const body = r.request().postDataJSON() as (typeof sent)[number];
    sent.push(body);
    if (body.context.attachments?.some((a) => a.name === "notes.txt"))
      return r.fulfill({ status: 422, json: { detail: "打不开 notes.txt" } });
    return r.fulfill({ json: { ok: true, turn: { id: "t1", prompt: body.message, status: "completed", reply: "好的", events: [], toolLogs: [] } } });
  });
  await page.goto("/");
  const drawer = await openDrawer(page);
  await drawer.locator('input[type="file"]').setInputFiles([
    { name: "sketch.png", mimeType: "image/png", buffer: Buffer.from("x") }, { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("y") }]);
  const tray = drawer.locator(".as-agent-attach-tray");
  await expect(tray).toContainText("notes.txt");
  await drawer.locator("textarea").fill("照着做");
  await drawer.locator(".as-send-btn").click();

  await expect(drawer.getByText("打不开 notes.txt")).toBeVisible();
  await expect(tray).toContainText("sketch.png");
  await expect(tray).toContainText("notes.txt");
  await tray.locator(".wa-attach-chip", { hasText: "notes.txt" }).getByRole("button").click();
  await drawer.getByRole("button", { name: "重试" }).click();
  await expect.poll(() => sent.length).toBe(2);
  expect(sent.map((s) => (s.context.attachments ?? []).map((a) => a.name))).toEqual([["sketch.png", "notes.txt"], ["sketch.png"]]);
  expect(sent[1].message).toBe("照着做");
  await expect(tray).toHaveCount(0);
});

const asked = (n: number) => Array.from({ length: n }, (_, i) => ({ name: `p${i + 1}.png`, mimeType: "image/png", buffer: Buffer.from(`${i}`) }));

test("超过一次能附加的数量时说出没有加入的文件，先加入的不会被挤掉", async ({ page }) => {
  await page.route("**/__studio/api/production/agent-attachments?*", (r) => {
    const name = new URL(r.request().url()).searchParams.get("name")!;
    if (name === "p2.png") return r.fulfill({ status: 422, json: { detail: "p2.png 是空文件" } });
    return r.fulfill({ json: { ok: true, attachment: { id: name, name, path: `/library/agent_attachments/${name}`, size: 4, mime: "", kind: "file" } } });
  });
  await page.goto("/");
  const drawer = await openDrawer(page);
  await drawer.locator('input[type="file"]').setInputFiles(asked(9));
  const chips = drawer.locator(".as-agent-attach-tray .wa-attach-chip");
  await expect(drawer.getByText("一次最多附加 6 个文件，没有加入：p8.png, p9.png")).toBeVisible();
  await expect(drawer.getByText("p2.png 是空文件")).toBeVisible();
  await expect(chips).toHaveText(["p1.png", "p3.png", "p4.png", "p5.png", "p6.png", "p7.png"].map((name) => new RegExp(name)));
  await drawer.locator('input[type="file"]').setInputFiles([{ ...asked(1)[0], name: "late.png" }]);
  await expect(drawer.getByText("没有加入：late.png")).toBeVisible();
  await expect(chips).toHaveCount(6);
});

test("之前的图片随历史一起再发，没答成的和停下的也带，只有回答过的写明是谁", async ({ page }) => {
  type Said = { content: string; attachments?: { name: string }[]; shownTo?: unknown };
  const sent: { message: string; history: Said[] }[] = [];
  await page.route("**/__studio/api/production/agent-attachments?*", (r) => {
    const name = new URL(r.request().url()).searchParams.get("name")!;
    return r.fulfill({ json: { ok: true, attachment: { id: name, name, path: `/library/agent_attachments/${name}`, size: 4, mime: "", kind: "image" } } });
  });
  await page.route("**/__studio/api/production/ai/agent/turn", (r) => {
    const body = r.request().postDataJSON() as (typeof sent)[number];
    sent.push(body);
    const turn = { id: `t${sent.length}`, prompt: body.message, events: [], toolLogs: [] };
    if (body.message === "停下") return r.fulfill({ json: { ok: true, turn: { ...turn, status: "cancelled", reply: "" } } });
    if (body.message === "坏的") return r.fulfill({ json: { ok: true, turn: { ...turn, status: "failed", error: "没有连上", reply: "" } } });
    const result = { ok: true, mode: "byok_llm", provider: { id: "own", name: "Own", model: "talker" }, reply: "好的", workspaceCommands: [], toolLogs: [] };
    return r.fulfill({ json: { ok: true, turn: { ...turn, status: "completed", reply: "好的", result } } });
  });
  await page.goto("/");
  const drawer = await openDrawer(page);
  const say = async (text: string, file?: string) => {
    if (file) {
      await drawer.locator('input[type="file"]').setInputFiles([{ ...asked(1)[0], name: file }]);
      await expect(drawer.locator(".as-agent-attach-tray")).toContainText(file);
    }
    await drawer.locator("textarea").fill(text);
    await drawer.locator(".as-send-btn").click();
    await expect.poll(() => sent.at(-1)?.message).toBe(text);
    await expect(drawer.locator(".as-chat-live")).toHaveCount(0);
  };
  await say("第一张", "sketch.png");
  await say("坏的", "bad.png");
  await say("停下", "stopped.png");
  await say("改成蓝色");
  expect(sent[0].history).toEqual([]);
  expect(sent[3].history.map((m) => [m.content, m.attachments?.map((a) => a.name), m.shownTo])).toEqual([
    ["第一张", ["sketch.png"], { id: "own", model: "talker" }],
    ["好的", undefined, undefined],
    ["坏的", ["bad.png"], undefined],
    [expect.stringContaining("没有连上"), undefined, undefined],
    ["停下", ["stopped.png"], undefined],
    [expect.stringContaining("已手动停止"), undefined, undefined],
  ]);
});

test("历史里只有之前说过的话，不会把这一次的要求再带一遍", async ({ page }) => {
  const sent: { message: string; history: { role: string; content: string }[] }[] = [];
  await page.route("**/__studio/api/production/ai/agent/turn", (r) => {
    const body = r.request().postDataJSON() as (typeof sent)[number];
    sent.push(body);
    return r.fulfill({ json: { ok: true, turn: {
      id: `t${sent.length}`, prompt: body.message, status: "completed", events: [], toolLogs: [], result: { reply: "好的", toolLogs: [], workspaceCommands: [] },
    } } });
  });
  await page.goto("/");
  await expect(async () => {
    if (!(await page.locator(".as-agent-input-row").isVisible())) await page.keyboard.press("Control+k");
    await expect(page.locator(".as-agent-input-row")).toBeVisible({ timeout: 2000 });
  }).toPass();
  const drawer = page.locator("aside").filter({ has: page.locator(".as-agent-input-row") });
  for (const [index, text] of ["放一个箱子", "再放一盏灯"].entries()) {
    await drawer.locator("textarea").fill(text);
    await drawer.locator(".as-send-btn").click();
    await expect.poll(() => sent.length).toBe(index + 1);
    await expect(drawer.getByText("好的", { exact: true })).toHaveCount(index + 1);
  }
  expect(sent.map((s) => s.message)).toEqual(["放一个箱子", "再放一盏灯"]);
  expect(sent[0].history).toEqual([]);
  expect(sent[1].history).toEqual([{ role: "user", content: "放一个箱子" }, { role: "assistant", content: "好的" }]);
});

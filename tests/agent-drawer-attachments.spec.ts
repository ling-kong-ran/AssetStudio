import { expect, test } from "@playwright/test";

/** A request the daemon refuses because of an attachment gives the files back, so that the retry does not go without them. */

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
  await expect(async () => {
    if (!(await page.locator(".as-agent-input-row").isVisible())) await page.keyboard.press("Control+k");
    await expect(page.locator(".as-agent-input-row")).toBeVisible({ timeout: 2000 });
  }).toPass();
  const drawer = page.locator("aside").filter({ has: page.locator(".as-agent-input-row") });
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

import { expect, test, type Locator, type Page } from "@playwright/test";
import { openIn } from "./fixtures/workshop";

// Interfaces finished by hand, against the real daemon: a list to craft from and a dialogue box.

const API = "/__studio/api/ui", SLOW = 120_000;
type Node = { id: string; children?: Node[]; items?: Record<string, Record<string, unknown>>[]; focus?: Record<string, string>; states?: Record<string, Record<string, unknown>>; [field: string]: unknown };
interface Doc { projectId: string; colors: Record<string, string>; texts: Record<string, Record<string, string>>; components: { id: string; root: Node }[]; artboards: { id: string; root: Node }[] }

const call = async (page: Page, route: string, data?: unknown) => {
  const reply = await page.request.fetch(API + route, { method: data ? "POST" : "GET", headers: { "X-Studio-Client": "workspace" }, data });
  expect(reply.ok(), `${route} ${await reply.text()}`).toBe(true);
  return reply.json();
};
const saved = async (page: Page): Promise<Doc> => (await call(page, "/state")).document;
const find = (node: Node, id: string): Node | undefined => (node.id === id ? node : (node.children ?? []).map((child) => find(child, id)).find(Boolean));

const text = (id: string, words: string, more = {}) => ({ id, type: "text", width: "hug", height: "hug", text: words, style: "plain", ...more });
const button = (id: string, words: string, more = {}) => ({ id, type: "control", role: "button", width: 160, height: 48, layout: "row", justify: "center", align: "center", fill: "#303840", children: [text(`${id}-text`, words)], ...more });
const styles = { textStyles: { plain: { size: 18, weight: 400 } } };
const screen = (children: unknown[], more = {}) => ({ id: "screen", name: "Screen", x: 0, y: 0, width: 800, height: 600, root: { id: "root", type: "box", width: "fill", height: "fill", layout: "column", padding: 24, gap: 16, ink: "#FFFFFF", fill: "#101418", children }, ...more });

const CRAFTING = {
  version: 2, name: "Smithy", ...styles,
  components: [{ id: "recipe", name: "Recipe", root: { id: "row", type: "control", role: "toggle", width: "fill", height: 56, layout: "row", gap: 12, padding: 12, align: "center", fill: "#20262C",
    children: [{ id: "picture", type: "box", width: 32, height: 32, fill: "#7A5C3A" }, text("title", "Item", { width: "fill" }), text("count", "×1")] } }],
  artboards: [screen([
    { id: "list", type: "repeat", component: "recipe", width: "fill", height: 184, layout: "column", gap: 8, scroll: "y", items: [{ title: { text: "Rope" } }, { title: { text: "Torch" } }, { title: { text: "Hook" } }, { title: { text: "Lamp" } }] },
    button("craft", "Craft"),
  ])],
};
const DIALOGUE = {
  version: 2, name: "At the gate", ...styles, colors: { night: "#101418" }, texts: { de: { greeting: "Wer da?" } }, components: [],
  artboards: [screen([
    text("line", "Who goes there?", { key: "greeting" }),
    { id: "answers", type: "box", width: "fill", height: "hug", layout: "row", gap: 16, children: [button("friend", "A friend"), button("nobody", "Nobody"), button("leave", "Leave")] },
    { id: "voice", type: "control", role: "slider", width: 320, height: 48, range: [0, 100], value: 40, track: { size: 6, fill: "#404850" }, thumb: { width: 20, height: 20, fill: "#FFFFFF" } },
  ])],
};

async function open(page: Page, document: unknown) {
  await call(page, "/documents", { document });
  await openIn(page, "UI 矢量");
  await expect(page.locator(".uiv-ab-frame")).toBeVisible({ timeout: SLOW });
}
const node = (page: Page, id: string) => page.locator(`.uiv-ab-frame [data-node="${id}"]`);
const field = (page: Page, path: string) => page.locator(`.uiv-insp [data-field="${path}"]`);
const drawer = async (page: Page, name: string) => {
  const item = page.locator(".uiv-rail").getByRole("button", { name: new RegExp(`^${name} · `) });
  if ((await item.getAttribute("aria-expanded")) !== "true") await item.click();
};
const add = async (from: Locator, name: string) => {
  const chip = from.getByRole("button", { name, exact: true });
  if (await chip.count()) await chip.click();
  else await from.locator("select", { has: from.page().locator("option", { hasText: name }) }).last().selectOption({ label: name });
};
/** The canvas shows what the daemon draws: every node lies where it is measured there. */
const samePlaces = async (page: Page, artboard = "screen") => {
  const { nodes } = await call(page, "/measure", { artboardId: artboard }) as { nodes: { id: string; rect: number[] }[] };
  const here = await page.locator(`[data-artboard="${artboard}"]`).evaluate((frame, ids) => {
    const around = frame.getBoundingClientRect(), zoom = around.width / (frame as HTMLElement).offsetWidth;
    return ids.map((id) => { const box = frame.querySelector(`[data-node="${id}"]`)!.getBoundingClientRect(); return [box.x - around.x, box.y - around.y, box.width, box.height].map((value) => value / zoom); });
  }, nodes.map((one) => one.id));
  nodes.forEach((one, i) => one.rect.forEach((value, side) => expect(Math.abs(value - here[i][side]), `${one.id} ${one.rect} ${here[i]}`).toBeLessThan(0.6)));
};

test("一份可以制作的物品清单：改一项、改组件、改状态，每次改动撤销一步", async ({ page }) => {
  await open(page, CRAFTING);
  // The steps of the workflow are there while nothing runs.
  await expect(page.locator(".uiv-root").getByRole("list", { name: /工作流/ })).toContainText("预览与确认");
  const items = async () => (await saved(page)).artboards[0].root.children![0].items!.map((item) => (item.title?.text ?? null) as string | null);

  await node(page, "list/1/title").click();
  await field(page, "text.text").getByRole("textbox", { name: "title" }).fill("Torch and tinder");
  await expect.poll(items).toEqual(["Rope", "Torch and tinder", "Hook", "Lamp"]);
  // Items are added, ordered and read in the list; one below the edge comes into view.
  await page.locator(".uiv-insp .uiv-crumbs").getByRole("button").last().click();
  await page.locator(".uiv-insp").getByRole("button", { name: "加一项" }).click();
  await page.locator(".uiv-item").getByRole("textbox", { name: "title" }).fill("Anvil");
  await expect.poll(items).toEqual(["Rope", "Torch and tinder", "Hook", "Lamp", "Anvil"]);
  await expect.poll(async () => { const [one, list] = [await node(page, "list/4").boundingBox(), await node(page, "list").boundingBox()]; return one!.y + one!.height <= list!.y + list!.height + 1; }).toBe(true);
  await page.getByRole("button", { name: "上移第 5 项" }).click();
  await expect.poll(items).toEqual(["Rope", "Torch and tinder", "Hook", "Anvil", "Lamp"]);

  // What is changed in the component changes in every item, and what an item has of its own stays.
  await node(page, "list/0").click({ position: { x: 5, y: 5 } });
  await page.locator(".uiv-insp").getByRole("button", { name: "编辑组件" }).click();
  await node(page, "list/0/picture").click();
  const width = field(page, "box.width").getByRole("textbox");
  await width.fill("44");
  await width.press("Enter");
  await expect.poll(async () => (await saved(page)).components[0].root.children![0].width).toBe(44);
  await expect(node(page, "list/2/picture")).toHaveCSS("width", "44px");
  await expect(node(page, "list/1/title")).toHaveText("Torch and tinder");

  // How the row looks while it is chosen: on itself, and on the text inside.
  await page.locator(".uiv-insp .uiv-crumbs").getByRole("button").last().click();
  await page.locator(".uiv-insp").getByRole("radio", { name: /^选中/ }).click();
  await add(page.locator(".uiv-insp"), "填充");
  await expect.poll(async () => (await saved(page)).components[0].root.states).toEqual({ selected: { fill: "#20262C" } });
  await field(page, "state.fill").getByRole("textbox", { name: "填充的色值" }).fill("#3A5A40");
  await expect.poll(async () => (await saved(page)).components[0].root.states).toEqual({ selected: { fill: "#3A5A40" } });
  await expect(node(page, "list/0")).toHaveCSS("background-color", "rgb(58, 90, 64)");
  await expect(node(page, "list/1")).toHaveCSS("background-color", "rgb(32, 38, 44)");
  await page.getByRole("button", { name: "「填充」改回原来的" }).click();
  await expect.poll(async () => (await saved(page)).components[0].root.states).toBeUndefined();
  await page.locator(".uiv-insp").getByRole("radio", { name: "平常" }).click();
  await page.locator(".uiv-insp").getByRole("button", { name: "完成" }).click();
  await samePlaces(page);

  // Every change was one step.
  const undo = page.getByRole("button", { name: "撤销", exact: true });
  for (const [what, value] of [["states", { selected: { fill: "#3A5A40" } }], ["states", { selected: { fill: "#20262C" } }], ["states", undefined], ["width", 32]] as const) {
    await undo.click();
    await expect.poll(async () => { const { root } = (await saved(page)).components[0]; return what === "width" ? root.children![0].width : root.states; }).toEqual(value);
  }
  await undo.click();
  await expect.poll(items).toEqual(["Rope", "Torch and tinder", "Hook", "Lamp", "Anvil"]);
  await undo.click();
  await undo.click();
  await expect.poll(items).toEqual(["Rope", "Torch and tinder", "Hook", "Lamp"]);
  await undo.click();
  await expect.poll(items).toEqual(["Rope", "Torch", "Hook", "Lamp"]);

  // One more artboard is for the same screen, and what is pasted into it lies where nothing lies yet.
  await node(page, "craft").click();
  await page.keyboard.press("Control+c");
  // A shortcut pressed while the change before it is still being saved follows it.
  let answer = () => {};
  const waits = new Promise<void>((resolve) => { answer = resolve; });
  await page.route("**/ui/operations", async (route) => { await waits; await route.continue(); }, { times: 1 });
  await page.getByRole("button", { name: "空白画板" }).click();
  await expect(page.locator(".uiv-work")).toHaveAttribute("aria-busy", "true");
  await page.waitForTimeout(200);
  await page.keyboard.press("Control+v");
  answer();
  await expect(page.locator('[data-artboard="screen-1"] [data-node="craft"]')).toBeVisible({ timeout: 10_000 });
  expect((await saved(page)).artboards[1]).toMatchObject({ width: 800, height: 600, root: { ink: "#FFFFFF" } });
  await page.keyboard.press("Control+v");
  await expect.poll(async () => (await saved(page)).artboards[1].root.children!.map(({ id, place }) => [id, place])).toEqual([["craft", undefined], ["craft-1", { dx: 24, dy: 24 }]]);

  // What lies freely goes into another box when it is dragged there with Ctrl, and leaves its place behind.
  await page.keyboard.press("Escape");
  await drawer(page, "组件");
  await page.locator(".uiv-drawer").getByRole("button", { name: "面板", exact: true }).click();
  const panel = page.locator('[data-artboard="screen-1"] [data-node="box-1"]'), piece = page.locator('[data-artboard="screen-1"] [data-node="craft-1"]');
  await expect(panel).toBeVisible();
  for (let i = 0; i < 10; i++) await page.keyboard.press("Shift+ArrowDown");
  const lies = async () => find((await saved(page)).artboards[1].root, "box-1")!.place;
  await expect.poll(lies).toMatchObject({ dy: 172 });
  const [from, to] = [(await piece.boundingBox())!, (await panel.boundingBox())!];
  // Escape while it is held brings back what was there, as if nothing had happened: no step, the same thing selected.
  const place = async () => find((await saved(page)).artboards[1].root, "craft-1")!.place, { undoCount } = await call(page, "/state");
  await page.mouse.move(from.x + 8, from.y + 8);
  await page.mouse.down();
  await page.mouse.move(from.x + 60, from.y + 8, { steps: 4 });
  await expect.poll(place).not.toEqual({ dx: 24, dy: 24 });
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await expect.poll(place).toEqual({ dx: 24, dy: 24 });
  expect((await call(page, "/state")).undoCount).toBe(undoCount);
  await expect(field(page, "place.dx").getByRole("textbox")).toHaveValue("24");

  await page.mouse.move(from.x + 8, from.y + 8);
  await page.mouse.down();
  await page.keyboard.down("Control");
  await page.mouse.move(to.x + to.width / 2, to.y + to.height - 8, { steps: 6 });
  await page.mouse.up();
  await page.keyboard.up("Control");
  await expect.poll(async () => find((await saved(page)).artboards[1].root, "box-1")!.children?.map(({ id, place }) => [id, place])).toEqual([["craft-1", undefined]]);
});

test("一个对话框：焦点走向、译文，以及不合格式的改动在它的字段上说明原因", async ({ page }) => {
  // The daemon was still starting when the workshop asked for the format: the canvas shows the interface as soon as it answers.
  await page.route("**/ui/format", (route) => route.fulfill({ status: 503, json: { detail: "starting" } }), { times: 1 });
  await open(page, DIALOGUE);
  const at = async (id: string) => find((await saved(page)).artboards[0].root, id)!;

  // What is found by itself is told, a target is picked on the canvas, and a way can go back to what is found.
  await node(page, "friend").click();
  await page.locator(".uiv-insp").getByRole("button", { name: "焦点", exact: true }).click();
  await expect(field(page, "focus.right").locator("select")).toHaveValue("");
  await expect(field(page, "focus.right").locator("option").first()).toHaveText("自动 · Nobody");
  await expect(field(page, "focus.up").locator("option").first()).toHaveText("这边没有控件");
  await field(page, "focus.right").getByRole("button").click();
  await node(page, "leave").click();
  await expect.poll(async () => (await at("friend")).focus).toEqual({ right: "leave" });
  await expect(field(page, "focus.right").locator("select")).toHaveValue("leave");
  await field(page, "focus.right").locator("select").selectOption("");
  await expect.poll(async () => (await at("friend")).focus).toBeUndefined();

  // A handle that is only pressed does not take the selection away: it goes to what lies under the handle.
  await page.locator(".uiv-over-handle[data-edge='e']").click();
  await expect(page.locator(".uiv-over-box[data-selected]")).toHaveCount(1);

  // A value outside of the range is not taken: the reason stands at the field, and the document stays as it is.
  await node(page, "voice").click();
  const value = field(page, "control.value");
  await value.getByRole("textbox").fill("400");
  await value.getByRole("textbox").press("Enter");
  await expect(value.getByRole("alert")).toContainText("需要在 0 到 100 之间");
  expect((await at("voice")).value).toBe(40);
  await value.getByRole("textbox").fill("70");
  await value.getByRole("textbox").press("Enter");
  await expect.poll(async () => (await at("voice")).value).toBe(70);
  await expect(value.getByRole("alert")).toHaveCount(0);

  // A language is added, a text without a key gets one with its translation, and the canvas shows it.
  await drawer(page, "文字");
  await page.getByLabel("要添加的语言").fill("fr");
  await page.getByLabel("要添加的语言").press("Enter");
  const words = page.getByRole("textbox", { name: "「A friend」的 fr 译文" });
  await words.fill("Un ami de passage");
  await words.press("Tab");
  await expect(node(page, "friend-text")).toHaveText("Un ami de passage");
  await expect.poll(async () => { const { texts, artboards } = await saved(page), key = find(artboards[0].root, "friend-text")!.key as string; return [texts.de, Object.entries(texts.fr), key]; })
    .toEqual([{ greeting: "Wer da?" }, [["friend-text", "Un ami de passage"]], "friend-text"]);
  // What is exported is what is seen.
  await page.getByRole("button", { name: "导出", exact: true }).click();
  await page.getByRole("menuitem", { name: /^SVG/ }).click();
  await expect(page.getByRole("dialog", { name: "screen_fr.svg" }).locator("pre")).toContainText(">Un ami de passage<");
  await page.keyboard.press("Escape");
  await page.locator(".uiv-drawer").getByRole("radio", { name: /^de/ }).click();
  await expect(node(page, "line")).toHaveText("Wer da?");
  await expect(node(page, "friend-text")).toHaveText("A friend");

  // A color gets another name, and its value, clicked meanwhile, can be typed: the keys do not go to what is selected on the canvas.
  await node(page, "line").click();
  await drawer(page, "样式");
  await page.getByRole("textbox", { name: "night 的名称" }).fill("dusk");
  await page.getByRole("textbox", { name: "$night的色值" }).click();
  await expect(page.getByRole("textbox", { name: "$dusk的色值" })).toBeFocused({ timeout: 10_000 });
  await page.keyboard.press("Backspace");
  await page.keyboard.type("#203040");
  await expect.poll(async () => (await saved(page)).colors).toEqual({ dusk: "#203040" });
  expect(await at("line")).toBeTruthy();

  // A box as large as what is in it stays as large when all of it goes, and one step brings everything back.
  const corner = { x: 4, y: 4 };
  await node(page, "friend").click({ position: corner });
  for (const id of ["nobody", "leave"]) await node(page, id).click({ position: corner, modifiers: ["Shift"] });
  await page.keyboard.press("Delete");
  await expect.poll(async () => { const { height, children } = await at("answers"); return [height, children!.length]; }).toEqual([48, 0]);
  await page.getByRole("button", { name: "撤销", exact: true }).click();
  await expect.poll(async () => { const { height, children } = await at("answers"); return [height, children!.length]; }).toEqual(["hug", 3]);

  // Another document, put there by an agent, begins in the language it is written in and with nothing of this one selected.
  await node(page, "line").click();
  await page.keyboard.press("Control+c");
  await call(page, "/documents", { document: { ...DIALOGUE, name: "At the well", texts: { de: { greeting: "Wer trinkt da?" } } } });
  await page.getByRole("button", { name: "刷新同步后端最新 MCP 修改" }).click();
  await expect(page.locator(".uiv-root").getByText("At the well", { exact: true }).first()).toBeVisible();
  await expect(node(page, "line")).toHaveText("Who goes there?");
  await expect(page.locator(".uiv-insp [data-field]")).toHaveCount(0);

  // What was copied before comes with its own translation, although the key means something else here.
  await node(page, "line").click();
  await page.keyboard.press("Control+v");
  await expect(node(page, "line-1")).toHaveText("Who goes there?");
  expect([(await at("line-1")).key, (await saved(page)).texts]).toEqual(["greeting-2", { de: { greeting: "Wer trinkt da?", "greeting-2": "Wer da?" } }]);

  // Copied and pasted while the change before is still being saved: it is what that change made, not what was copied before.
  await node(page, "friend").click({ position: corner });
  let answer = () => {};
  const waits = new Promise<void>((resolve) => { answer = resolve; });
  await page.route("**/ui/operations", async (route) => { await waits; await route.continue(); }, { times: 1 });
  await page.keyboard.press("Control+d");
  await expect(page.locator(".uiv-work")).toHaveAttribute("aria-busy", "true");
  await page.keyboard.press("Control+c");
  await page.keyboard.press("Control+v");
  answer();
  await expect(node(page, "friend-2")).toBeVisible();
  await expect(node(page, "friend-1")).toBeVisible();
  await expect(page.locator(".uiv-insp")).toContainText("friend-1"); // what was pasted is selected, and nothing is on its way any more

  // It is deleted elsewhere while somebody writes in it: this is said, and the work goes on with what there is.
  const { projectId } = await saved(page);
  await node(page, "line").click();
  await page.request.delete(`${API}/projects/${projectId}`, { headers: { "X-Studio-Client": "workspace" } });
  await field(page, "text.text").getByRole("textbox").fill("Nobody reads this");
  await expect(page.getByText(`界面稿 ${projectId} 已经不在了`)).toBeVisible();
  await expect(page.locator(".uiv-doc-btn")).not.toContainText("At the well");
  await expect(page.locator(".uiv-save")).toHaveText("已保存");
});

test("结构改动还在保存时继续写字：字都留下，别的操作等它存完", async ({ page }) => {
  await open(page, { ...CRAFTING, colors: { night: "#101418" } });
  let answer = () => {};
  /** The next change waits at the daemon until `answer`; resolved as soon as it is on its way. */
  const held = async () => {
    const waits = new Promise<void>((resolve) => { answer = resolve; });
    const sent = page.waitForRequest("**/ui/operations");
    await page.route("**/ui/operations", async (route) => { await waits; await route.continue(); }, { times: 1 });
    return sent;
  };
  /** Like a hand: it does not wait until the page can take it. */
  const press = async (place: Locator) => {
    const box = (await place.boundingBox())!;
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  };
  const texts = async () => find((await saved(page)).artboards[0].root, "craft")!.children!.map((child) => child.text);

  // A copy of the text is made. Meanwhile somebody writes in the text itself, longer than a pause in which it would be saved.
  await node(page, "craft-text").dblclick();
  const words = field(page, "text.text").getByRole("textbox"), copy = page.locator(".uiv-insp").getByRole("button", { name: "复制节点" });
  let sent = held();
  await copy.click();
  await sent;
  await press(words);
  await page.keyboard.press("End");
  await page.keyboard.type(" it all");
  await page.waitForTimeout(400);
  await press(copy);
  await page.keyboard.type(" now");
  // The answer does not know the words yet, and the screen keeps showing them until they are saved as well.
  const copied = answer;
  sent = held();
  copied();
  await sent;
  await expect(node(page, "craft-text")).toHaveText("Craft it all now");
  answer();
  await expect.poll(texts).toEqual(["Craft it all now", "Craft"]);
  // What was made does not take the field away.
  await expect(words).toBeFocused();
  await page.keyboard.type("!");
  await expect.poll(texts).toEqual(["Craft it all now!", "Craft"]);

  // A color gets another name, and its value is written at once: it belongs to the color under its new name.
  await drawer(page, "样式");
  await page.getByRole("textbox", { name: "night 的名称" }).fill("dusk");
  sent = held();
  await press(page.getByRole("textbox", { name: "$night的色值" }));
  await sent;
  await page.keyboard.press("Backspace");
  await page.keyboard.type("#203040");
  await page.waitForTimeout(400);
  answer();
  await expect.poll(async () => (await saved(page)).colors).toEqual({ dusk: "#203040" });
});

test("重新打开以后，标着的画板还在眼前；别的界面稿里同名的画板没有标着", async ({ page }) => {
  const two = { ...DIALOGUE, artboards: [...DIALOGUE.artboards, { ...screen([text("farewell", "Go in peace")]), id: "second", name: "Second", x: 900 }] };
  await page.goto("/");
  await call(page, "/documents", { document: two });
  const enter = () => page.getByRole("button", { name: "UI 矢量", exact: true }).click({ timeout: SLOW }), chip = page.locator(".uiv-composer .mark-chip");
  await enter();
  await page.locator('[data-node="farewell"]').click({ timeout: SLOW });
  await expect(chip.first()).toContainText("Second");
  await page.reload();
  await enter();
  await expect(chip).toContainText("Second", { timeout: SLOW });

  await call(page, "/documents", { document: { ...two, name: "At the well" } });
  await page.getByRole("button", { name: "刷新同步后端最新 MCP 修改" }).click();
  await expect(page.locator(".uiv-root").getByText("At the well", { exact: true }).first()).toBeVisible();
  await expect(chip).toHaveCount(0);
  await expect(page.locator(".uiv-composer").getByRole("button", { name: "改为修改「Screen」" })).toBeVisible();
});

const workflow = async (page: Page, route: string, data?: unknown) => {
  const reply = await page.request.fetch(`/__studio/api/workflow/runs${route}`, { method: data ? "POST" : "GET", headers: { "X-Studio-Client": "workspace" }, data });
  expect(reply.ok(), await reply.text()).toBe(true);
  return (await reply.json()).run;
};
/** Opens the run that waits. One that began elsewhere is only in the task list. */
const openWaiting = async (page: Page) => {
  const tasks = page.getByRole("button", { name: "工作流任务" });
  await expect(tasks).toContainText("1", { timeout: 20_000 });
  await tasks.click();
  await page.getByRole("menuitem", { name: /UI 矢量.*等你确认/ }).click();
  await expect(page.locator(".wf-overlay")).toBeVisible({ timeout: 20_000 });
};

for (const [before, here] of [["还没有界面稿", null], ["开着另一份画板同名的界面稿", DIALOGUE]] as const) {
  test(`新做的界面做好以后就标着，接着提的要求改的就是它：${before}`, async ({ page }) => {
    if (!here) await page.route("**/ui/state", async (route) => {
      const response = await route.fetch();
      await route.fulfill({ response, json: { ...(await response.json()), document: null } });
    }, { times: 1 });
    await page.goto("/");
    if (here) await call(page, "/documents", { document: here });
    await page.getByRole("button", { name: "UI 矢量", exact: true }).click({ timeout: SLOW });
    const words = page.locator(".uiv-composer").getByRole("textbox");
    if (here) {
      await node(page, "voice").click({ timeout: SLOW });
      await expect(page.locator(".uiv-composer .mark-state")).toHaveText("修改");
    } else await expect(page.getByText("还没有界面稿")).toBeVisible({ timeout: SLOW });
    await words.fill("再加一个返回按钮");
    const { id } = await workflow(page, "", { workflow: "ui.standard", policy: { mode: "key" }, input: { document: CRAFTING } });
    try {
      await expect.poll(async () => (await workflow(page, `/${id}`)).interrupts.length, { timeout: SLOW }).toBe(1);
      await openWaiting(page);
      await workflow(page, `/${id}/resume`, { interruptId: (await workflow(page, `/${id}`)).interrupts[0].interruptId, action: "approve" });
      await expect(node(page, "craft")).toBeVisible({ timeout: SLOW });
      await expect(page.locator(".uiv-composer .mark-chip")).toHaveText(/Screen/);
      await expect(page.locator(".uiv-composer .mark-state")).toHaveText("修改");
      // What was being written goes along to it.
      await expect(words).toHaveValue("再加一个返回按钮");
    } finally {
      // The workshop would open on it in the next test, and words written beside a run stay with that run.
      if (!["completed", "cancelled", "failed"].includes((await workflow(page, `/${id}`)).status)) await workflow(page, `/${id}/cancel`, {});
      await page.request.delete(`/__studio/api/workflow/runs/${id}`, { headers: { "X-Studio-Client": "workspace" } });
    }
  });
}

test("制作好的画板放进正在改的界面稿时，正在写字的人留在原处", async ({ page }) => {
  await open(page, DIALOGUE);
  await node(page, "line").click();
  const { projectId } = await saved(page), writes = field(page, "text.text").getByRole("textbox");
  await writes.fill("Who drinks");
  const runs = (route: string, data?: unknown) => workflow(page, route, data);
  const { id } = await runs("", { workflow: "ui.standard", policy: { mode: "key" }, input: { document: CRAFTING, context: { projectId } } });
  try {
    await expect.poll(async () => (await runs(`/${id}`)).interrupts.length, { timeout: SLOW }).toBe(1);
    // A run that began elsewhere waits in the task list and does not take the workshop from the person who works in it.
    await expect(page.getByRole("button", { name: "工作流任务" })).toContainText("1", { timeout: 20_000 });
    await expect(page.locator(".wf-overlay")).toHaveCount(0);
    await expect(writes).toBeFocused();
    await openWaiting(page);
    await writes.focus();
    await runs(`/${id}/resume`, { interruptId: (await runs(`/${id}`)).interrupts[0].interruptId, action: "approve" });
    await expect(page.locator(".uiv-ab-frame")).toHaveCount(2, { timeout: SLOW });
    await page.waitForTimeout(300);
    await expect(writes).toBeFocused();
    await writes.press("End");
    await page.keyboard.type(" here?");
    await expect.poll(async () => [(await saved(page)).artboards.length, find((await saved(page)).artboards[0].root, "line")!.text]).toEqual([2, "Who drinks here?"]);
  } finally {
    // A run that is left waiting would cover the canvas of every test after this one.
    if (!["completed", "cancelled", "failed"].includes((await runs(`/${id}`)).status)) await runs(`/${id}/cancel`, {});
    await page.request.delete(`/__studio/api/workflow/runs/${id}`, { headers: { "X-Studio-Client": "workspace" } });
  }
});

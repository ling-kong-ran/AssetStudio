import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

// Set CONCEPT_SHOTS_DIR to keep screenshots of the panels for review.
const shots = process.env.CONCEPT_SHOTS_DIR;
const shot = async (page: Page, name: string) => {
  if (shots) await page.screenshot({ path: join(shots, name + ".png") });
};
const image = readFileSync(join(process.cwd(), "public", "icon.png"));
const noReviewer = "没有可用的评审模型。请在「AI 渠道」配置对话模型或本地 Agent 命令行";
const noChannel = "没有可用的生图渠道。如果 Agent 自己也不能画图，建模会停在画四视图这一步：请在「AI 渠道」配置生图渠道，"
  + "或把画好的四视图交给 Agent，然后继续。";
const passed = { available: true, reason: null, shape: 8, surface: 7, clean: 7, defects: [], pass: true, bar: 6 };
const missing = { available: false, reason: noReviewer, shape: null, surface: null, clean: null, defects: null, pass: null, bar: null };

const revision = (n: number, match: number, review: unknown) => ({
  revision: n, asset: "rev" + n, triangles: 24000, meshCount: 6, buildSeconds: 41, meanMatch: match,
  views: Object.fromEntries(["front", "side", "back", "top"].map(view => [view, { match, iou: match }])),
  ready: match >= 90, stale: false, trusted: ["front", "side"], blockers: [], warnings: [], parts: ["Body"],
  review, mesh: null, joints: null,
});
const job = (extra: object) => ({
  id: "job-1", name: "箱子", stage: "review", busy: false, elapsedSeconds: 300, remainingSeconds: 420,
  overBudget: false, timeBudget: 720, maxImageCalls: 2, usage: { imageCalls: 1, cacheHits: 0 }, selectedRevision: 1,
  accepted: null, acceptedBelow: [], maxPreviews: 4, downloads: [], waitingFor: null,
  turnaround: { status: "ready", source: "provided", warning: null, dimensions: { width: 0.6, depth: 0.4, height: 0.5 },
    consistency: { consistent: true, trusted: ["front", "side", "back", "top"], repairs: [] } },
  revisions: [], ...extra,
});

async function openJob(page: Page, read: () => object) {
  await page.route("**/__studio/api/mcp/concepts", r => r.fulfill({ json: { jobs: [read()] } }));
  await page.route("**/__studio/api/mcp/concepts/job-1/**", r => r.fulfill({ body: image, contentType: "image/png" }));
  await page.goto("/");
  await page.getByRole("button", { name: /^任务/ }).click();
  return page.getByRole("region", { name: "单图交付检查" });
}

test("没有生图渠道时，单图任务说明停在四视图以及去哪里配置", async ({ page }) => {
  let state = job({ stage: "planning", selectedRevision: null, waitingFor: noChannel,
    turnaround: { status: "needed", source: null, warning: null, dimensions: null, consistency: null } });
  const watch = await openJob(page, () => state);
  await expect(watch.getByRole("status")).toHaveText(noChannel);
  await expect(watch).toContainText("等待四视图");
  await shot(page, "1-no-channel");
  state = { ...state, waitingFor: null };
  await expect(watch.getByRole("status")).toHaveCount(0);
});

test("缺评审、重画四视图也没有成功时，两条说明分段显示", async ({ page }) => {
  const both = [`第 1 版还缺模型评审：${noReviewer}。处理后重试会重新评审，不用重新建模；也可以对照原图确认后直接按这一版交付。`,
    "重新画四视图没有成功，仍在用之前的那组。四视图没有画出来：生图渠道出错（连接超时）"].join("\n\n");
  const watch = await openJob(page, () => job({ waitingFor: both, revisions: [revision(1, 95, missing)] }));
  await expect(watch.getByRole("status")).toBeVisible();
  expect(await watch.getByRole("status").innerText()).toBe(both);
  await shot(page, "8-two-reasons");
});

test("评审没有做成的版本不能算通过，用户可以对照原图确认后交付", async ({ page }) => {
  const waiting = `第 1 版还缺模型评审：${noReviewer}。处理后重试会重新评审，不用重新建模；也可以对照原图确认后直接按这一版交付。`;
  let state = job({ waitingFor: waiting, revisions: [revision(1, 95, missing)] });
  const watch = await openJob(page, () => state);
  await expect(watch.getByRole("status")).toHaveText(waiting);
  await expect(watch).toContainText("没有做模型评审：" + noReviewer);
  await expect(watch).not.toContainText("能否交付只看");
  await shot(page, "2-no-review");
  let accepted = "";
  await page.route("**/__studio/api/mcp/concepts/job-1/accept**", r => {
    accepted = new URL(r.request().url()).search;
    state = { ...state, stage: "completed", waitingFor: null, accepted: 1, acceptedBelow: ["review"] };
    return r.fulfill({ json: { ok: true } });
  });
  await watch.getByRole("button", { name: "仍按 V1 交付…" }).click();
  const dialog = page.getByRole("dialog", { name: "确认交付未达标的版本" });
  await expect(dialog).toContainText(noReviewer);
  await expect(dialog).toContainText("造型没有经过独立检查，请自己对照原图确认。");
  await shot(page, "3-confirm");
  await dialog.getByRole("button", { name: "确认交付" }).click();
  await expect(watch).toContainText(`这一版由用户确认后交付，交付时没有做模型评审：${noReviewer}。`);
  expect(accepted).toBe("?revision=1");
  await shot(page, "4-delivered");
});

test("通过评审的版本没有额外提示，轮廓没对上的版本不说成等评审", async ({ page }) => {
  const watch = await openJob(page, () => job({ revisions: [
    revision(1, 95, passed), revision(2, 70, { ...missing, reason: "轮廓还没有对上图纸，对上之后才做模型评审" }),
  ] }));
  await expect(watch).toContainText("造型分达到 6 分");
  await expect(watch.getByRole("status")).toHaveCount(0);
  await expect(watch.getByRole("button", { name: /仍按 V1/ })).toHaveCount(0);
  await watch.getByRole("button", { name: "V2", exact: true }).click();
  await watch.getByRole("button", { name: "仍按 V2 交付…" }).click();
  const dialog = page.getByRole("dialog", { name: "确认交付未达标的版本" });
  await expect(dialog).toContainText("低于 90%");
  await expect(dialog).not.toContainText("造型没有经过独立检查");
});

test("轮廓对上了但网格没通过的版本，说明为什么还没有评审", async ({ page }) => {
  const reason = "网格检查没有通过，通过之后才做模型评审";
  const watch = await openJob(page, () => job({ revisions: [
    { ...revision(1, 95, { ...missing, reason }), blockers: ["有 2 处网格没有闭合"] },
  ] }));
  await expect(watch).toContainText("没有做模型评审：" + reason);
  await expect(watch.getByRole("alert")).toHaveText("有 2 处网格没有闭合");
  await expect(watch.getByRole("status")).toHaveCount(0);
  await expect(watch.getByRole("button", { name: /仍按 V1/ })).toHaveCount(0);
});

const candidate = (id: string) => ({ id, source: "agent_tool", round: 1, check: { ok: true, findings: [], unchecked: null as string | null },
  imageUrl: `/concept-drafts/cd_1/candidates/${id}/image` });
const draft = (extra: object) => ({
  id: "cd_1", description: "一个旧木箱", state: "waiting", createdAt: 1, updatedAt: 1, currentRound: 1, roundCandidateCount: 1,
  selectedCandidateId: "c1", approvedCandidateId: null, singleAssetJobId: null, declineNote: "",
  channelAvailable: true, viewsWarning: null, drawError: "", candidates: [candidate("c1")], ...extra,
});

async function openDraft(page: Page, read: () => object) {
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [] } }));
  await page.route("**/__studio/api/concept-drafts", r => r.fulfill({ json: { drafts: [read()] } }));
  await page.route("**/__studio/api/concept-drafts/cd_1/**", r => r.fulfill({ body: image, contentType: "image/png" }));
  await page.goto("/");
  return page.getByRole("article", { name: "概念图草稿" }).first();
}

test("概念图没有画出来时，草稿说明原因，重试后继续", async ({ page }) => {
  const silent = "概念图没有画出来：连接超时";
  const refused = "概念图没有画出来：额度不足";
  let state = draft({ drawError: silent, candidates: [], roundCandidateCount: 0, selectedCandidateId: null });
  const card = await openDraft(page, () => state);
  await expect(card.getByRole("alert")).toHaveText(silent);
  await expect(card).not.toContainText("等待概念图");
  await expect(card.getByRole("button", { name: "用这张建模" })).toHaveCount(0);
  await shot(page, "6-draft-failed");
  const sent: unknown[] = [];
  await page.route("**/__studio/api/concept-drafts/cd_1/another", r => {
    sent.push(r.request().postDataJSON());
    if (sent.length === 1) {
      state = { ...state, drawError: refused };
      return r.fulfill({ status: 402, json: { detail: refused } });
    }
    state = draft({});
    return r.fulfill({ json: { ok: true, draft: state } });
  });
  await card.getByRole("button", { name: "重试" }).click();
  // The reason is on the card once, whether the answer or the next refresh brought it.
  await expect(card.getByRole("alert")).toHaveText([refused]);
  await card.getByRole("button", { name: "重试" }).click();
  await expect(card.getByRole("alert")).toHaveCount(0);
  await expect(card.getByRole("button", { name: "用这张建模" })).toBeEnabled();
  await expect(card.getByRole("button", { name: "重试" })).toHaveCount(0);
  expect(sent).toEqual([{}, {}]);
});

test("没有核对过的概念图不显示为符合出图建议，说明没有核对和原因", async ({ page }) => {
  let unchecked: string | null = "画面内容没有核对：对话模型没有返回结果：HTTP 401";
  const card = await openDraft(page, () => {
    const row = candidate("c1");
    return draft({ candidates: [{ ...row, check: { ...row.check, unchecked } }] });
  });
  await expect(card).toContainText(unchecked);
  await expect(card).not.toContainText("符合出图建议");
  await shot(page, "7-draft-unchecked");
  unchecked = null;
  await expect(card).toContainText("符合出图建议");
  await expect(card).not.toContainText("没有核对");
});

test("确认概念图之前就能看到没有生图渠道", async ({ page }) => {
  let warning: string | null = noChannel;
  const card = await openDraft(page, () => draft({ channelAvailable: false, viewsWarning: warning }));
  await expect(card.getByRole("status")).toHaveText(noChannel);
  await expect(card.getByRole("button", { name: "用这张建模" })).toBeEnabled();
  await shot(page, "5-draft");
  warning = null;
  await expect(card.getByRole("status")).toHaveCount(0);
});

test("说哪里不对、再来一张时，带上正在看的那张候选图", async ({ page }) => {
  const two = { candidates: [candidate("c1"), candidate("c2")], selectedCandidateId: "c2", roundCandidateCount: 2 };
  const card = await openDraft(page, () => draft(two));
  const sent: unknown[] = [];
  await page.route(/concept-drafts\/cd_1\/(another|decline)$/, r => {
    sent.push(r.request().postDataJSON());
    return r.fulfill({ json: { ok: true, draft: draft(two) } });
  });
  await card.getByRole("group", { name: "切换候选图" }).getByRole("button").first().click();
  await card.getByRole("button", { name: "不合适…" }).click();
  await card.getByRole("textbox", { name: "哪里不对？" }).fill("盖子要平");
  await card.getByRole("button", { name: "发送" }).click();
  await expect.poll(() => sent).toEqual([{ note: "盖子要平", candidateId: "c1" }]);
  await card.getByRole("group", { name: "切换候选图" }).getByRole("button").first().click();
  await card.getByRole("button", { name: "再来一张" }).click();
  await expect.poll(() => sent[1]).toEqual({ candidateId: "c1" });
});

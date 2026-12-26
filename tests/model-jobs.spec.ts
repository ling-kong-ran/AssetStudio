import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const JOBS = "**/__studio/api/production/agent-model/jobs";
const image = readFileSync(join(process.cwd(), "public", "icon.png"));
const media = (id: string, file: string) => `/production/agent-model/media/${id}/${file}`;

// What `single_asset_jobs.list_jobs` answers for a delivered job, one that stopped, and the session that takes one up again.
const DELIVERED = "sa_" + "a".repeat(20);
const STOPPED = "sa_" + "b".repeat(20);
const SESSION = "am_" + "c".repeat(12);
const single = (id: string, name: string, more: object) => ({
  id, name, createdAt: 1, updatedAt: 2, hasLog: false, progress: 45, message: "任务已中断", passed: false, assetId: null, error: null,
  input: { referenceFile: "concept.png", referenceUrl: media(id, "concept.png") }, agent: { cli: "mcp", log: "", startedAt: 1 },
  rounds: [], deliverables: {}, ...more,
});
const delivered = single(DELIVERED, "木箱", {
  stage: "completed", progress: 100, message: "单图建模已交付（四向均分 93.5）", passed: true, assetId: "glb-crate",
  rounds: [{ round: 1, renderUrls: { check: media(DELIVERED, "v1__check.jpg") }, note: "front:92.0% / top:95.0% · 12000 tris" }],
  deliverables: { files: [{ format: "glb", engine: "all", path: "lod0.glb", lod0Triangles: 12000, lodCount: 1, passed: true }] },
});
const stopped = single(STOPPED, "灯笼", { stage: "failed", error: "没有可用的生图渠道" });
const session = {
  id: SESSION, name: "灯笼", createdAt: 3, updatedAt: 3, hasLog: true, stage: "launching", progress: 5, message: "Claude Code 已启动",
  input: { referenceFile: "reference.png", referenceUrl: media(SESSION, "reference.png") }, agent: { cli: "claude", log: "agent.log", startedAt: 3 },
  singleQuality: "quick", singleAssetId: STOPPED, assetId: null, deliverables: {}, error: null,
};

test("任务抽屉列出单图建模，断了的可以接着做，做的过程看得到日志", async ({ page }) => {
  let jobs: object[] = [delivered, stopped];
  const asked: string[] = [];
  const logs: string[] = [];
  await page.route(JOBS, (r) => r.fulfill({ json: { ok: true, jobs } }));
  await page.route(JOBS + "/**", (r) => {
    const { pathname } = new URL(r.request().url());
    if (pathname.endsWith("/log")) {
      logs.push(pathname.split("/jobs/")[1].split("/")[0]);
      return r.fulfill({ json: { ok: true, exists: true, content: "正在读取原图", lines: 1 } });
    }
    asked.push(`${r.request().method()} ${pathname.split("/agent-model/")[1]}`);
    jobs = [session, ...jobs];
    return r.fulfill({ json: { ok: true, job: session } });
  });
  await page.route("**/__studio/api/production/agent-model/media/**", (r) => r.fulfill({ body: image, contentType: "image/png" }));
  await page.goto("/");
  await page.getByRole("button", { name: /^任务/ }).click();

  const panel = page.locator(".m3d-panel");
  await expect(panel).toContainText("单图建模已交付（四向均分 93.5）");
  await expect(panel).toContainText("front:92.0% / top:95.0% · 12000 tris");
  await expect(panel).toContainText("回读通过");
  await expect(panel).toContainText("任务历史（2）");
  await panel.getByRole("button", { name: "放大原始参考图" }).click();
  await page.getByRole("button", { name: "关闭预览" }).click();

  await panel.getByText("灯笼", { exact: true }).click();
  await expect(panel).toContainText("没有可用的生图渠道");
  await panel.getByTitle("重试").nth(1).click();
  await expect(panel).toContainText("Claude Code 已启动");
  expect(asked).toEqual([`POST jobs/${STOPPED}/retry`]);
  await panel.getByRole("button", { name: "查看日志" }).click();
  await expect(page.getByRole("dialog", { name: "Agent 运行日志" })).toContainText("正在读取原图");
  expect([...new Set(logs)]).toEqual([SESSION]); // a job without a log is not asked for one
});

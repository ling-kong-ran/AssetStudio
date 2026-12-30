import { expect, test, type Page, type Route } from "@playwright/test";
import type {
  InterruptRequest, OutputFile, PartStep, WorkflowChild, WorkflowEvent, WorkflowNode, WorkflowPolicy, WorkflowRunDetail,
} from "../src/workflow/types";

const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");

function glb(name: string, articulated = false) {
  const v = new Float32Array([-1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0.5, 1]);
  const scene = {
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: articulated ? [
      { mesh: 0, name, children: [1] },
      { mesh: 1, name: "arm", children: [2], extras: { studioJoint: { type: "hinge" } } },
      { mesh: 1, name: "wrist", extras: { studioJoint: { type: "hinge" } } },
      { mesh: 0, name: "inactive" },
    ] : [{ mesh: 0, name }],
    meshes: (articulated ? [1, 2] : [1]).map(count => ({
      primitives: Array.from({ length: count }, () => ({ attributes: { POSITION: 0, TEXCOORD_0: 1 } })),
    })),
    buffers: [{ byteLength: 60, uri: "data:application/octet-stream;base64," + Buffer.from(v.buffer).toString("base64") }],
    bufferViews: [{ buffer: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 24 }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: "VEC3", min: [-1, 0, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: "VEC2" }],
  };
  const json = JSON.stringify(scene);
  const chunk = Buffer.from(json.padEnd(Math.ceil(json.length / 4) * 4, " "));
  const header = Buffer.from(new Uint32Array([0x46546c67, 2, chunk.length + 20, chunk.length, 0x4e4f534a]).buffer);
  return Buffer.concat([header, chunk]);
}

const NODE_DEFS: Array<[string, string, string, WorkflowNode["by"]]> = [
  ["split", "拆件规划", "plan", "ai"], ["budget", "预算评估", "plan", "ai"],
  ["draw", "画四视图", "sheets", "ai"], ["blueprint", "核对图纸", "sheets", "ai"],
  ["shape", "建外形", "build", "paid"], ["join", "装配", "build", "program"],
];
const STAGES = [{ id: "plan", label: "规划拆件" }, { id: "sheets", label: "四视图" }, { id: "build", label: "高模" }];
const STOPS = ["blueprint"];

function interrupt(kind: InterruptRequest["kind"], extra: Partial<InterruptRequest> = {}): InterruptRequest {
  const gallery = kind === "gallery_review";
  return {
    interruptId: "i1", runId: "r1", domain: "model_3d", nodeId: "blueprint", kind,
    title: gallery ? "审核 3 个组件的四视图" : "高模装配好了，确认后自动交付",
    summary: gallery ? "对照概念图检查形状。" : "48,200 面 · 0 处穿插",
    items: gallery ? ["citadel", "walls", "ice"].map((id, n) => ({
      id, label: ["指挥塔", "城墙与角炮", "冰晶基座"][n], imageUrl: `draw/${id}/1/sheet.png`, // as the daemon sends it: relative to the run's folder
      meta: { size: "1.9 × 4.1 m", audit: "四个视图比例一致", ...(n === 2 ? { formType: "organic" } : { formType: "hard_surface", recommended: "blender" }), backendOptions: [{ id: "blender", label: "Blender AI 建模" }, { id: "tripo", label: "Tripo 生成" }] },
      editableFields: { backend: n === 2 ? null : "blender" },
    })) : [],
    assetId: kind === "viewport_review" ? "hp" : null,
    options: gallery
      ? [{ action: "replan", label: "重新规划拆件", style: "secondary" }, { action: "revise", label: "仅重画打回项", style: "primary", requiresNote: true }, { action: "approve", label: "全部通过，开始建高模", style: "primary" }]
      : [{ action: "revise", label: "按批注局部返工", style: "primary", requiresNote: true }, { action: "approve", label: "定版并交付", style: "primary" }],
    createdAt: 1, expiresAt: null, data: { referenceUrl: "draw/citadel/1/crop.png" },
    ...extra,
  };
}

/** A part of the run; without more, one that nothing can be done with now. */
function child(given: Pick<WorkflowChild, "id" | "title" | "status"> & Partial<WorkflowChild>): WorkflowChild {
  return { graph: "c", componentId: given.id.split(":").at(-1)!, currentNode: null, currentLabel: null, error: null, updatedAt: 1,
    stopping: false, recoverable: false, steps: [], ...given };
}
const stepsOf = (status: PartStep["status"], canRedo: boolean): PartStep[] =>
  [["draw", "画四视图"], ["blueprint", "核对图纸"]].map(([id, label]) => ({ id, label, status, canRedo }));

class Daemon {
  run: WorkflowRunDetail;
  /** What the next change is refused with, and the daemon's code for it. */
  refuses = "";
  code = "";
  events: WorkflowEvent[] = [];
  /** What the step "budget" has made. */
  files: OutputFile[] = [];
  down = false;
  calls: Array<{ method: string; path: string; body: any }> = [];
  eventPolls = 0;
  channels = { desktop: { enabled: false, delaySeconds: 30, available: true }, webhook: { enabled: false, url: "", secretMasked: null as string | null, includePaths: false } };
  defaults: any = { mode: "auto", spendCap: {}, workflows: {}, stops: {} };

  sites = [
    { id: "tripo", label: "Tripo", desktopOnline: true, loggedIn: true as boolean | null, resting: false },
    { id: "meshy", label: "Meshy", desktopOnline: true, loggedIn: false as boolean | null, resting: false },
  ];

  constructor(status: WorkflowRunDetail["status"], at: string | null, interrupts: InterruptRequest[] = []) {
    this.run = this.build(status, at, interrupts);
  }

  build(status: WorkflowRunDetail["status"], at: string | null, interrupts: InterruptRequest[]): WorkflowRunDetail {
    const idx = NODE_DEFS.findIndex((n) => n[0] === at);
    const stops = Object.fromEntries(NODE_DEFS.map((n) => [n[0], STOPS.includes(n[0])]));
    const nodes: WorkflowNode[] = NODE_DEFS.map(([id, label, stage, by], i) => ({
      id, label, stage, by, when: ["new", "change", "deliver"], saves: "已保存的结果", redo: "重跑这一步", stops: stops[id], times: i < idx || idx < 0 ? 1 : 0,
      status: idx < 0 ? "done" : i < idx ? "done" : i === idx ? (interrupts.length ? "waiting" : status === "failed" ? "failed" : "running") : "pending",
      startedAt: 1, seconds: i < idx ? 5 + i : null,
      progress: id === "draw" ? { done: 3, total: 3 } : null,
      canRedo: id !== "draw" && i < idx && status !== "running", hears: [], exports: false, entries: [],
    }));
    const policy: WorkflowPolicy = { mode: "key", stops: {}, spendCap: {} };
    return {
      id: "r1", domain: "model_3d", workflow: "model_3d.standard", workflowVersion: 1, workflowLabel: "3D 建模", fits: true, unfit: null, title: "冰霜磁轨要塞", status, currentNode: at, currentLabel: NODE_DEFS[idx]?.[1] ?? null,
      assetId: status === "completed" ? "hp" : null, error: null, createdAt: Date.now() / 1000 - 90, updatedAt: Date.now() / 1000, mode: "key", stopping: false, paid: false, ended: false, closed: false, refundUntil: [], touchUp: false, deliveries: [],
      recoverable: status !== "completed", restartable: true, pending: interrupts.length, passed: status === "completed" ? true : null,
      input: { prompt: "塔" }, stages: STAGES, nodes, children: [], interrupts, history: [], doubts: [], spent: {}, policy, digest: null, lastSeq: 0,
    };
  }

  push(kind: WorkflowEvent["kind"], payload: Record<string, unknown>, nodeId: string | null = null) {
    const seq = this.events.length + 1;
    this.events.push({ seq, runId: "r1", rootRunId: "r1", nodeId, kind, payload, ts: this.run.createdAt + seq });
    if (kind === "log" && typeof payload.picture === "string") {
      (this.run.progressPictures ??= []).push({ seq, runId: this.run.id, src: payload.picture, label: String(payload.text) });
    }
    this.run.lastSeq = seq;
  }

  async handle(route: Route) {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname.replace("/__studio/api", "");
    const method = req.method();
    if (this.down) return route.abort("connectionrefused");
    let body: any = null;
    try { body = req.postDataJSON(); } catch { body = null; }
    if (path.startsWith("/workflow/") && method !== "GET" && !path.endsWith("/presence")) this.calls.push({ method, path, body });
    const json = (j: unknown) => route.fulfill({ json: j as object });
    if (path === "/workflow/definitions") {
      return json({ definitions: [{ id: "model_3d.standard", version: 1, summary: "", domain: "model_3d", label: "3D 建模", stages: STAGES, keyStops: STOPS, everyStops: ["budget", "blueprint"],
        nodes: NODE_DEFS.map(([id, label, stage, by]) => ({ id, label, stage, by, saves: "", redo: "", when: ["new", "change"], canReview: true, skills: [], returnsTo: id === "blueprint" ? ["draw"] : [], hears: [], exports: false })) }] });
    }
    if (path === "/workflow/defaults") { if (method === "PUT") this.defaults = { ...this.defaults, ...body }; return json({ defaults: this.defaults }); }
    if (path.startsWith("/workflow/providers")) {
      if (method === "POST") this.sites = this.sites.map((s) => (path.includes(s.id) ? { ...s, loggedIn: true } : s));
      return json({ providers: this.sites });
    }
    if (path === "/workflow/channels") {
      if (method === "PUT") {
        this.channels = { desktop: { ...this.channels.desktop, ...body.desktop }, webhook: { ...this.channels.webhook, enabled: body.webhook.enabled, url: body.webhook.url, includePaths: body.webhook.includePaths, secretMasked: body.webhook.secret ? "••••" : this.channels.webhook.secretMasked } };
      }
      return json({ channels: this.channels });
    }
    if (path.startsWith("/workflow/channels/")) return json({ ok: true });
    if (path === "/workflow/presence") return json({ ok: true });
    if (path === "/workflow/runs" && method === "GET") {
      const { id, domain, workflow, workflowVersion, workflowLabel, fits, title, status, currentNode, currentLabel, assetId, error, createdAt, updatedAt, mode, recoverable, restartable, pending, passed } = this.run;
      if (url.searchParams.get("domain") && url.searchParams.get("domain") !== domain) return json({ runs: [] });
      return json({ runs: [{ id, domain, workflow, workflowVersion, workflowLabel, fits, title, status, currentNode, currentLabel, assetId, error, createdAt, updatedAt, mode, recoverable, restartable, pending, passed }] });
    }
    if (path === "/workflow/runs" && method === "POST") return json({ run: this.run });
    if (path.includes("/files/")) return route.fulfill({ body: PNG, contentType: "image/png" });
    const m = path.match(/^\/workflow\/runs\/([^/]+)(?:\/(\w+))?$/);
    if (!m) return route.fallback();
    const action = m[2];
    if (this.refuses && method === "POST") return route.fulfill({ status: 409, json: { code: this.code, detail: this.refuses, error: { message: this.refuses } } });
    if (!action) return json({ run: this.run });
    if (action === "outputs") {
      const nodes = (url.searchParams.get("nodes") ?? "").split(",").filter(Boolean);
      const label = (id: string) => NODE_DEFS.find((n) => n[0] === id)?.[1] ?? id;
      const sheets = ["指挥塔", "城墙与角炮", "冰晶基座"].map((title, i) => ({
        runId: `r1:sheet:p${i}`, title, status: "completed", componentId: `p${i}`, at: 1, times: i === 1 ? 2 : 1,
        files: [{ src: `refs/p${i}_sheet.png`, name: "sheet.png", kind: "picture", key: "sheet.path" }, { src: `draw/p${i}/1/crop.png`, name: "crop.png", kind: "picture", key: "sheet.cropPath" }],
        values: { sheet: { attempts: 1, path: `C:/x/p${i}/sheet.png` } },
      }));
      const items = (id: string) => id === "draw" ? sheets
        : id === "budget" ? [{ runId: "r1", title: "冰霜磁轨要塞", status: "running", componentId: null, at: 1, times: 1, files: this.files, values: { budget: { triangles: 8000 } } }] : [];
      return json({ outputs: Object.fromEntries(nodes.map((id) => [id, { nodeId: id, label: label(id), items: items(id) }])) });
    }
    if (action === "events") {
      this.eventPolls++;
      const after = Number(url.searchParams.get("after") ?? 0);
      for (let i = 0; i < 12; i++) {
        const fresh = this.events.filter((e) => e.seq > after);
        if (fresh.length || this.down) return this.down ? route.abort("connectionrefused") : json({ events: fresh, lastSeq: this.run.lastSeq });
        await new Promise((r) => setTimeout(r, 100));
      }
      return json({ events: [], lastSeq: this.run.lastSeq });
    }
    if (action === "policy") {
      this.run.policy = body;
      this.run.mode = body.mode;
      if (body.mode === "auto") { this.run.interrupts = []; this.run.pending = 0; this.run.status = "running"; this.run.nodes.forEach((n) => { if (n.status === "waiting") n.status = "running"; }); }
      this.run.nodes.forEach((n) => { if (body.mode === "custom") n.stops = !!body.stops[n.id]; });
      this.push("policy", {});
    }
    if (action === "resume") { this.run.interrupts = []; this.run.pending = 0; this.run.status = "running"; this.push("interrupt_resolved", {}); }
    if (action === "recover") { this.run.status = "running"; this.push("run_status", {}); }
    return json({ run: this.run });
  }
}

async function open(page: Page, daemon: Daemon, extra: (p: Page) => Promise<void> = async () => {}) {
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    sessionStorage.removeItem("asset-studio.workflow.dismissed");
  });
  await page.route("**/__studio/api/workflow/**", (r) => daemon.handle(r));
  await page.route("**/__studio/api/assets/hp/file", (r) => r.fulfill({ body: glb("tower"), contentType: "model/gltf-binary" }));
  await page.route("**/__studio/api/assets/hp/history", (r) => r.fulfill({ json: { revisions: [] } }));
  await page.route("**/__studio/api/assets/hp/masters", (r) => r.fulfill({ json: { available: false } }));
  await page.route("**/__studio/api/assets/hp/joints", (r) => r.fulfill({ json: { joints: [], status: "none" } }));
  await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [{ id: "hp", name: "Tower", source: "agent" }] } }));
  await extra(page);
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  await expect(page.locator(".ms-root")).toBeVisible({ timeout: 90_000 });
}

const step = (page: Page, n: number) => page.locator(".wf-steps > li").nth(n).locator(".wf-step");
const lastCall = (d: Daemon, suffix: string) => [...d.calls].reverse().find((c) => c.path.endsWith(suffix));

test("底部粘贴截图直接启动一次工作流，已打开的旧模型不受影响", async ({ page }) => {
  const d = new Daemon("running", "split");
  const estimates: string[] = []; // Creating a new model must not measure the asset open in the inspector.
  await open(page, d, async (p) => {
    await p.route("**/__studio/api/production/agent-model/capabilities", (r) =>
      r.fulfill({ json: { available: true, activeCli: "codex" } }));
    await p.route("**/__studio/api/production/model/triangle-budget", (r) => {
      estimates.push(r.request().url());
      return r.abort();
    });
    await p.route("**/__studio/api/workflow/runs?*", (r) =>
      lastCall(d, "/runs") ? d.handle(r) : r.fulfill({ json: { runs: [] } }));
  });
  await expect(page.getByRole("button", { name: "圈选局部修改" })).toBeEnabled();
  const input = page.getByLabel("向 3D 建模 Agent 发送新建或修改指令");
  // Before a run the bar shows the workflow of the workshop. The model the app opened by itself is not marked.
  await expect(page.locator(".wf-stepper.is-plan")).toHaveCount(1);
  await expect(page.getByRole("group", { name: "这次要做什么" })).toContainText("新建模型");
  await input.evaluate((el, bytes) => {
    const clipboardData = new DataTransfer();
    clipboardData.items.add(new File([new Uint8Array(bytes)], "fortress.png", { type: "image/png" }));
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true }));
  }, [...PNG]);
  await expect(page.getByRole("button", { name: "交给 Agent", exact: true })).toBeEnabled();
  await expect(page.getByRole("checkbox", { name: "强制生成四视图" })).toHaveCount(0);
  await expect(page.getByRole("checkbox", { name: "分组件设计" })).toHaveCount(0);
  await input.press("Enter");
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  expect(d.calls.filter((c) => c.path === "/workflow/runs")).toHaveLength(1);
  expect(lastCall(d, "/runs")?.body).toMatchObject({
    workflow: "model_3d.standard", input: { prompt: "", imageBase64: "data:image/png;base64," + PNG.toString("base64") },
  });
  expect(lastCall(d, "/runs")!.body.input).not.toHaveProperty("forceFourViews");
  expect(estimates).toEqual([]);
  await expect(page.getByRole("button", { name: "移除参考图" })).toHaveCount(0);
  await page.getByRole("button", { name: "流程图", exact: true }).click();
  await expect(page.locator(".wf-graph")).toBeVisible();
  await page.getByRole("button", { name: "工作流任务" }).click();
  await expect(page.getByText(d.run.title!, { exact: true }).last()).toBeVisible();
});

test("空库里一次放进两张图时，新建模型带上两张", async ({ page }) => {
  const d = new Daemon("running", "split");
  await open(page, d, async (p) => {
    await p.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [] } }));
    await p.route("**/__studio/api/production/agent-model/capabilities", (r) => r.fulfill({ json: { available: true, activeCli: "codex" } }));
    await p.route("**/__studio/api/production/agent-attachments?*", (r) => {
      const name = new URL(r.request().url()).searchParams.get("name")!;
      return r.fulfill({ json: { ok: true, attachment: { id: name, name, path: `/library/agent_attachments/${name}`, size: 4, mime: "image/png", kind: "image" } } });
    });
    await p.route("**/__studio/api/workflow/runs?*", (r) => lastCall(d, "/runs") ? d.handle(r) : r.fulfill({ json: { runs: [] } }));
  });
  await page.getByLabel("向 3D 建模 Agent 发送新建或修改指令").evaluate((el, bytes) => {
    const clipboardData = new DataTransfer();
    for (const name of ["front.png", "back.png"]) clipboardData.items.add(new File([new Uint8Array(bytes)], name, { type: "image/png" }));
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true }));
  }, [...PNG]);
  await expect(page.locator(".wa-attach-tray")).toContainText("back.png");
  await expect(page.locator(".wa-attach-tray")).not.toContainText("正在添加文件…");
  const paths = ["front.png", "back.png"].map((name) => ({ path: `/library/agent_attachments/${name}` }));
  await page.getByRole("button", { name: "交给 Agent", exact: true }).click();
  await expect.poll(() => lastCall(d, "/runs")?.body).toMatchObject({ workflow: "model_3d.standard", input: { prompt: "", imageBase64: null, attachments: paths } });
  expect(lastCall(d, "/runs")!.body.input).not.toHaveProperty("forceFourViews");
});

test("拆件清单有零件时也能填写总意见并重新规划", async ({ page }) => {
  const d = new Daemon("waiting_human", "split", [interrupt("gallery_review", {
    nodeId: "split", options: [{ action: "replan", label: "按意见重新拆件", style: "secondary", requiresNote: true }],
  })]);
  await open(page, d);
  const replan = page.getByRole("button", { name: "按意见重新拆件" });
  await expect(replan).toBeDisabled();
  // The box of the workshop is the one place to write it.
  await page.getByLabel("向 3D 建模 Agent 发送新建或修改指令").fill("补上左侧塔楼");
  await replan.click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({ action: "replan", note: "补上左侧塔楼" });
});

test("整体轮廓达标后，区分联合校准和仍待实模核对的局部", async ({ page }) => {
  const attempts = ["before", "after"].map((cameraFit, i) => ({
    id: cameraFit, placementFit: true, cameraFit, iou: i ? .81 : .69, version: 1, geometry: "drawings",
    camera: { azimuthDeg: 14, elevationDeg: 8, fovDeg: 32 },
    box: { iou: i ? .81 : .69, missingPx: 98, extraPx: 25, boundaryPx: 2 },
  }));
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review", {
    title: "粗模和概念图的比例对得上吗",
    items: ["overlay", "foreground", "before", "after"].map(id => ({ id, label: id, imageUrl: `blockout/${id}.png` })),
    options: [{ action: "approve", label: "继续", style: "primary" }],
    data: { issues: ["局部被挡住"], outline: { source: "segmentation", version: 1, size: [400, 300],
      pendingGeometry: true, attempts, placements: [] } },
  })]);
  await open(page, d);
  const overlay = page.getByRole("dialog", { name: "粗模和概念图的比例对得上吗" });
  await expect(overlay).toContainText("镜头与摆放校准前 · IoU 69.00%");
  await expect(overlay).toContainText("镜头与摆放校准后 · IoU 81.00%");
  await expect(overlay).toContainText("整体轮廓达标，局部偏差待实模复核。");
  await expect(overlay.getByText("局部被挡住")).not.toHaveClass(/bad/);
});

test("粗模轮廓：在前景蒙版上补一笔以后才能重新测量，涂抹跟着发出去，这时不能直接继续", async ({ page }) => {
  const attempts = ["before", "after"].map((cameraFit, i) => ({
    id: cameraFit, cameraFit, iou: i ? .83 : .58, version: 0, geometry: "drawings",
    camera: { azimuthDeg: i ? 60 : 120, elevationDeg: 24, fovDeg: 45 },
    box: { iou: i ? .83 : .58, missingPx: 200, extraPx: 25, boundaryPx: 2 },
  }));
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review", {
    title: "粗模和概念图的比例对得上吗",
    items: ["overlay", "foreground", "before", "after"].map((id) => ({ id, label: id, imageUrl: `blockout/${id}.png` })),
    options: [{ action: "review", label: "重新测量", style: "secondary" }, { action: "approve", label: "继续", style: "primary" }, { action: "replan", label: "重新拆件", style: "secondary" }],
    data: { issues: ["塔的轮廓偏窄"], outline: { source: "segmentation", version: 0, size: [400, 300], attempts, placements: [],
      measurement: { source: "concept", region: [.1, .2, .85, .8] } } },
  })]);
  await open(page, d);
  const overlay = page.getByRole("dialog", { name: "粗模和概念图的比例对得上吗" });
  const measure = overlay.getByRole("button", { name: "重新测量" }), goOn = overlay.getByRole("button", { name: "继续" });
  await expect(overlay).toContainText("塔的轮廓偏窄");
  await expect(overlay).toContainText("镜头校准前 · IoU 58.00%");
  await expect(overlay).toContainText("镜头校准后 · IoU 83.00%");
  await expect(overlay.locator(".geo-mask svg rect")).toHaveAttribute("x", "40");
  await expect(overlay.locator(".geo-mask svg rect")).toHaveAttribute("width", "300");
  await expect(measure).toBeDisabled();
  await expect(goOn).toBeEnabled();
  const mask = (await overlay.locator(".geo-mask svg").boundingBox())!;
  await page.mouse.move(mask.x + mask.width / 4, mask.y + mask.height / 4);
  await page.mouse.down();
  await page.mouse.move(mask.x + mask.width / 2, mask.y + mask.height / 4, { steps: 3 });
  await page.mouse.up();
  await expect(overlay.locator(".geo-mask svg rect")).toHaveCount(0);
  await expect(overlay).toContainText("框外的笔画也会生效");
  await expect(goOn).toBeDisabled();
  await measure.click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({ interruptId: "i1", action: "review", formValues: { strokes: [{ include: true, radius: 0.03 }] } });
  expect(lastCall(d, "/resume")!.body.formValues.strokes[0].points.length).toBeGreaterThan(1);
});

test("仅修复网格后先查看新意见和对照图再决定是否返工", async ({ page }) => {
  const d = new Daemon("waiting_human", "shape", [interrupt("form_confirm", {
    title: "网格修复后逐角复核未通过", items: [
      { id: "plate", label: "板件", status: "warning", imageUrl: "refs/abc_sheet.png", meta: { audit: "侧视图需修改材质" } },
    ], data: { fields: [] },
    options: [{ action: "approve", label: "按复核意见返工", style: "primary" }, { action: "abort", label: "停止", style: "danger" }],
  })]);
  await open(page, d);
  const overlay = page.getByRole("dialog", { name: "网格修复后逐角复核未通过" });
  await expect(overlay).toContainText("侧视图需修改材质");
  await overlay.getByRole("button", { name: "放大 板件" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(2);
  await page.keyboard.press("Escape");
  await expect(overlay.getByRole("button", { name: "停止" })).toBeVisible();
  expect(lastCall(d, "/resume")).toBeUndefined();
  await overlay.getByRole("button", { name: "按复核意见返工" }).click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({ interruptId: "i1", action: "approve" });
});

test("返工用不上文字时有自己的按钮，输入框不去答复它，写着的话留给下一个要求", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("form_confirm", {
    title: "交付体检结果", options: [{ action: "approve", label: "继续打包", style: "primary" }, { action: "revise", label: "回到重拓扑修复", style: "secondary", refusesNote: true }],
  })]);
  await open(page, d);
  const overlay = page.getByRole("dialog", { name: "交付体检结果" });
  await expect(overlay).toBeVisible();
  await expect(page.getByRole("group", { name: "这次要做什么" }).getByRole("status")).toHaveText("新建模型");
  const box = page.getByLabel("向 3D 建模 Agent 发送新建或修改指令");
  await box.fill("再做一把椅子");
  await overlay.getByRole("button", { name: "回到重拓扑修复" }).click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toEqual({ interruptId: "i1", action: "revise" });
  await expect(box).toHaveValue("再做一把椅子");
});

test("停在确认处：进度条标出等确认的阶段，全部通过一次提交所有项目", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review")]);
  await open(page, d);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  await expect(step(page, 0)).toHaveClass(/is-done/);
  await expect(step(page, 1)).toHaveClass(/is-wait/);
  await expect(step(page, 1)).toContainText("待确认");
  await expect(step(page, 2)).toHaveClass(/is-todo/);
  const overlay = page.getByRole("dialog", { name: "审核 3 个组件的四视图" });
  await expect(overlay).toBeVisible();
  await expect(overlay.locator(".wf-card")).toHaveCount(3);
  // The daemon names the pictures relative to the run's folder; they must load through the run's file route.
  await expect(overlay.locator(".wf-card img")).toHaveCount(3);
  await expect(overlay.locator(".wf-card img").first()).toBeVisible();
  await expect(overlay.getByRole("img", { name: "参考图" }).first()).toBeVisible();
  await overlay.getByRole("button", { name: "全部通过，开始建高模" }).click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({
    interruptId: "i1", action: "approve",
    itemDecisions: { citadel: { accept: true }, walls: { accept: true }, ice: { accept: true } },
  });
  await expect(overlay).toHaveCount(0);
});

test("四视图审核能看独立投影来源，滚到最后一件仍可放大切换补充视角", async ({ page }) => {
  const first = interrupt("gallery_review").items[0];
  const items = Array.from({ length: 12 }, (_, i) => ({
    ...first, id: `part_${i}`, label: `组件 ${i + 1}`, imageUrl: `draw/${i}/sheet.png`,
    meta: { ...first.meta, size: "0.018 × 0.14 × 0.021 m", drawingMethod: i ? "projection" : "picture",
      views: [{ label: "四视图", path: `draw/${i}/sheet.png` }, { label: "背面", path: `draw/${i}/reverse.png` },
        { label: "底部", path: `draw/${i}/underside.png` }] },
  }));
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review", { title: "核对组件图纸", items })]);
  await open(page, d);
  const panel = page.getByRole("dialog", { name: "核对组件图纸" });
  const cards = panel.locator(".wf-card");
  await expect(cards).toHaveCount(12);
  await expect(cards.first()).toContainText("图像绘制");
  const last = cards.last();
  await last.scrollIntoViewIfNeeded();
  const board = last.getByRole("button", { name: "放大 组件 12" });
  await expect(board).toContainText("独立投影 +2");
  await expect(board).toBeInViewport();
  await board.click();
  const enlarged = page.getByRole("dialog", { name: "组件 12", exact: true });
  for (const label of ["背面", "底部", "四视图"]) {
    await enlarged.getByRole("button", { name: label, exact: true }).click();
    await expect(enlarged.getByRole("img", { name: `组件 12 ${label}`, exact: true })).toBeVisible();
  }
  await page.keyboard.press("Escape");
  await expect(panel.getByRole("button", { name: "全部通过，开始建高模" })).toBeInViewport();
  await expect(last.getByRole("radio", { name: "合格" })).toBeChecked();
});

test("照着参考里一块做的项目，那一块显示在它旁边，放大时也在；别的项目照旧", async ({ page }) => {
  const [first, ...others] = interrupt("gallery_review").items;
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review", { data: {}, items: [{ ...first, referenceUrl: "draw/citadel/1/crop.png" }, ...others] })]);
  await open(page, d);
  const cards = page.getByRole("dialog", { name: "审核 3 个组件的四视图" }).locator(".wf-card");
  await expect(cards.nth(0).locator("img")).toHaveCount(2);
  await expect(cards.nth(1).locator("img")).toHaveCount(1);
  const [reference, made] = [cards.nth(0).getByRole("img", { name: "参考图" }), cards.nth(0).getByRole("img", { name: "指挥塔" })];
  await expect(reference).toBeVisible();
  const [left, right] = [(await reference.boundingBox())!, (await made.boundingBox())!];
  expect(left.x + left.width).toBeLessThanOrEqual(right.x + 1);
  expect(Math.abs(left.width - right.width) + Math.abs(left.height - right.height) + Math.abs(left.y - right.y)).toBeLessThan(3);
  await cards.nth(0).getByRole("button", { name: "放大 指挥塔" }).click();
  const enlarged = page.getByRole("dialog", { name: "指挥塔" });
  await expect(enlarged.getByRole("img", { name: "参考图" })).toBeVisible();
  await page.keyboard.press("Escape");
  await cards.nth(1).getByRole("button", { name: "放大 城墙与角炮" }).click();
  await expect(page.getByRole("dialog", { name: "城墙与角炮" }).getByRole("img", { name: "参考图" })).toHaveCount(0);
});

test("打回一项并写批注，只提交这一项，建模方式可改", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review")]);
  await open(page, d);
  const overlay = page.getByRole("dialog", { name: "审核 3 个组件的四视图" });
  // What it is made of decides the builder until a person picks one.
  await expect(overlay.locator('[data-item="walls"]')).toContainText("硬表面");
  await expect(overlay.getByLabel("城墙与角炮 的做法")).toHaveValue("blender");
  await expect(overlay.locator('[data-item="ice"]')).toContainText("有机形状");
  await expect(overlay.getByLabel("冰晶基座 的做法")).toHaveValue("");
  await overlay.getByLabel("冰晶基座 的做法").selectOption("tripo");
  await overlay.getByRole("radio", { name: /打回重做/ }).nth(2).click();
  const send = overlay.getByRole("button", { name: /仅重画打回项/ });
  await expect(send).toBeDisabled();
  await overlay.getByLabel("冰晶基座 的修改意见").fill("冰刺再高一点");
  await expect(send).toBeEnabled();
  await send.click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({
    action: "revise",
    itemDecisions: { citadel: { accept: true }, ice: { accept: false, note: "冰刺再高一点", backend: "tripo" } },
  });
});

test("要人动手的一步，回答用不上时问题还开着，原因写在它要做的事旁边", async ({ page }) => {
  const problem = "第 90 帧不存在，这一段只有 60 帧";
  const d = new Daemon("waiting_human", "blueprint", [interrupt("manual_action", { problem })]);
  await open(page, d);
  const asked = page.getByRole("alert").filter({ hasText: problem });
  await expect(asked).toBeVisible();
  await expect(asked.locator("..")).toContainText(d.run.interrupts[0].summary);
});

test("回答用不上而重新问时，之前写的意见还在，改一处就能再发", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review")]);
  await open(page, d);
  const overlay = page.getByRole("dialog", { name: "审核 3 个组件的四视图" });
  await overlay.getByRole("radio", { name: /打回重做/ }).nth(2).click();
  await overlay.getByLabel("冰晶基座 的修改意见").fill("第 90 帧再亮一点");
  await overlay.getByLabel("冰晶基座 的做法").selectOption("tripo");
  await overlay.getByRole("button", { name: /仅重画打回项/ }).click();
  await expect(overlay).toHaveCount(0);
  Object.assign(d.run, { status: "waiting_human", pending: 1, interrupts: [interrupt("gallery_review", { interruptId: "i1~2", problem: "第 90 帧不存在" })] });
  d.push("interrupt", {});
  await expect(overlay).toContainText("第 90 帧不存在");
  await expect(overlay.getByLabel("冰晶基座 的修改意见")).toHaveValue("第 90 帧再亮一点");
  await expect(overlay.getByLabel("冰晶基座 的做法")).toHaveValue("tripo");
  await expect(overlay.getByRole("radio", { name: /合格/ }).nth(0)).toBeChecked();
  // Another question of the same step starts empty.
  await overlay.getByRole("button", { name: /仅重画打回项/ }).click();
  await expect(overlay).toHaveCount(0);
  Object.assign(d.run, { status: "waiting_human", pending: 1, interrupts: [interrupt("gallery_review", { interruptId: "i2" })] });
  d.push("interrupt", {});
  await expect(overlay.getByRole("radio", { name: /打回重做/ }).nth(2)).not.toBeChecked();
});

test("停在确认处时切到无人托管，确认层消失", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review")]);
  await open(page, d);
  await expect(page.getByRole("dialog", { name: "审核 3 个组件的四视图" })).toBeVisible();
  await page.getByLabel("无人托管", { exact: true }).check({ force: true });
  await expect.poll(() => lastCall(d, "/policy")?.body?.mode).toBe("auto");
  await expect(page.getByRole("dialog", { name: "审核 3 个组件的四视图" })).toHaveCount(0);
});

for (const status of ["running", "failed"] as const) {
  test(`本任务生图渠道只影响当前任务，切换后不自动重试 · ${status}`, async ({ page }) => {
    const d = new Daemon(status, "shape");
    d.run.policy.spendCap = { tokens: 60 };
    await open(page, d);
    await page.getByRole("button", { name: /在哪些步骤停/ }).click();
    const source = page.getByRole("checkbox", { name: "仅本任务用 Agent 生图" });
    await expect(source).not.toBeChecked();
    await page.locator(".wf-images").click();
    await expect(source).toBeChecked();
    await expect.poll(() => lastCall(d, "/policy")?.body).toMatchObject({ imageSource: "agent", mode: "key", spendCap: { tokens: 60 } });
    await page.locator(".wf-images").click();
    await expect(source).not.toBeChecked();
    await expect.poll(() => lastCall(d, "/policy")?.body?.imageSource).toBe("global");
    expect(lastCall(d, "/recover")).toBeUndefined();
    expect(d.run.status).toBe(status);
  });
}

test("本任务生图渠道没有被保存时显示错误并保留当前选择", async ({ page }) => {
  const d = new Daemon("failed", "shape");
  await open(page, d);
  await page.route("**/workflow/runs/*/policy", route => route.fulfill({ json: { run: d.run } }));
  await page.getByRole("button", { name: /在哪些步骤停/ }).click();
  await page.locator(".wf-images").click();
  await expect(page.getByText("没有保存", { exact: false }).first()).toBeVisible();
  await expect(page.getByRole("checkbox", { name: "仅本任务用 Agent 生图" })).not.toBeChecked();
  expect(lastCall(d, "/recover")).toBeUndefined();
});

test("流程图分别列出回路、当前部件数与历次执行次数", async ({ page }) => {
  const d = new Daemon("running", "shape");
  d.run.loops = [
    { graph: "sheet", from: "blueprint", to: "draw", fromLabel: "核对", toLabel: "绘制", count: 4 },
    { graph: "main", from: "join", to: "shape", fromLabel: "装配", toLabel: "建模", count: 2 },
  ];
  const node = d.run.nodes.find((n) => n.id === "shape")!;
  node.progress = { done: 2, total: 3, unit: "component" };
  node.times = 7;
  await open(page, d);
  await page.getByRole("button", { name: "流程图" }).click();
  const chart = page.getByRole("region", { name: "流程图" });
  await expect(chart.locator(".wf-loops summary")).toContainText("核对 → 绘制 × 4");
  await chart.locator(".wf-loops summary").click();
  await expect(chart.locator(".wf-loops li")).toHaveCount(2);
  await expect(chart.locator(".wf-loops li").last()).toContainText("跑过 2 次");
  await chart.locator('[data-node="shape"]').click();
  await expect(chart.locator(".wf-ginfo")).toContainText("部件 2/3");
  await expect(chart.locator(".wf-ginfo")).toContainText("跑过 7 次");
  for (const viewport of [{ width: 780, height: 520 }, { width: 334, height: 1008 }, { width: 400, height: 334 }]) {
    await page.setViewportSize(viewport);
    await expect(chart.locator(".wf-loops summary")).toBeAttached();
    for (const row of await chart.locator(".wf-loops li").all()) {
      expect(await row.evaluate((el) => el.scrollWidth <= el.clientWidth + 1)).toBeTruthy();
    }
    await expect.poll(() => chart.evaluate((el) => el.scrollHeight - el.clientHeight)).toBeLessThanOrEqual(1);
    const pane = chart.locator(".wf-gscroll");
    await expect.poll(() => pane.evaluate((el) => el.clientHeight)).toBeGreaterThan(viewport.height / 4);
    if (viewport.width < 500) {
      await expect.poll(() => pane.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
      await expect.poll(() => chart.evaluate((el) => el.clientWidth)).toBeGreaterThan(viewport.width * .88);
      await expect(chart.getByRole("button", { name: "关闭流程图" })).toBeInViewport();
      const last = chart.locator(".wf-gnode").last();
      await last.scrollIntoViewIfNeeded();
      await expect(last).toBeInViewport({ ratio: .95 });
    }
  }
});

test("流程图的节点模型独立保存并可恢复 CLI 默认", async ({ page }) => {
  const d = new Daemon("running", "split");
  d.run.selection = {cli: "antigravity", model: "active", answers: null, reviews: null};
  d.run.nodes[0].startedAt = Date.now()/1000-95;
  await page.route("**/__studio/api/production/agent-model/models?cli=antigravity", r =>
    r.fulfill({json: {models: [{id: "chosen", label: "Studio model"}]}}));
  await open(page, d, p => p.route("**/__studio/api/production/agent-model/capabilities", r =>
    r.fulfill({json: { available: true, activeCli: "antigravity",
      clis: {antigravity: {label: "Test CLI", listsModels: true, efforts: ["low", "high"]}} }})));
  await expect(page.locator(".wf-step-clock").first()).toContainText("本步 1:");
  await page.getByRole("button", { name: "流程图" }).click();
  const graph = page.getByRole("region", { name: "流程图" });
  const form = graph.getByRole("region", {name: "节点模型"});
  await expect(form).toContainText("本次使用 · antigravity · active");
  const model = form.getByRole("combobox", {name: "模型", exact: true});
  await expect(model).toHaveValue("");
  await model.selectOption({label: "自定义"});
  await form.getByRole("textbox", {name: "模型 ID"}).fill("manual");
  await model.selectOption({label: "Studio model"});
  await form.getByRole("combobox", { name: "思考等级" }).selectOption("low");
  await form.getByRole("button", {name: "保存"}).click();
  await expect.poll(() => d.defaults.nodeAgents?.[d.run.workflow]?.split?.antigravity).toEqual({model: "chosen", effort: "low"});
  await expect(form).toContainText("本次使用 · antigravity · active");
  await graph.getByRole("button", { name: /^装配/ }).click();
  await expect(form).toHaveCount(0);
  await graph.getByRole("button", { name: /^画四视图/ }).click();
  await expect(model).toHaveValue("");
  await graph.getByRole("button", { name: /^拆件规划/ }).click();
  await expect(model).toHaveValue("id:chosen");
  await form.getByRole("button", {name: "恢复 CLI 默认"}).click();
  await expect(model).toHaveValue("");
  await expect(form.getByRole("combobox", { name: "思考等级" })).toHaveValue("");
});

test("流程图里单独设置一个节点做完等你确认", async ({ page }) => {
  const d = new Daemon("running", "shape");
  await open(page, d);
  await page.getByRole("button", { name: "流程图" }).click();
  const graph = page.getByRole("region", { name: "流程图" });
  await expect(graph.locator(".wf-gnode")).toHaveCount(6);
  await expect(graph.locator(".wf-gedges path.b")).toHaveCount(1);
  await graph.getByRole("button", { name: /^装配/ }).click();
  await graph.getByRole("radio", { name: /等你确认/ }).click();
  await expect.poll(() => lastCall(d, "/policy")?.body).toMatchObject({ mode: "custom", stops: { join: true, blueprint: true, shape: false } });
  await page.keyboard.press("Escape");
  await expect(graph).toHaveCount(0);
});

test("从已完成的阶段重新运行会回退到该阶段的第一个节点", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review")]);
  await open(page, d);
  await step(page, 0).click();
  const pop = page.getByRole("dialog", { name: "规划拆件" });
  await expect(pop).toContainText("2/2 个步骤已完成");
  await pop.getByRole("button", { name: "从这一步重新运行" }).click();
  await expect.poll(() => lastCall(d, "/rollback")?.body).toEqual({ nodeId: "split" });
});

test("中断后显示恢复条，写明停在哪里和没有自动继续的原因，接着做会请求恢复", async ({ page }) => {
  const d = new Daemon("interrupted", "shape");
  d.run.error = "应用已经连续 3 次在它做完一步之前退出，所以这次没有自动继续。可以手动接着做";
  d.run.children = [child({ id: "r1:c:a", title: "指挥塔", status: "interrupted", currentNode: "shape", currentLabel: "停在建外形" })];
  await open(page, d);
  const bar = page.getByRole("group", { name: "上次运行中断了，进度都在" });
  await expect(bar).toContainText("指挥塔 · 停在建外形");
  await expect(bar).toContainText(d.run.error);
  await bar.getByRole("button", { name: "接着做" }).click();
  await expect.poll(() => lastCall(d, "/recover")).toBeTruthy();
});

test("自己下载了几个模型时选一个用", async ({ page }) => {
  const d = new Daemon("waiting_human", "shape", [interrupt("form_confirm", {
    nodeId: "shape", title: "用哪一个模型", summary: "一只铜铃：你从 Meshy 下载了 2 个模型。", items: [],
    options: [{ action: "approve", label: "用这个", style: "primary" }, { action: "retain", label: "都不是", style: "secondary" }, { action: "abort", label: "停止", style: "danger" }],
    data: { componentId: "", fields: [{ id: "model", type: "select", label: "模型", value: "a2",
      options: [{ id: "a2", label: "bell-2.glb（10:42 下载）" }, { id: "a1", label: "bell.glb（10:31 下载）" }] }] },
  })]);
  await open(page, d);
  const asked = page.getByRole("dialog", { name: "用哪一个模型" });
  await asked.getByLabel("模型", { exact: true }).selectOption("a1");
  await expect(asked.getByRole("button", { name: "都不是" })).toBeVisible();
  await asked.getByRole("button", { name: "用这个" }).click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({ interruptId: "i1", action: "approve", formValues: { model: "a1" } });
});

test("制作过程能跟随新图、停在选中的旧图、重新打开和报告读取失败", async ({ page }) => {
  const d = new Daemon("running", "shape");
  d.push("log", { text: "最早一版", picture: "draw/one.png" }, "shape");
  for (let n = 0; n < 160; n++) d.push("log", { text: String(n) }, "shape");
  d.push("log", { text: "另一份", picture: "draw/two.png" }, "shape");
  await open(page, d, p => p.route("**/files/draw/missing.png", r => r.fulfill({status: 404})));
  const panel = page.getByRole("region", { name: "制作过程" });
  await expect(panel.getByRole("img", { name: "另一份" })).toBeVisible();
  const first = panel.getByRole("button", { name: "最早一版" });
  await first.click();
  d.push("log", { text: "又一版", picture: "draw/three.png" }, "shape");
  await expect(panel.getByRole("button", { name: "又一版" })).toBeVisible();
  await expect(panel.getByRole("img", { name: "最早一版" })).toBeVisible();
  await panel.getByRole("button", { name: "跟随最新" }).click();
  await expect(panel.getByRole("img", { name: "又一版" })).toBeVisible();
  await page.getByRole("button", { name: "收起，先看视口" }).click();
  await expect(panel).toBeHidden();
  await page.getByRole("button", { name: "看生成进度" }).click();
  await expect(first).toBeVisible();
  d.push("log", { text: "读不到", picture: "draw/missing.png" }, "shape");
  await expect(panel.locator(".wf-made-view").getByRole("alert")).toContainText("图像读取失败");
  await first.click();
  await expect(panel.getByRole("img", { name: "最早一版" })).toBeVisible();
});

test("按制作任务查看过程图，来源按运行标识区分，离开图片释放大图", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.createdAt = Date.now() / 1000 - 3723;
  const id = "r1:part:first", other = "r1:part:second";
  d.run.children = [id, other].map(key => child({id: key, title: "同名任务", status: "running", currentLabel: "制作"}));
  d.run.progressPictures = [
    {seq: 1, runId: d.run.id, src:"draw/root.png", label:"主任务效果图"},
    {seq: 2, runId: other, src:"draw/two.png", label:"旧稿"},
    {seq: 3, runId: id, src:"draw/one.png", label:"当前草稿"},
  ];
  await open(page, d);
  const panel = page.getByRole("region", { name: "运行进度" });
  await expect(panel.getByRole("button", {name:"查看运行耗时"})).toContainText(/1:02:\d{2}/);
  const toggle = panel.getByRole("button", {name:"制作过程"});
  await expect(toggle.locator("img")).toHaveAttribute("src", /^blob:/);
  await toggle.click();
  const gallery = panel.getByRole("region", {name:"制作过程"});
  await expect(gallery.getByRole("img", {name:"当前草稿"})).toBeVisible();
  await gallery.getByRole("button", {name:"上一张"}).click();
  await gallery.getByRole("button", {name:"设为对照"}).click();
  await gallery.getByRole("button", {name:"下一张"}).click();
  const slider = gallery.getByRole("slider", {name:"滑动对比"});
  await expect(slider).toBeVisible();
  await slider.press("ArrowRight");
  await expect(slider).toHaveAttribute("aria-valuetext", "#2 · 旧稿 51% · #3 · 当前草稿 49%");
  const area = await gallery.locator(".wf-made-view").boundingBox(), bounds = await slider.boundingBox();
  expect(bounds!.height).toBeGreaterThan(0);
  expect(bounds!.height).toBeLessThanOrEqual(area!.height + 1);
  const filter = panel.getByRole("combobox", {name:"图片来源"});
  await filter.selectOption(other);
  await expect(slider).toHaveCount(0);
  const previous = gallery.getByRole("img", {name:"旧稿"});
  await expect(previous).toBeVisible();
  await expect(gallery.getByRole("button", {name:"当前草稿"})).toHaveCount(0);
  const oldUrl = await previous.getAttribute("src");
  await filter.selectOption(id);
  await expect(gallery.getByRole("img", {name:"当前草稿"})).toBeVisible();
  await expect(gallery.getByRole("img", {name:"旧稿"})).toHaveCount(0);
  expect(oldUrl).toMatch(/^blob:/);
  await expect.poll(() => page.evaluate(async url => {
    try { return (await fetch(url!)).ok; } catch { return false; }
  }, oldUrl)).toBe(false);
  await filter.selectOption(d.run.id);
  await expect(gallery.getByRole("img", {name:"主任务效果图"})).toBeVisible();
  await panel.getByRole("button", {name:"返回任务列表"}).click();
  await expect(panel.getByRole("listitem")).toHaveCount(2);
  await expect(toggle).toBeVisible();
});

// The part list scrolls inside the feed instead of spilling over the input.
test("零件很多时运行进度的零件列表在面板里滚动，不压住输入框", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.children = Array.from({ length: 24 }, (_, i) => child({ id: `r1:c:${i}`, title: `零件 ${i + 1}`, status: "queued" }));
  await open(page, d);
  await page.getByRole("button", { name: "展开日志" }).click();
  const lanes = page.locator(".wf-lanes");
  await expect(lanes).toContainText("零件 1");
  const input = page.getByLabel("向 3D 建模 Agent 发送新建或修改指令");
  const [list, box] = [await lanes.boundingBox(), await input.boundingBox()];
  expect(list!.y + list!.height).toBeLessThanOrEqual(box!.y);
  expect(await lanes.evaluate((el) => el.scrollHeight > el.clientHeight && getComputedStyle(el).overflowY === "auto")).toBe(true);
  await lanes.getByText("零件 24").scrollIntoViewIfNeeded();
  const last = await lanes.getByText("零件 24").boundingBox();
  expect(last!.y + last!.height).toBeLessThanOrEqual(box!.y);
});

test("有一件没做成而停下时，写出是哪一件、停在哪一步和原因", async ({ page }) => {
  const d = new Daemon("failed", "draw");
  d.run.error = "必要的任务没有完成（部件甲），重试时保留已完成的部分";
  const at = { graph: "sheet", currentNode: "draw", currentLabel: "画四视图" };
  d.run.children = [
    child({ ...at, id: "r1:sheet:a", title: "部件甲", status: "failed", error: "生图渠道拒绝了请求：额度已经用完" }),
    child({ ...at, id: "r1:sheet:b", title: "部件乙", status: "completed" }),
  ];
  await open(page, d);
  const bar = page.locator(".wf-bar.is-bad");
  await expect(bar).toContainText("部件甲 · 画四视图 · 生图渠道拒绝了请求：额度已经用完");
  await expect(bar).not.toContainText("部件乙");
});

test("子任务等待确认时冻结实际运行耗时，停止整个任务指向父任务", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.children = [child({ id: "r1:module:m", title: "一项", graph: "module", status: "waiting_human" })];
  const elapsed = 50000;
  d.run.createdAt = Date.now() / 1000 - elapsed;
  await open(page, d, async p => {
    await p.route("**/workflow/runs/*/timing", route => route.fulfill({json: {
      elapsed, peakWorkers: 1, peakSessions: 0, unmatched: 0, activities: {}, sessionsAlone: null,
      seconds: { running: 3900, queued: 0, waiting_human: 46100, other: 0, parallel: 0, parallelSessions: 0 }
    }}));
  });
  const feed = page.locator(".wf-feed-head");
  await expect(feed).toContainText("实际运行 1:05:00 · 等你确认 12:");
  await expect(feed.locator(".spinner")).toHaveCount(0);
  await feed.getByRole("button", {name: "停止", exact: true}).click();
  await expect.poll(() => d.calls.at(-1)?.path).toBe("/workflow/runs/r1/cancel");
});

test("回退后显示本次重做的耗时与会话数，累计记录仍可查看", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.stages = d.run.stages.map(s => s.id === "sheets" ? {...s, seconds: 0, previousSeconds: 2193, reused: true} : s);
  d.run.children = [child({ id: "r1:module:m", title: "一项", graph: "module", status: "running" })];
  const period = (running: number, waiting_human: number, count: number) => ({
    elapsed: running + waiting_human, peakWorkers: 1, peakSessions: 1, unmatched: 0, sessionsAlone: running,
    seconds: { running, queued: 0, waiting_human, other: 0, parallel: 0, parallelSessions: 0 },
    activities: { agent: { seconds: running, count, failed: 0 } },
    steps: [{ workflow: "test", graph: "check", node: "compare", label: "逐角核对", done: count - 1, agent: count, channel: 0 }],
  });
  const timing = {...period(14880, 3300, 80), sinceRollback: period(180, 0, 3)};
  d.run.createdAt = Date.now() / 1000 - timing.elapsed;
  await open(page, d, async p => {
    await p.route("**/workflow/runs/*/timing", route => route.fulfill({json: timing}));
  });
  const timer = page.getByRole("region", { name: "运行进度" }).getByRole("button", { name: "查看运行耗时" });
  await expect(timer).toContainText(/本次重做 3:0\d/);
  const sheets = page.locator('.wf-stepper [data-step="sheets"]');
  await expect(sheets).toContainText("已复用");
  await expect(sheets).not.toContainText("36:33");
  await sheets.click();
  await expect(page.getByText("重做前累计耗时", {exact:false})).toContainText("36:33");
  await page.keyboard.press("Escape");
  await expect(timer).not.toContainText("等你确认");
  await timer.click();
  const details = page.getByRole("dialog", { name: "耗时明细" });
  await expect(details).toContainText("× 3");
  await details.locator(".wf-call-counts summary").click();
  const counts = details.getByRole("row", { name: /逐角核对/ });
  await expect(counts.getByRole("cell")).toHaveText(["2", "3"]);
  await details.getByRole("button", { name: "累计耗时" }).click();
  await expect(details).toContainText("× 80");
  await expect(counts.getByRole("cell")).toHaveText(["79", "80"]);
  await expect(details).toContainText("55:00");
  await details.getByRole("button", { name: "本次重做" }).click();
  await expect(details).not.toContainText("55:00");
});

test("耗时范围跟随所选任务，读不到子任务时清掉上一份明细，刷新重读同一项", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  const id = "r1:module:m";
  d.run.children = [child({ id, title: "模块甲", graph: "module", status: "running", currentLabel: "高模" })];
  let reads = 0;
  await open(page, d, async (p) => {
    await p.route("**/workflow/runs/*/timing", (route) => {
      const part = decodeURIComponent(new URL(route.request().url()).pathname.split("/").at(-2)!) === id;
      if (part && ++reads === 1) return route.fulfill({ status: 503, json: { detail: "计时暂不可用" } });
      const elapsed = part ? 103 : 246;
      return route.fulfill({ json: { elapsed, peakWorkers: 1, peakSessions: 0, unmatched: 0, activities: {},
        sessionsAlone: null, seconds: { running: elapsed - 2, queued: 2, waiting_human: 0, other: 0, parallel: 0, parallelSessions: 0 } } });
    });
  });
  await page.getByRole("region", { name: "运行进度" }).getByRole("button", { name: "查看运行耗时" }).click();
  const pop = page.getByRole("dialog", { name: "耗时明细" });
  await expect(pop).toContainText("4:06");
  const scope = pop.getByRole("combobox", { name: "耗时范围" });
  await scope.selectOption(id);
  await expect(pop.getByRole("alert")).toBeVisible();
  await expect(pop).not.toContainText("4:06");
  await pop.getByRole("button", { name: "刷新" }).click();
  await expect(pop).toContainText("1:43");
  await expect(pop.getByRole("alert")).toHaveCount(0);
  await expect(scope).toHaveValue(id);
  await scope.selectOption("r1");
  await expect(pop).toContainText("4:06");
  expect(reads).toBe(2);
});

test("只用当前分工统计进度，未启动的任务列出仍在等的输入", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.workerCapacity = 6;
  d.run.children = [
    child({id: "a", title: "实际执行的任务", status: "running", currentLabel: "高模", activeStepAt: Date.now() / 1000 - 68}),
    child({id: "past", title: "已经撤回的任务", status: "completed"}),
  ];
  d.run.workPlans = [{parentId: d.run.id, items: [
    {key: "first", after: [], state: "accepted", runId: null},
    {key: "now", after: [], state: "dispatched", runId: "a"},
    {key: "finish", after: ["first", "now"], state: "waiting", runId: null},
  ]}];
  await open(page, d);
  const panel = page.getByRole("region", { name: "运行进度" });
  await expect(panel).toContainText("1/3 个已完成");
  await expect(panel).toContainText("运行中 1，并发上限 6");
  await expect(panel.getByRole("listitem")).toHaveCount(3);
  const later = panel.getByRole("listitem", {name: "finish · 尚未开始"});
  await expect(later).toContainText("正在等待");
  await expect(later.locator("code")).toHaveText(["now"]);
  await expect(panel.locator(".wf-part-clock")).toHaveText(/本步 1:\d\d/);
  await expect(panel).not.toContainText("已经撤回的任务");
  await panel.getByText("任务说明").click();
  await expect(panel.getByText("实际执行的任务")).toBeVisible();
});

test("高模进度：没做成的模块标记失败、不算成功，运行中的数量和并发上限分开写", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.workerCapacity = 6;
  d.run.children = (["failed", "completed", "running", "running", "queued"] as const).map((status, i) => child({
    id: `r1:module:m${i}`, title: `模块 ${i}`, graph: "module", status, currentNode: "module_shape", currentLabel: "高模",
  }));
  await open(page, d);
  const panel = page.getByRole("region", { name: "运行进度" });
  await expect(panel).toContainText("1/5 个已完成");
  await expect(panel).toContainText("运行中 2，并发上限 6");
  await expect(panel.getByRole("listitem", { name: "模块 0 · 没成功" })).toHaveClass(/is-fail/);
});

// While the parts' sheets are drawn the stage shows one card per part: a finished sheet as its picture, a part being
// drawn shimmering over its crop of the concept, a queued one dimmed. It can be put away and brought back.
test("画四视图时舞台上每个零件一张卡片，画好的显示图，正在画的带生成动效", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  const part = (n: number, status: WorkflowChild["status"], extra: Partial<WorkflowChild>) => child({ id: `r1:sheet:p${n}`, graph: "sheet", title: ["指挥塔", "城墙与角炮", "冰晶基座"][n], status, currentNode: status === "running" ? "draw" : null, currentLabel: status === "running" ? "画四视图" : null, ...extra });
  d.run.inputPicture = "intake/concept.png";
  d.run.children = [
    part(0, "completed", { stepSeconds: 522, preview: "refs/abc_sheet.png", hint: { src: "intake/concept.png", box: [0.1, 0.1, 0.4, 0.5] } }),
    part(1, "running", { preview: null, hint: { src: "intake/concept.png", box: [0.4, 0.2, 0.9, 0.6] } }),
    part(2, "queued", { preview: null, hint: { src: "draw/p2/1/crop.png", box: null } }),
  ];
  await open(page, d);
  const panel = page.getByRole("region", { name: "运行进度" });
  await expect(panel).toBeVisible();
  await expect(panel.getByRole("heading")).toContainText("画四视图");
  await expect(panel).toContainText("1/3 个已完成");
  const cards = panel.locator(".wf-pcard");
  await expect(cards).toHaveCount(3);
  await expect(cards.locator(".wf-part-clock")).toHaveText("实际运行 8:42");
  await expect(cards.nth(0)).toHaveClass(/is-done/);
  await expect(cards.nth(0).locator("img.wf-made")).toHaveAttribute("src", /^blob:/);
  await expect(cards.nth(1)).toHaveClass(/is-run/);
  await expect(cards.nth(1).locator("img.wf-hint")).toBeVisible();
  expect(await cards.nth(1).locator(".wf-gen").evaluate((el) => getComputedStyle(el, "::after").animationName)).toBe("wf-sheen");
  await expect(cards.nth(2)).toHaveClass(/is-wait/);
  await expect(cards.nth(2)).toContainText("排队中");
  // What is on the stage can be seen and turned beside it, also in the middle and at the top.
  expect(await panel.evaluate((el: HTMLElement) => {
    const stage = el.offsetParent!.getBoundingClientRect();
    return [0.1, 0.5].flatMap((x) => [0.1, 0.5, 0.9].map((y) => el.contains(document.elementFromPoint(stage.x + stage.width * x, stage.y + stage.height * y))));
  })).not.toContain(true);
  await panel.getByRole("button", { name: "收起，先看视口" }).click();
  await expect(panel).toBeHidden();
  await page.getByRole("button", { name: "看生成进度" }).click();
  await expect(page.getByRole("region", { name: "运行进度" })).toBeVisible();
});

// Clicking a step shows what it produced: every part's sheet, browsable one by one, and the data the step wrote.
test("在流程图里点节点、在进度条上点阶段都能看到产出，四视图可以逐张翻看", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.nodes.forEach((n) => { if (n.id === "draw") n.status = "done"; });
  await open(page, d);
  await page.getByRole("button", { name: "流程图" }).click();
  await page.locator('[data-node="draw"]').click();
  const strip = page.getByLabel("画四视图的产出");
  await expect(strip).toContainText("6 张图");
  await expect(strip.locator(".wf-outs-thumb img")).toHaveCount(6);
  await strip.getByRole("button", { name: "查看全部产出" }).click();
  const gallery = page.getByRole("dialog", { name: "画四视图的产出" });
  await expect(gallery.locator(".wf-out-item")).toHaveCount(3);
  await expect(gallery.locator(".wf-out-item").nth(1)).toContainText("做了 2 次");
  await gallery.getByRole("button", { name: "放大 城墙与角炮 · sheet.png" }).click();
  await expect(gallery).toContainText("3/6");
  await page.keyboard.press("ArrowRight");
  await expect(gallery).toContainText("城墙与角炮 · crop.png");
  await gallery.getByRole("button", { name: "下一张" }).click();
  await expect(gallery).toContainText("5/6");
  await gallery.getByRole("button", { name: "全部" }).click();
  await gallery.locator(".wf-out-item").first().getByText("数据").click();
  await expect(gallery.locator(".wf-out-values").first()).toContainText("attempts");
  await page.keyboard.press("Escape");
  await expect(gallery).toHaveCount(0);

  await step(page, 0).click();
  await page.getByRole("dialog", { name: "规划拆件" }).getByRole("button", { name: "查看产出" }).click();
  const planned = page.getByRole("dialog", { name: "规划拆件的产出" });
  await expect(planned.getByRole("region", { name: "预算评估" })).toContainText("冰霜磁轨要塞");
  await planned.getByText("数据").click();
  await expect(planned.locator(".wf-out-values")).toContainText("8000");
});

test("产出里的声音和视频能播放，表格和其他文件列出名字", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  d.run.nodes.forEach((n) => { if (n.id === "budget") n.status = "done"; });
  d.files = [
    { src: "takes/jump.wav", name: "jump.wav", kind: "sound", key: "takes" }, { src: "takes/walk.webm", name: "walk.webm", kind: "video", key: "clip" },
    { src: "frames.csv", name: "frames.csv", kind: "table", key: "timing" }, { src: null, name: "body.glb", kind: "model", key: "model" },
  ];
  await open(page, d);
  await page.getByRole("button", { name: "流程图" }).click();
  await page.locator('[data-node="budget"]').click();
  const strip = page.getByLabel(/的产出$/);
  await expect(strip).toContainText("1 个模型 · 1 段声音 · 1 段视频 · 1 个文件");
  await strip.getByRole("button", { name: "查看全部产出" }).click();
  const gallery = page.getByRole("dialog");
  await expect(gallery.locator("audio")).toHaveAttribute("src", /^blob:/);
  await expect(gallery.locator("video")).toHaveAttribute("src", /^blob:/);
  for (const name of ["jump.wav", "walk.webm", "frames.csv", "body.glb"]) await expect(gallery.getByText(name, { exact: true })).toBeVisible();
});

test("高模定版条只应用已核验的摆放校正，不确认定版或重建部件", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("viewport_review", {
    data: { placementFit: { members: ["left"], before: .825, after: .881 } },
  })]);
  await open(page, d);
  const apply = page.getByRole("button", { name: /只校正摆放与比例并复查/ });
  await expect(apply).toContainText("82.5% → 88.1%");
  await expect(apply).toHaveAttribute("title", "left");
  const box = page.getByLabel("向 3D 建模 Agent 发送新建或修改指令");
  await box.fill("保留位置");
  await expect(apply).toBeDisabled();
  await box.fill("");
  await apply.click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toEqual({
    interruptId: "i1", action: "revise", formValues: { applyPlacements: true },
  });
});

test("高模定版条：选中部件并写意见后主按钮变成按批注返工", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("viewport_review", { nodeId: "blueprint" })]);
  await open(page, d);
  const bar = page.getByRole("group", { name: "高模装配好了，确认后自动交付" });
  await expect(bar.getByRole("button", { name: "定版并交付" })).toBeVisible();
  await page.getByRole("button", { name: /tower/ }).first().click();
  const bar2 = page.getByRole("group", { name: "按批注局部返工" });
  await expect(bar2).toContainText("只返工选中的 1 个部件");
  const send = bar2.getByRole("button", { name: "按批注局部返工" });
  await expect(send).toBeDisabled();
  await page.getByLabel("向 3D 建模 Agent 发送新建或修改指令").fill("塔再高一点");
  await expect(send).toBeEnabled();
  await send.click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({ action: "revise", note: "塔再高一点", selectedParts: ["tower"] });
  // Taken, and then of no use: the same question again, with the words and the part that were sent.
  const line = page.getByRole("group", { name: "这次要做什么" });
  await expect(line).not.toContainText("tower");
  Object.assign(d.run, { status: "waiting_human", pending: 1, interrupts: [interrupt("viewport_review", { nodeId: "blueprint", interruptId: "i1~2", problem: "这个部位不属于任何零件" })] });
  d.push("interrupt", {});
  await expect(bar2).toContainText("这个部位不属于任何零件");
  const box = page.getByLabel("向 3D 建模 Agent 发送新建或修改指令");
  await expect(box).toHaveValue("塔再高一点");
  await expect(line).toContainText("tower");
  // Not taken at all: the reason is written, and words and part stay where they are.
  Object.assign(d, { refuses: "这个运行是用另一个版本的工作流做的", code: "WORKFLOW_VERSION_CHANGED" });
  await send.click();
  const why = page.getByRole("alert").filter({ hasText: d.refuses });
  await expect(why).toBeVisible();
  await expect(box).toHaveValue("塔再高一点");
  await expect(line).toContainText("tower");
  // Answered from another place meanwhile is no failure: the run says how it goes on.
  // Resolve on receipt. An earlier poll could otherwise legitimately remove the
  // button before the click, skipping the conflict we mean to exercise.
  await page.route("**/__studio/api/workflow/runs/r1/resume", route => {
    Object.assign(d, { refuses: "这个确认已经处理过了", code: "WORKFLOW_INTERRUPT_RESOLVED" });
    Object.assign(d.run, { interrupts: [], pending: 0, status: "running" });
    return d.handle(route);
  }, { times: 1 });
  const sent = d.calls.filter(c => c.path.endsWith("/resume")).length;
  await send.click();
  await expect(bar2).toHaveCount(0);
  expect(d.calls.filter(c => c.path.endsWith("/resume"))).toHaveLength(sent + 1);
  await expect(page.getByRole("alert").filter({ hasText: /处理过了|另一个版本/ })).toHaveCount(0);
  await expect(box).toHaveValue("塔再高一点");
});

function evidenceForReview() {
  const axes = ["silhouette", "spatial", "geometry", "materials", "lighting"];
  const note = { view: "viewerPbr", note: "两面亮暗变化清晰" };
  const assessment = { ...Object.fromEntries(axes.map(k => [k, note])), brief: { ...note, status: "met" }, score: note };
  return { assessment, grades: Object.fromEntries(axes.map(k => [k, 7])) };
}

test("版本面板从当前材质分支找到母版，不按名称或第一条记录启动对照", async ({ page }) => {
  const d = new Daemon("completed", null);
  const read: string[] = [];
  await open(page, d, async p => {
    await p.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [
      { id: "hp", name: "Tower", source: "pbr_variant", parentAssetId: "base", revisionId: "finish" },
      { id: "other", name: "Tower", source: "agent", revisionId: "other-r" },
      { id: "base", name: "Former title", source: "agent", revisionId: "base-r" },
    ] } }));
    await p.route("**/__studio/api/assets/base/history", r => r.fulfill({ json: { revisions: [
      { id: "other-r", asset: "other", operation: { kind: "highpoly_master", masterOnly: true, runId: "unrelated" } },
      { id: "base-r", asset: "base", operation: { kind: "highpoly_master", masterOnly: true, runId: "original" } },
    ] } }));
    await p.route("**/__studio/api/workflow/runs/original", r => {
      read.push(r.request().method());
      return r.fulfill({ json: { run: { ...d.run, id: "original", assetId: "base", digest: { masterReview: {} } } } });
    });
  });
  const panel = page.getByRole("button", { name: /^版本(?: \d+)?$/ });
  await expect(panel).toBeVisible();
  if (await panel.getAttribute("aria-expanded") !== "true") await panel.click();
  const start = page.getByRole("button", { name: "复核当前版本", exact: true });
  await expect(start).toBeEnabled();
  expect(read).toContain("GET");
  expect(lastCall(d, "/runs")).toBeUndefined();
  await start.click();
  await expect.poll(() => lastCall(d, "/runs")?.body).toMatchObject({
    workflow: "model_3d.standard", input: { reviewRunId: "original", sourceAssetId: "hp" },
  });
});

test("视觉复核通过仍显示装配与审片退回及实际间隙", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.digest = { masterReview: { passed: false }, reviewDetails: {
    ...evidenceForReview(), score: 4, visualPass: true, orbit: "revise", interfaces: false,
    contactGaps: [{ nodes: ["panel", "frame"], gapM: .003625, toleranceM: .001 }],
    problems: { mat: 0, shape: 0, placement: 1 }, missing: 0, view: {},
  } };
  await open(page, d);
  const review = page.locator(".wf-master-grade");
  const summary = review.locator("summary").first();
  await expect(summary).toContainText("概念图还原 4/10 · 视觉复核 · 通过");
  await expect(summary).not.toContainText("最低");
  await expect(summary).toContainText("待处理 · 摆放 1");
  await expect(summary).not.toContainText("自动返工上限");
  await expect(summary).toContainText("装配与接缝 · 未通过");
  await expect(summary).toContainText("转台审片 · 未通过");
  await summary.click();
  await expect(review).toContainText("panel ↔ frame · 间隙 3.625 mm，允许 1 mm");
  d.run.digest.reviewDetails = { ...d.run.digest.reviewDetails, interfaces: true, reworkLimitReached: 2,
    problems: { shape: 3, mat: 1, placement: 0 },
    suggestions: [{ componentId: "panel", what: "边缘可再做一道装饰" }],
    contactGaps: [{ nodes: ["frame", "panel"], previousGapM: .003625, gapM: .00004, toleranceM: .001 }] };
  d.push("run_status", {});
  await expect(review).toContainText("frame ↔ panel · 已自动吸附 · 间隙 3.625 → 0.04 mm，允许 1 mm");
  await expect(summary).not.toContainText("装配与接缝 · 未通过");
  await expect(summary).toContainText("待处理 · 形状 3 / 材质 1");
  await review.getByText("可选改进，不影响交付", { exact: false }).click();
  await expect(review.getByText("边缘可再做一道装饰", { exact: false })).toBeVisible();
  await expect(summary).toContainText("已到自动返工上限（2 轮）");
  await expect(summary).toContainText("转台审片 · 未通过");
});

test("母版复核分开显示需求和概念还原，并能打开评分原图", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.digest = { masterReview: { passed: false }, reviewDetails: {
    ...evidenceForReview(), score: 4, visualPass: false, orbit: "revise", problems: { mat: 1, shape: 0, placement: 0 },
    view: {}, views: { viewerPbr: "actual.png" },
  } };
  await open(page, d);
  const review = page.locator(".wf-master-grade");
  await expect(review).toContainText("原始需求 · 已满足 · 概念图还原 4/10 · 视觉复核 · 未通过");
  await expect(review.locator("summary").first()).toContainText("转台审片 · 未通过");
  await review.getByText(/原始需求 · 已满足 · 概念图还原/).click();
  await review.getByText("评分依据", { exact: true }).click();
  await expect(review.getByText("两面亮暗变化清晰", { exact: true })).toHaveCount(7);
  await review.getByRole("button", { name: "工坊实渲" }).first().click();
  await expect(page.getByRole("dialog", { name: "工坊实渲" }).locator("img")).toBeVisible();
});

test("材质版本对照分开显示两轮判断，在窄窗口能从长评语回看证据", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.assetId = null;
  d.run.passed = null;
  const master = { ...evidenceForReview(), score: 7 };
  const current = { ...evidenceForReview(), score: 8 };
  const vote = { view: "studioLight", note: "可观察到不同的粗糙度。".repeat(30), closer: "master" };
  const views = { viewerPbr: { src: "pbr.png" }, studioLight: { src: "light.png" } };
  d.run.digest = { visualReview: {
    versions: { master: { assetId: "hp", sha256: "abc" }, current: { assetId: "alt", sha256: "def" } },
    references: { photo: { src: "ref.png" } }, views: { master: views, current: views },
    summary: { overall: "disagree", materials: "master" },
    rounds: [
      { master, current, order: ["master", "current"], overall: vote, materials: vote },
      { master: { ...master, score: 6 }, current, order: ["current", "master"], overall: { ...vote, closer: "current" }, materials: vote },
    ],
  } };
  await page.setViewportSize({ width: 470, height: 790 });
  await open(page, d);
  await page.getByRole("button", { name: "查看对照" }).click();
  const dialog = page.getByRole("dialog", { name: "版本对照" });
  await expect(dialog).toContainText("外观复核不改变整机验收结果");
  await expect(dialog.getByText("整体 · 两次判断不一致", { exact: true })).toBeVisible();
  await expect(dialog.getByRole("row", { name: "概念图还原 7/10 8/10" })).toBeVisible();
  await dialog.getByRole("button", { name: "第 2 轮" }).click();
  await expect(dialog.getByRole("row", { name: "概念图还原 6/10 8/10" })).toBeVisible();
  await dialog.getByRole("button", { name: /整体 · 材质修改版更接近参考图/ }).click();
  await expect(dialog.getByRole("button", { name: "影棚灯光", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect(dialog.locator(".image-compare")).toBeInViewport();
  await dialog.getByRole("button", { name: "同步缩放" }).click();
  await expect(dialog.getByRole("button", { name: "左图" })).toHaveCount(0);
  const move = dialog.getByRole("group", { name: "拖动移位，滚轮缩放" });
  await dialog.getByRole("button", { name: "放大" }).click();
  await move.press("ArrowRight");
  const transforms = () => dialog.locator(".image-compare img").evaluateAll(imgs => imgs.map(img => (img as HTMLElement).style.transform));
  const adjusted = await transforms();
  expect(adjusted).toHaveLength(2);
  expect(adjusted[0]).toBe(adjusted[1]);
  expect(adjusted[0]).not.toContain("scale(1)");
  await dialog.getByRole("button", { name: "滑动对比" }).click();
  await dialog.getByRole("slider", { name: "滑动对比" }).press("ArrowLeft");
  expect(await transforms()).toEqual(adjusted);
  await dialog.getByRole("button", { name: "还原对齐" }).click();
  expect((await transforms()).every(s => s.includes("scale(1)"))).toBe(true);
  expect(await dialog.locator(".wf-ver-content").evaluate(e => e.scrollWidth <= e.clientWidth + 1)).toBe(true);
  await dialog.getByRole("button", { name: "关闭" }).click();
  expect(d.calls.filter(c => c.path === "/workflow/runs")).toHaveLength(0);
});

test("高模人工定版和整机复核分别显示，长评语可以展开查看", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.passed = false;
  d.run.userApproved = true;
  const note = "观察到的表面区别".repeat(120);
  d.run.digest = {
    masterReview: { passed: false, parts: [
      { modelSha256: "a", sheetSha256: "b", comparisonSha256: "c", angles: ["front", "side", "back", "top"], passed: false },
      { sourceUnchanged: true, angles: [] },
    ] }, reasons: ["本轮复核需要修改", note],
    reviewDetails: { score: 5, threshold: 6, grades: {}, problems: { mat: 1, shape: 0, placement: 0 }, view: {} },
  };
  await open(page, d);
  const master = page.getByRole("group", { name: "高模母版 · 已人工定版" });
  await expect(master).toBeVisible();
  await master.locator("summary").click();
  await expect(master).toContainText("这份记录没有单独判断是否满足原始需求。");
  await expect(master).toContainText("单件逐角复核通过 1 · 已核对视角 4 · 装配后综合通过 0/1");
  const check = page.getByRole("group", { name: "整机复核 · 未达标" });
  await expect(check).toBeVisible();
  await expect(check).not.toContainText(note);
  await check.getByRole("button", { name: "检查结果 · 2" }).click();
  await expect(page.getByRole("dialog", { name: "检查结果 · 2" })).toContainText(note);
});

test("未达标的工作流模型在主视口保留预览，刷新模型库不把它变成正式资产", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.passed = false;
  let requests = 0;
  await open(page, d, async (p) => {
    await p.route("**/__studio/api/assets", (r) => {
      requests++;
      return r.fulfill({ json: { assets: [] } });
    });
  });
  const preview = page.getByTitle("工作流 · 预览", { exact: true }); // the heading of the stage; the line over the box names it too
  await expect(preview).toBeVisible();
  await expect(page.getByRole("button", { name: "圈选局部修改" })).toBeEnabled();
  const before = requests;
  await page.evaluate(() => window.dispatchEvent(new Event("studio-assets-changed")));
  await expect.poll(() => requests).toBeGreaterThan(before);
  await page.getByRole("button", { name: /^模型库 ·/ }).click();
  await expect(page.getByText(/当前筛选下暂无 3D 模型/)).toBeVisible();
  await expect(preview).toBeVisible();
  await expect(page.getByText("等待 Agent 交付模型")).toHaveCount(0);
  expect(await page.evaluate(() => sessionStorage.getItem("asset-studio.selection.model"))).not.toBe("hp");
});

for (const fromHistory of [false, true]) {
  test(`交付规格读取${fromHistory ? "资产历史，切换平台和对比上一版时各有各的" : "当前工作流，不取资产以前的"}`, async ({ page }) => {
    const d = new Daemon("completed", null);
    const measures: unknown[] = [];
    const spec = { category: "architecture", platform: "pc", maxTriangles: 5, lodLevels: [1, 0.5, 0.25], includeColliders: false };
    d.run.digest = { deliverySpec: fromHistory ? undefined : spec };
    await page.setViewportSize({ width: 1760, height: 996 });
    await open(page, d, async (p) => {
      await p.route("**/__studio/api/production/model/triangle-budget", r => {
        measures.push(r.request().postDataJSON());
        return r.fulfill({ json: { ok: true, source: "geometry", category: "architecture", platform: "mobile",
          maxTriangles: 4 } });
      });
      await p.route("**/__studio/api/assets/hp/file", r => r.fulfill({ body: glb("base", true), contentType: "model/gltf-binary" }));
      await p.route("**/__studio/api/assets/earlier/file", r => r.fulfill({ body: glb("old"), contentType: "model/gltf-binary" }));
      await p.route("**/__studio/api/assets/hp/history", r => r.fulfill({ json: { revisions: [
        { asset: "hp", id: "v1", parent: "v0", name: "model", created: 1, operation: { kind: "deliver_package",
          deliverySpec: fromHistory ? spec : { ...spec, maxTriangles: 9000 } } },
        { asset: "earlier", id: "v0", name: "earlier", created: 0, operation: { kind: "deliver_package",
          deliverySpec: { ...spec, platform: "mobile", maxTriangles: 55000, includeColliders: true } } },
      ] } }));
      await p.route("**/__studio/api/assets/hp/masters", r => r.fulfill({ json: {
        available: true, engineeringBytes: 100, exchangeBytes: 100, masterId: "master",
      } }));
    });
    await expect(page.getByRole("spinbutton", { name: "三角面预算" })).toHaveCount(0);
    const cap = page.locator('output[aria-label="三角面预算"], output[aria-label="预计三角面数"]');
    const calculate = page.getByRole("button", { name: "按模型和平台计算面数" });
    await expect(cap).toHaveText("5");
    await expect(page.getByText("本次交付不需要碰撞体")).toBeVisible();
    await expect(page.getByRole("meter", { name: "静态三角面预算使用量" })).toHaveAttribute("aria-valuenow", "5");
    await expect(page.getByText("100 / 50 / 25%", { exact: true })).toBeVisible();
    await expect(page.getByText("符合预算", { exact: true })).toBeVisible();
    await expect(page.getByText("接近上限", { exact: true })).toHaveCount(0);
    if (!fromHistory) return; // where the budget was read is the only difference
    const parts = page.locator(".list.parts .row-main");
    await expect(parts).toHaveCount(3);
    await expect(parts.nth(2)).toHaveAttribute("title", "wrist");
    await page.getByRole("group", { name: "目标平台" }).getByRole("button", { name: "PC" }).click();
    await expect(cap).toHaveText("5");
    const platforms = page.getByRole("group", { name: "目标平台" });
    await platforms.getByRole("button", { name: "移动端" }).click();
    await expect(cap).toHaveText("交付时自动计算面数");
    await calculate.click();
    await expect(cap).toHaveText("4");
    await expect(cap).toHaveAttribute("aria-label", "预计三角面数");
    await expect(page.getByText("超出预算", { exact: true })).toHaveCount(0);
    await expect(page.locator(".chk").filter({ hasText: /三角面\s*5\s*\/\s*5/ })).toBeVisible();
    expect(measures).toEqual([{ assetId: "hp", category: "architecture", platform: "mobile" }]);
    await platforms.getByRole("button", { name: "PC" }).click();
    await expect(cap).toHaveText("5");
    await expect(page.getByText("100 / 50 / 25%", { exact: true })).toBeVisible();
    await platforms.getByRole("button", { name: "移动端" }).click();
    await expect(cap).toHaveText("4");
    await platforms.getByRole("button", { name: "PC" }).click();
    await page.getByRole("button", { name: "对比上一版" }).click();
    await expect(calculate).toHaveCount(0);
    await expect(cap).toHaveText("55,000");
    await expect(page.getByText("本次交付不需要碰撞体")).toHaveCount(0);
    await expect(platforms.getByRole("button", { name: "PC" })).toBeDisabled();
    await expect(page.getByRole("meter", { name: "静态三角面预算使用量" })).toHaveAttribute("aria-valuenow", "1");
    await page.getByRole("button", { name: "返回当前" }).click();
    await expect(calculate).toBeEnabled();
    await page.evaluate(() => window.dispatchEvent(new Event("studio-assets-changed")));
    await expect(cap).toHaveText("5");
    await page.getByRole("button", { name: "从母版生成 PC 版" }).click();
    await expect.poll(() => lastCall(d, "/runs")?.body?.input).toMatchObject({
      sourceAssetId: "hp", deriveFromMaster: true, platform: "pc",
      budget: { category: "architecture", includeColliders: false },
    });
    expect(lastCall(d, "/runs")?.body?.input.budget).toEqual({ category: "architecture", includeColliders: false });
  });
}

test("质量通过但用时超标，参考分只展示，可选建议单列", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.digest = { qualityTarget: {
    visualScore: 62, reviewScore: 5, qualityMet: true, timeMet: false, checksPassed: true, wallSeconds: 1903, met: false,
  }, reviewDetails: { suggestions: [{ componentId: "frame", what: "备选表面处理" }] } };
  await open(page, d);
  const card = page.getByRole("group", { name: "建模目标 · 未达标" });
  await expect(card).toContainText("质量验收 通过 · 用时目标 未达标");
  await expect(card).toContainText("整机复核 5/10");
  await card.getByText("可选改进，不影响交付", { exact: false }).click();
  await expect(card.getByText("备选表面处理", { exact: false })).toBeVisible();
});

test("建模目标：没有评分的项不显示分数，复核没通过时已通过的检查照样列出", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.digest = { qualityTarget: { visualScore: null, reviewScore: 9.2, checksPassed: true, wallSeconds: 1903, met: false } };
  await open(page, d);
  const evidence = page.getByRole("group", { name: "建模目标 · 未达标" });
  await expect(evidence).toContainText("概念视角还原度 未评分");
  await expect(evidence).toContainText("整机复核 9.2/10");
  await expect(evidence).toContainText("已用时 31:43");
  await expect(evidence).not.toContainText("交付检查");

  d.run.digest = { qualityTarget: {
    visualScore: 58.47, reviewScore: 8, checksPassed: false, wallSeconds: 1298, met: false,
    card: { version: 1, score: 83.8, axes: {}, hardChecks: {
      sameDesign: true, masters: true, review: false, structure: true, delivery: true,
      textures: true, budget: true, lodContinuity: true,
    } },
  } };
  d.push("run_status", {}); // the page reads the run again
  const summary = evidence.locator("summary");
  await expect(summary).toContainText("整机复核 8/10 未通过");
  await expect(summary).toContainText("交付检查 通过");
  await summary.click();
  await expect(evidence.locator("dl div").filter({ hasText: "装配与接缝" }).locator("dd")).toHaveText("通过");
  await expect(evidence.locator("dl div").filter({ hasText: "整机复核" }).locator("dd")).toHaveText("未通过");
});

test("做完但未达标：写出原因和没把握的地方，只有指明了部件的能定位，任务列表里也写着；清单很长时收起，展开后按给出的顺序全部列出", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.passed = false;
  d.run.digest = { reasons: ["12 条非流形边"] };
  d.run.doubts = [
    { what: "重拓扑未产出合格低模", tool: "shape", nodeId: "retopo" },
    { componentId: null, what: "整机未通过检查", tool: "part", nodeId: "qa" },
    { componentId: "door", what: "离墙面有缝", tool: "joint", nodeId: "qa" },
  ];
  await open(page, d);
  await expect(page.getByRole("group", { name: "未达标" })).toContainText("12 条非流形边");
  const details = page.getByRole("group", { name: "做完了，有 3 处 AI 没把握" });
  for (const said of ["重拓扑未产出合格低模", "整机未通过检查", "door：离墙面有缝"]) await expect(details).toContainText(said);
  await expect(details.getByRole("button", { name: /^查看/ })).toHaveCount(1);
  await expect(details.getByRole("button", { name: "查看door" })).toBeVisible();
  await page.getByRole("button", { name: "工作流任务" }).click();
  await expect(page.getByRole("menu", { name: "工作流任务" })).toContainText("未达标");
  await page.keyboard.press("Escape");

  // Which doubts come first is said by the workflow (`doubts_first`, tests/backend/workflow/test_workflow_back.py); the page keeps that order.
  d.run.doubts = [
    { what: "未能完成交付检查", nodeId: "qa" },
    ...Array.from({ length: 12 }, (_, i) => ({ componentId: "panel", what: "细节 " + i, nodeId: "shape" })),
  ];
  d.push("run_status", {}); // the page reads the run again
  const many = page.getByRole("group", { name: "做完了，有 13 处 AI 没把握" });
  await expect(many.getByText("未能完成交付检查")).toBeHidden();
  await many.locator("summary").click();
  await expect(many.locator("li").first()).toHaveText("未能完成交付检查");
  await expect(many.locator("li").last()).toHaveText("panel：细节 11");
  await expect(many.locator("li")).toHaveCount(13);
});

test("从进度条的停点设置进入审批与通知：设置可以保存、密钥不回显，建模网站登录后检查一下就能用", async ({ page }) => {
  const d = new Daemon("completed", null);
  d.run.spent = { tokens: 30 };
  d.run.policy.spendCap = { tokens: 60 };
  await open(page, d);
  await page.getByRole("button", { name: /在哪些步骤停/ }).click();
  const gates = page.locator(".wf-gates");
  await expect(gates).toContainText("Token 30 / 60");
  await expect(gates.getByRole("checkbox", { name: "仅本任务用 Agent 生图" })).toHaveCount(0);
  await expect(gates).not.toContainText(/Tripo|Meshy/);
  await page.getByRole("button", { name: "默认方式与通知" }).click();
  const win = page.locator('.sw-window[data-pane="approvals"]');
  await expect(win.locator(".sw-pane-title")).toHaveText("审批与通知");
  await expect(win.getByLabel("Token 上限")).toBeInViewport();
  await win.getByRole("radio", { name: /关键处确认/ }).click();
  await win.getByLabel("3D 模型 的审批方式").selectOption("every");
  await win.getByLabel("Token 上限").fill("500");
  await win.getByLabel("系统通知").check({ force: true });
  await win.getByLabel("Webhook", { exact: true }).check({ force: true });
  await win.getByLabel("Webhook 地址").fill("https://example.com/hook");
  await win.getByLabel("签名密钥").fill("s3cret");
  await win.getByRole("button", { name: "保存", exact: true }).click();
  await expect(win).toContainText("已保存");
  expect(lastCall(d, "/defaults")?.body).toMatchObject({ mode: "key", spendCap: { tokens: 500 }, workflows: { "model_3d.standard": "every" } });
  expect(lastCall(d, "/channels")?.body).toMatchObject({ desktop: { enabled: true }, webhook: { enabled: true, url: "https://example.com/hook", secret: "s3cret" } });
  await expect(win.getByLabel("签名密钥")).toHaveValue("");
  await expect(win.getByLabel("签名密钥")).toHaveAttribute("placeholder", "••••");

  const site = (id: string) => win.getByRole("region", { name: "在线建模网站" }).locator(`[data-site="${id}"]`);
  await expect(site("tripo")).toContainText("已登录，工作流可以用它");
  await expect(site("tripo").getByRole("button", { name: "登录 Tripo" })).toHaveCount(0);
  await expect(site("meshy")).toContainText("没有登录，工作流不会用它");
  await expect(site("meshy").getByRole("button", { name: "登录 Meshy" })).toBeVisible();
  await site("meshy").getByRole("button", { name: "检查 Meshy 的登录" }).click();
  await expect(site("meshy")).toContainText("已登录，工作流可以用它");
  expect(lastCall(d, "/providers/meshy/check")?.method).toBe("POST");
});

test("建模网站要你处理时能打开它，打不开时说明原因，处理完接着做", async ({ page }) => {
  const d = new Daemon("waiting_human", "shape", [interrupt("manual_action", {
    nodeId: "shape", title: "需要登录 Meshy", summary: "一只铜铃：没有登录 Meshy\n请打开 Meshy 的窗口处理，然后点「已处理，继续」。",
    options: [{ action: "approve", label: "已处理，继续", style: "primary" }, { action: "abort", label: "停止", style: "danger" }],
    data: { provider: "meshy", componentId: "" },
  })]);
  await page.addInitScript(() => {
    const opened: string[] = [];
    Object.assign(window, {
      __sites: { opened },
      assetStudio: { onAsset: () => () => {}, openProvider: async (site: string) => { opened.push(site); if (opened.length === 1) throw new Error("窗口没有打开"); } },
    });
  });
  await open(page, d);
  const asked = page.getByRole("group", { name: "需要登录 Meshy" });
  // Words cannot answer this: the box stays free for something new.
  await expect(page.getByRole("group", { name: "这次要做什么" })).toContainText("新建模型");
  await page.getByRole("button", { name: "打开 Meshy", exact: true }).click();
  await expect(asked.getByRole("alert")).toHaveText(/窗口没有打开/);
  await page.getByRole("button", { name: "打开 Meshy", exact: true }).click();
  await expect(asked.getByRole("alert")).toHaveCount(0);
  expect(await page.evaluate(() => (window as unknown as { __sites: { opened: string[] } }).__sites.opened)).toEqual(["meshy", "meshy"]);
  await page.getByRole("button", { name: "已处理，继续" }).click();
  await expect.poll(() => lastCall(d, "/resume")?.body).toMatchObject({ interruptId: "i1", action: "approve" });
});

test("守护进程中断后自动重连，事件不丢不重", async ({ page }) => {
  const d = new Daemon("running", "shape");
  await open(page, d);
  await expect(page.locator(".wf-feed")).toBeVisible();
  await page.getByRole("button", { name: "展开日志" }).click();
  d.push("log", { message: "第一条" }, "shape");
  d.push("log", { message: "第二条" }, "shape");
  await expect(page.locator(".wf-log")).toContainText("第二条");
  d.down = true;
  await expect(page.getByText("正在重新连接…")).toBeVisible();
  d.push("log", { message: "第三条" }, "shape");
  d.push("log", { message: "第四条" }, "shape");
  d.down = false;
  await expect(page.locator(".wf-log")).toContainText("第四条");
  await expect(page.getByText("正在重新连接…")).toHaveCount(0);
  const lines = await page.locator(".wf-log > div > span:last-child").allInnerTexts();
  expect(lines.filter((l) => l.startsWith("第"))).toEqual(["第一条", "第二条", "第三条", "第四条"]);
});

test("离开工坊后不再轮询事件", async ({ page }) => {
  const d = new Daemon("running", "shape");
  await open(page, d);
  await expect(page.locator(".wf-feed")).toBeVisible();
  await page.getByRole("button", { name: "动作工坊" }).click();
  // Until the other workshop is loaded, the one that was left is only hidden.
  await expect(page.getByRole("textbox", { name: "动作 AI 指令栏" })).toBeVisible({ timeout: 90_000 });
  await expect(page.getByRole("list", { name: "工作流进度" })).toHaveCount(0);
  await page.waitForTimeout(600);
  const polls = d.eventPolls;
  await page.waitForTimeout(1500);
  expect(d.eventPolls).toBe(polls);
});

// Several workflows can run at once and a workshop shows one: the top bar lists them all, from any workshop, and
// picking one opens its workshop on that run.
test("顶栏的工作流任务列出进行中的流程，点一下回到它的工坊", async ({ page }) => {
  const d = new Daemon("waiting_human", "blueprint", [interrupt("gallery_review")]);
  await open(page, d);
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  const tasks = page.getByRole("button", { name: "工作流任务" });
  await expect(tasks).toContainText("1");
  await tasks.click();
  const item = page.getByRole("menuitem", { name: /冰霜磁轨要塞/ });
  await expect(item).toContainText("3D 模型");
  await expect(item).toContainText("等你确认");
  await item.click();
  await expect(page.getByRole("button", { name: "3D 模型", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(page.getByRole("dialog", { name: "审核 3 个组件的四视图" })).toBeVisible();
});

test("没有上下限的数字可以输入负数和小数，没写完时不能提交", async ({ page }) => {
  const d = new Daemon("waiting_human", "budget", [interrupt("form_confirm", { nodeId: "budget", items: [], data: { fields: [
    { id: "offset", label: "偏移", type: "number", value: 5 }, { id: "other", label: "另一个", type: "number", value: 7 },
  ] } })]);
  await open(page, d);
  const field = page.getByLabel("偏移", { exact: true });
  const send = page.getByRole("dialog").getByRole("button", { name: "定版并交付" });
  await field.fill("");
  await field.pressSequentially("-");
  await expect(field).toHaveValue("-");
  await expect(send).toBeDisabled();
  await field.pressSequentially("0.5");
  await expect(field).toHaveValue("-0.5");
  await send.click();
  await expect.poll(() => lastCall(d, "/resume")?.body.formValues).toMatchObject({ offset: -0.5 });
});

test("详情读取失败后会自己重试，直到确认项出现", async ({ page }) => {
  const d = new Daemon("running", "shape");
  let broken = false, failures = 0;
  await open(page, d, async (p) => {
    await p.route("**/__studio/api/workflow/runs/r1", (r) => {
      if (!broken) return r.fallback();
      if (++failures >= 2) broken = false;
      return r.fulfill({ status: 500, json: { error: "x" } });
    });
  });
  await expect(page.locator(".wf-feed")).toBeVisible();
  broken = true;
  d.run = d.build("waiting_human", "blueprint", [interrupt("viewport_review", { nodeId: "blueprint" })]);
  d.push("interrupt", {}, "blueprint"); // the only event: nothing else would make the page read again
  await expect(page.getByRole("button", { name: "定版并交付" })).toBeVisible();
  expect(failures).toBe(2);
});

for (const assembled of [true, false]) {
  test(`从没把握清单进入微调：${assembled ? "装配过的运行改运行里的模型" : "没有装配步骤的运行改资产库里的模型"}`, async ({ page }) => {
    const d = new Daemon("completed", null);
    d.run.doubts = [{ componentId: "door", anchor: null, what: "离墙面有缝", tried: 2, tool: "part", nodeId: "shape" }];
    d.run.touchUp = assembled;
    const asked: string[] = [];
    const record = (r: Route) => { asked.push(new URL(r.request().url()).pathname.replace("/__studio/api", "")); return r; };
    await open(page, d, async (p) => {
      await p.route("**/__studio/api/assets/hp/edits", (r) => record(r).fulfill({ json: { edits: [], rerunFrom: null } }));
      await p.route("**/__studio/api/workflow/runs/r1/edits", (r) => record(r).fulfill({ json: { edits: [], rerunFrom: null, applied: true, baseModel: true } }));
      await p.route("**/__studio/api/workflow/runs/r1/edits/model", (r) => record(r).fulfill({ body: glb("base"), contentType: "model/gltf-binary" }));
    });
    await page.getByRole("button", { name: /^微调door/ }).click();
    await expect(page.locator(".tu-3d canvas")).toBeVisible();
    await expect.poll(() => [...new Set(asked)]).toEqual(assembled
      ? ["/workflow/runs/r1/edits", "/workflow/runs/r1/edits/model"] : ["/assets/hp/edits"]);
    // Baked records can be taken out again, so an empty list is something to apply there.
    const apply = page.getByRole("button", { name: "应用", exact: true });
    if (assembled) await expect(apply).toBeEnabled(); else await expect(apply).toBeDisabled();
  });
}

// ---------- stop, go on and do again: a run, one of its steps, one of its parts ----------

/** Four sheets in every state a part can have, as cards over the stage. */
function sheets(d: Daemon) {
  const at = { graph: "sheet", currentNode: "draw", currentLabel: "画四视图" };
  d.run.children = [
    child({ ...at, id: "r1:sheet:tower", title: "指挥塔", status: "completed", preview: "refs/a.png", stepSeconds: 182, steps: stepsOf("done", true) }),
    child({ ...at, id: "r1:sheet:wall", title: "城墙与角炮", status: "running", steps: stepsOf("running", false) }),
    child({ ...at, id: "r1:sheet:ice", title: "冰晶基座", status: "failed", error: "生图渠道拒绝了请求", recoverable: true, steps: stepsOf("failed", true).slice(0, 1) }),
    child({ ...at, id: "r1:sheet:flag", title: "旗帜", status: "cancelled", recoverable: true, steps: stepsOf("pending", true).slice(0, 1) }),
  ];
}

test("每个零件可以单独停止、重试、从选的一步重做，发出的是它自己的编号", async ({ page }) => {
  const d = new Daemon("waiting_children", "shape");
  sheets(d);
  await open(page, d);
  const panel = page.getByRole("region", { name: "运行进度" });
  await expect(panel.getByRole("listitem", { name: "旗帜 · 已停止" }).locator(".spinner")).toHaveCount(0);
  await expect(panel.getByRole("button", { name: "停止「指挥塔」" })).toHaveCount(0);
  await panel.getByRole("button", { name: "停止「城墙与角炮」" }).click();
  await expect.poll(() => d.calls.at(-1)?.path).toBe("/workflow/runs/r1%3Asheet%3Awall/cancel");
  await panel.getByRole("button", { name: "重试「冰晶基座」" }).click();
  await expect.poll(() => d.calls.at(-1)?.path).toBe("/workflow/runs/r1%3Asheet%3Aice/recover");
  sheets(d);
  d.run.status = "waiting_children";
  d.push("child", {});
  await panel.getByRole("button", { name: "重做「指挥塔」" }).click();
  const pick = page.getByRole("dialog", { name: "重做「指挥塔」" });
  await expect(pick.getByRole("listitem")).toHaveText(["画四视图", "核对图纸"]);
  await pick.getByRole("button", { name: "核对图纸" }).click();
  await expect.poll(() => d.calls.at(-1)).toMatchObject({ path: "/workflow/runs/r1%3Asheet%3Atower/rollback", body: { nodeId: "blueprint" } });
  await expect(pick).toHaveCount(0);
});

test("流程图里：做完的步骤可以重跑，没通过的可以重试，零件的步骤逐个重做", async ({ page }) => {
  const d = new Daemon("failed", "join");
  sheets(d);
  await open(page, d);
  await page.getByRole("button", { name: "流程图" }).click();
  const graph = page.getByRole("region", { name: "流程图" });
  await graph.getByRole("button", { name: "重试", exact: true }).click();
  await expect.poll(() => d.calls.at(-1)?.path).toBe("/workflow/runs/r1/recover");
  d.run.status = "failed";
  d.push("run_status", {});
  await graph.getByRole("button", { name: /^预算评估/ }).click();
  await graph.getByRole("button", { name: "从这一步重新运行" }).click();
  await expect.poll(() => d.calls.at(-1)).toMatchObject({ path: "/workflow/runs/r1/rollback", body: { nodeId: "budget" } });
  await graph.getByRole("button", { name: /^画四视图/ }).click();
  await graph.getByRole("button", { name: "逐个重做" }).click();
  const parts = page.getByRole("dialog", { name: "画四视图" });
  await expect(parts.getByRole("listitem")).toHaveCount(4);
  await expect(parts.locator(".wf-part-clock")).toHaveText("实际运行 3:02");
  await parts.getByRole("button", { name: "重做「指挥塔」" }).click();
  await expect.poll(() => d.calls.at(-1)).toMatchObject({ path: "/workflow/runs/r1%3Asheet%3Atower/rollback", body: { nodeId: "draw" } });
});

test("流程图开着时也能停止；正在运行时做完的步骤不能重跑，并写明原因", async ({ page }) => {
  const d = new Daemon("running", "shape");
  await open(page, d);
  await page.getByRole("button", { name: "流程图" }).click();
  const graph = page.getByRole("region", { name: "流程图" });
  await graph.getByRole("button", { name: /^预算评估/ }).click();
  const again = graph.getByRole("button", { name: "从这一步重新运行" });
  await expect(again).toBeDisabled();
  await expect(again).toHaveAttribute("title", /正在运行时不能回退/);
  await graph.getByRole("button", { name: "停止", exact: true }).click();
  await expect.poll(() => d.calls.at(-1)?.path).toBe("/workflow/runs/r1/cancel");
});

test("停止后先显示正在停止，步骤真正结束后才说已停止，并写出没有它也会接着进行的事", async ({ page }) => {
  const d = new Daemon("cancelled", "shape");
  d.run.stopping = true;
  d.run.error = "Meshy 上已经开始的生成会接着做完，可以在网站上找到。";
  await open(page, d);
  await expect(page.getByRole("group", { name: "正在停止…" })).toBeVisible();
  d.run.stopping = false;
  d.push("run_status", { status: "cancelled" });
  await expect(page.getByRole("group", { name: "已停止，进度都在" })).toContainText(d.run.error);
});

test("阶段的弹层里列出它的零件，没通过的阶段可以重试", async ({ page }) => {
  const d = new Daemon("failed", "join");
  sheets(d);
  await open(page, d);
  await step(page, 1).click();
  const stage = page.getByRole("dialog", { name: "四视图" });
  await expect(stage.getByRole("listitem")).toHaveCount(4);
  await stage.getByRole("button", { name: "接着做「旗帜」" }).click();
  await expect.poll(() => d.calls.at(-1)?.path).toBe("/workflow/runs/r1%3Asheet%3Aflag/recover");
  d.run.status = "failed";
  d.push("run_status", {});
  await page.keyboard.press("Escape");
  await step(page, 2).click();
  await page.getByRole("dialog", { name: "高模" }).getByRole("button", { name: "重试" }).click();
  await expect.poll(() => d.calls.at(-1)?.path).toBe("/workflow/runs/r1/recover");
});

test("被拒绝的操作写出原因，可以关掉", async ({ page }) => {
  const d = new Daemon("cancelled", "shape");
  d.refuses = "整个运行正在做后面的步骤，先停止它才能重做这个部分";
  await open(page, d);
  await page.getByRole("group", { name: "已停止，进度都在" }).getByRole("button", { name: "接着做" }).click();
  const why = page.getByRole("alert").filter({ hasText: d.refuses });
  await expect(why).toBeVisible();
  await why.getByRole("button", { name: "关闭提示" }).click();
  await expect(why).toHaveCount(0);
});

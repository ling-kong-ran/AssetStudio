import { test } from "@playwright/test";
import { expect, openDesign, openWorkshop } from "./fixtures/vfxWorkshop";

test("质检视图切换和父版本预览保留当前精修目标", async ({ page }) => {
  const vertices = new Float32Array([-1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0.5, 1]);
  function triangle(name: string) {
    const scene = {
      asset: {version: "2.0"}, scene: 0, scenes: [{nodes: [0]}], nodes: [{mesh: 0, name}],
      meshes: [{primitives: [{attributes: {POSITION: 0, TEXCOORD_0: 1}}]}],
      buffers: [{byteLength: 60, uri: "data:application/octet-stream;base64," + Buffer.from(vertices.buffer).toString("base64")}],
      bufferViews: [{buffer: 0, byteLength: 36}, {buffer: 0, byteOffset: 36, byteLength: 24}],
      accessors: [{bufferView: 0, componentType: 5126, count: 3, type: "VEC3", min: [-1, 0, 0], max: [1, 1, 0]},
                  {bufferView: 1, componentType: 5126, count: 3, type: "VEC2"}],
    };
    const json = JSON.stringify(scene);
    const chunk = Buffer.from(json.padEnd(Math.ceil(json.length / 4) * 4, " "));
    const header = Buffer.from(new Uint32Array([0x46546c67, 2, chunk.length + 20, chunk.length, 0x4e4f534a]).buffer);
    return Buffer.concat([header, chunk]);
  }
  const assets = [{id: "lod", name: "LOD", category: "scene_prop", source: "refine"}, {id: "master", name: "Master", category: "scene_prop", source: "local"}];
  const history = [
    {id: "child-rev", asset: "lod", parent: "parent-rev", operation: {bakeQuality: {
      part: "LOD", errorPixelRatio: 0.003, lowBlueRatio: 0.012, retried: true,
    }}},
    {id: "parent-rev", asset: "master", parent: null, operation: {}},
  ];
  await page.route("**/__studio/api/assets", r => r.fulfill({json: {assets}}));
  await page.route("**/__studio/api/assets/lod/history", r => r.fulfill({json: {
    revisions: history.map((rev, i) => ({...rev, created: 1, name: assets[i].name})),
  }}));
  let parentReads = 0;
  for (const asset of assets) {
    await page.route("**/__studio/api/assets/" + asset.id + "/file", r => {
      if (asset.id === "master") parentReads++;
      return r.fulfill({body: triangle(asset.name), contentType: "model/gltf-binary"});
    });
  }
  await page.goto("/");
  await page.getByRole("button", {name: "3D 模型", exact: true}).click();
  const inspector = page.getByRole("complementary", { name: "检查器" });
  const part = inspector.getByRole("button", { name: "LOD", exact: true });
  await part.click();
  await expect(part).toHaveAttribute("aria-pressed", "true");
  const view = page.getByRole("radiogroup", { name: "质检视图" });
  for (const mode of ["金属检视", "UV棋盘", "线框", "标准"]) {
    const option = view.getByRole("radio", { name: mode });
    await option.click();
    await expect(option).toHaveAttribute("aria-checked", "true");
    await expect(part).toHaveAttribute("aria-pressed", "true");
  }
  for (let i = 0; i < 2; i++) {
    await inspector.getByRole("button", { name: "对比上一版" }).click();
    const back = inspector.getByRole("button", { name: "返回当前" });
    await expect(back).toHaveAttribute("aria-pressed", "true");
    await expect(inspector.getByRole("button", { name: "Master", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "移除 LOD" })).toBeVisible();
    await back.click();
    await expect(part).toHaveAttribute("aria-pressed", "true");
  }
  expect(parentReads).toBe(1);
});

test("分层特效节点显隐、逐帧打关键帧与历史分支追溯端到端可用", async ({ page }) => {
  test.setTimeout(600_000);
  page.setDefaultTimeout(60_000);
  await openWorkshop(page);
  await expect(page).toHaveTitle(/AssetStudio/);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();

  // Toggle the hexagon layer off & verify persisted graph state
  const hideSurface = page.getByRole("button", { name: "隐藏图层 六边形" });
  await expect(hideSurface).toBeVisible();
  await hideSurface.click();
  await expect(page.getByRole("button", { name: "显示图层 六边形" })).toBeVisible();
  const hidden = await page.evaluate(() =>
    JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft")!).items[0].vfx.layers.map((l: { name: string; visible: boolean }) => [l.name, l.visible]),
  );
  expect(hidden).toContainEqual(["六边形", false]);

  // Add a per-frame keyframe at the current local frame on the particle count
  const keyBtn = page.getByRole("button", { name: /^星尘 数量 第\d+帧关键帧$/ });
  await expect(keyBtn).toBeVisible();
  await keyBtn.click();
  await expect(page.getByRole("button", { name: /^F\d+:/ })).toBeVisible();

  // Open History DAG modal, create a branch, and verify revision list
  await page.getByRole("button", { name: "历史与分支" }).click();
  const histDialog = page.getByRole("dialog", { name: "资产历史与分支追溯" });
  await expect(histDialog).toBeVisible();
  await histDialog.getByLabel("新建分支名称").fill("冰霜变体");
  await histDialog.getByRole("button", { name: "创建分支" }).click();
  await expect(histDialog).toContainText("分支 · 冰霜变体");
  await histDialog.getByRole("button", { name: "关闭历史面板" }).click();
});

test("可切换 3D 模型工坊、动作工坊与引擎环境面板", async ({ page }) => {
  await page.goto("/");

  // Switch to 3D Model Studio
  await page.getByRole("button", { name: "3D 模型" }).click();
  await expect(page.getByRole("region", { name: "当前模型信息与快捷操作" })).toBeVisible();
  await page.getByRole("button", { name: /^引擎 · 高级生成底座/ }).click();
  const providerSelect = page.getByLabel("模型生成底座");
  await expect(providerSelect).toBeVisible();
  await expect(providerSelect).toHaveValue("meshy_api");
  await providerSelect.selectOption("tripo_web");
  await expect(page.getByRole("button", { name: "打开 Tripo 网页登录" })).toBeVisible();
  await expect(providerSelect.locator('option[value="tripo_web"]')).toHaveText("Tripo 网页版 (AI 浏览器自动生成)");
  await expect(providerSelect.locator('option[value="meshy_web"]')).toHaveText("Meshy 网页版 (AI 浏览器自动生成)");
  await providerSelect.selectOption("meshy_web");
  await expect(page.getByRole("button", { name: "打开 Meshy 网页登录" })).toBeVisible();
  await providerSelect.selectOption("meshy_api");
  await expect(page.getByRole("button", { name: "打开 Meshy 网页登录" })).toHaveCount(0);
  await expect(page.getByLabel("3D 模型描述")).toBeVisible();

  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  await expect(page.getByRole("region", { name: "关键帧时间轴" })).toBeVisible();
  await expect(page.getByRole("button", { name: "动作库", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: /视频动捕/ }).first()).toBeVisible();

  // Open Settings Window -> Environment pane
  await page.getByRole("button", { name: "设置", exact: true }).click();
  const settingsDialog = page.getByRole("dialog", { name: "设置" });
  await expect(settingsDialog).toBeVisible();
  await settingsDialog.locator('[data-nav-pane="env"]').click();
  await expect(settingsDialog).toContainText(/Blender/i, { timeout: 15_000 });
  await expect(settingsDialog).toContainText(/Godot/i);
  await expect(settingsDialog).toContainText(/Unity/i);
  await expect(settingsDialog).toContainText(/Unreal/i);
  await settingsDialog.getByRole("button", { name: "关闭" }).click();
});

test("Tripo 网页版 AI 浏览器自动生成可调用桌面桥接并展示实时进度与等待登录状态", async ({ page }) => {
  await page.addInitScript(() => {
    const listeners = new Set<(ev: Record<string, unknown>) => void>();
    const calls: Array<Record<string, unknown>> = [];
    const cancelled: string[] = [];
    const opened: string[] = [];
    const clearedSessions: string[] = [];
    const sessions: Record<string, { provider: string; persistent: boolean; partition: string; cookieCount: number; hasSession: boolean }> = {
      tripo: { provider: "tripo", persistent: true, partition: "persist:tripo-studio", cookieCount: 3, hasSession: true },
      meshy: { provider: "meshy", persistent: true, partition: "persist:meshy-studio", cookieCount: 4, hasSession: true },
    };
    let currentState: Record<string, unknown> | null = null;

    (window as unknown as Record<string, unknown>).__autoMock = {
      calls,
      cancelled,
      opened,
      clearedSessions,
      emit(event: Record<string, unknown>) {
        currentState = event;
        listeners.forEach((fn) => fn(event));
      },
    };

    (window as unknown as Record<string, unknown>).assetStudio = {
      openProvider: async (kind: string) => {
        opened.push(kind);
      },
      getProviderSession: async (kind: string) => sessions[kind],
      clearProviderSession: async (kind: string) => {
        clearedSessions.push(kind);
        sessions[kind] = { ...sessions[kind], cookieCount: 0, hasSession: false };
        return sessions[kind];
      },
      onAsset: () => () => {},
      onAutomationProgress: (fn: (ev: Record<string, unknown>) => void) => {
        listeners.add(fn);
        return () => {
          listeners.delete(fn);
        };
      },
      getAutomationState: async () => currentState,
      cancelAutomation: async (jobId: string) => {
        cancelled.push(jobId);
      },
      automateProvider: async (req: Record<string, unknown>) => {
        calls.push(req);
        const event = {
          jobId: "job-tripo-001",
          provider: req.provider,
          stage: "awaiting_auth",
          percent: 15,
          message: "请在浏览器窗口中登录 Tripo 账号后继续",
        };
        currentState = event;
        listeners.forEach((fn) => fn(event));
        return { jobId: "job-tripo-001", ok: true };
      },
    };
  });

  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型" }).click();

  await page.getByRole("button", { name: /^引擎 · 高级生成底座/ }).click();
  const providerSelect = page.getByLabel("模型生成底座");
  await expect(providerSelect).toHaveValue("tripo_web");
  await providerSelect.selectOption("tripo_web");
  await expect(page.getByLabel("参考图（图生 3D 可选）")).toBeAttached();
  await expect(page.getByLabel("显示浏览器自动操作过程")).not.toBeChecked();

  await page.getByLabel("3D 模型描述").fill("冰霜符文长剑");
  await page.getByRole("button", { name: "生成 3D 模型", exact: true }).click();

  // Verify automateProvider was invoked with expected payload
  const calls = await page.evaluate(
    () => (window as unknown as { __autoMock: { calls: Array<Record<string, unknown>> } }).__autoMock.calls,
  );
  expect(calls).toHaveLength(1);
  expect(calls[0]).toMatchObject({
    provider: "tripo",
    prompt: "冰霜符文长剑",
    showWindow: false,
  });

  // Verify awaiting_auth amber card and controls
  const statusCard = page.getByRole("status", { name: "网页自动化任务状态" });
  await expect(statusCard).toBeVisible();
  await expect(statusCard).toHaveClass(/is-attention/);
  await expect(statusCard).toContainText("等待登录");
  await expect(statusCard).toContainText("请在浏览器窗口中登录 Tripo 账号后继续");
  await expect(statusCard).toContainText("15%");
  await expect(statusCard.getByRole("button", { name: "查看浏览器窗口" })).toBeVisible();
  await expect(statusCard.getByRole("button", { name: "取消任务" })).toBeVisible();

  // Emit live generating progress and verify update
  await page.evaluate(() => {
    (
      window as unknown as { __autoMock: { emit: (ev: Record<string, unknown>) => void } }
    ).__autoMock.emit({
      jobId: "job-tripo-001",
      provider: "tripo",
      stage: "generating",
      percent: 68,
      message: "Tripo 正在生成精细网格与 PBR 材质",
    });
  });
  await expect(statusCard).not.toHaveClass(/is-attention/);
  await expect(statusCard).toContainText("AI 正在生成 3D");
  await expect(statusCard).toContainText("68%");
  await expect(statusCard).toContainText("Tripo 正在生成精细网格与 PBR 材质");

  // Verify clicking cancel invokes cancelAutomation with jobId
  await statusCard.getByRole("button", { name: "取消任务" }).click();
  const cancelled = await page.evaluate(
    () => (window as unknown as { __autoMock: { cancelled: string[] } }).__autoMock.cancelled,
  );
  expect(cancelled).toEqual(["job-tripo-001"]);

  // Emit canceled state, then switch to Meshy and verify persisted cookie status & clearSession
  await page.evaluate(() => {
    (
      window as unknown as { __autoMock: { emit: (ev: Record<string, unknown>) => void } }
    ).__autoMock.emit({
      jobId: "job-tripo-001",
      provider: "tripo",
      stage: "canceled",
      percent: 68,
      message: "自动化任务已取消",
    });
  });
  await providerSelect.selectOption("meshy_web");
  await expect(page.getByText("Cookie 已持久化（重启保留 · 4 项）")).toBeVisible();
  await page.getByRole("button", { name: "清除登录" }).click();
  await expect(page.getByText("点击上方登录按钮后自动持久化 Cookie（重启保留）")).toBeVisible();
  const clearedSessions = await page.evaluate(
    () => (window as unknown as { __autoMock: { clearedSessions: string[] } }).__autoMock.clearedSessions,
  );
  expect(clearedSessions).toEqual(["meshy"]);
});

test("单特效时间轴内部分层独奏/打帧、视口3D拖拽移动与横向对比/居中叠合完整可用", async ({ page }) => {
  test.setTimeout(600_000);
  page.setDefaultTimeout(60_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await openWorkshop(page);

  // Open the shield and verify its internal sub-layers appear expanded in Timeline
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "独奏图层 测试护盾 六边形" })).toBeVisible();
  await expect(page.getByRole("button", { name: "时间轴隐藏图层 测试护盾 波纹" })).toBeVisible();

  // Solo 六边形 directly from Timeline, then unsolo
  await page.getByRole("button", { name: "独奏图层 测试护盾 六边形" }).click();
  await expect(page.getByRole("button", { name: "时间轴显示图层 测试护盾 波纹" })).toBeVisible();
  await expect(page.getByRole("button", { name: "时间轴显示图层 测试护盾 星尘" })).toBeVisible();
  await page.getByRole("button", { name: "独奏图层 测试护盾 六边形" }).click();
  await expect(page.getByRole("button", { name: "时间轴隐藏图层 测试护盾 波纹" })).toBeVisible();

  // Quick-add a keyframe on 波纹 directly from Timeline and verify diamond marker appears + layer highlight HUD activates
  await page.getByRole("slider", { name: "时间游标" }).fill("24");
  await page.getByRole("button", { name: "为 测试护盾 波纹 添加关键帧" }).click();
  await expect(page.getByRole("button", { name: "测试护盾 波纹 第24帧关键帧" })).toBeVisible();
  await expect(page.getByRole("status", { name: "当前高亮图层" })).toContainText("波纹");
  // Selected keyframe header pill shows Delete button, and right-edge button flips to remove toggle
  await expect(page.getByRole("button", { name: "删除选中关键帧" })).toBeVisible();
  await expect(page.getByRole("button", { name: "删除 测试护盾 波纹 当前帧关键帧" })).toBeVisible();
  // Pressing Delete removes ONLY the selected keyframe (not the whole VFX instance!)
  await page.keyboard.press("Delete");
  await expect(page.getByRole("button", { name: "测试护盾 波纹 第24帧关键帧" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  // Add again, drag keyframe horizontally to retime it, then delete via right-click context menu
  await page.getByRole("button", { name: "为 测试护盾 波纹 添加关键帧" }).click();
  const kfDot = page.getByRole("button", { name: "测试护盾 波纹 第24帧关键帧" });
  await expect(kfDot).toBeVisible();
  const kfBox = (await kfDot.boundingBox())!;
  await page.mouse.move(kfBox.x + kfBox.width / 2, kfBox.y + kfBox.height / 2);
  await page.mouse.down();
  await page.mouse.move(kfBox.x + kfBox.width / 2 + 120, kfBox.y + kfBox.height / 2, { steps: 6 });
  await page.mouse.up();
  await expect(page.getByRole("button", { name: "测试护盾 波纹 第24帧关键帧" })).toHaveCount(0);
  const movedKf = page.locator(".sub-keyframe-dot").first();
  await expect(movedKf).toBeVisible();
  await movedKf.click({ button: "right" });
  const menu = page.getByRole("menu");
  await expect(menu).toBeVisible();
  await expect(menu).toContainText(/关键帧 · 波纹 F\d+/);
  await page.getByRole("menuitem", { name: "删除此关键帧" }).click();
  await expect(page.locator(".sub-keyframe-dot")).toHaveCount(0);
  await page.getByRole("button", { name: "退出图层高亮" }).click();
  await expect(page.getByRole("status", { name: "当前高亮图层" })).toHaveCount(0);

  // Clicking a sub-layer in Timeline highlights it in the 3D scene; clicking again toggles it off
  const energyRowBtn = page.locator(".timeline-subrow").filter({ hasText: "六边形" }).locator(".sub-layer-name");
  await energyRowBtn.click();
  await expect(page.getByRole("status", { name: "当前高亮图层" })).toContainText("六边形");
  await energyRowBtn.click();
  await expect(page.getByRole("status", { name: "当前高亮图层" })).toHaveCount(0);

  // Drag the selected effect directly via its ground XZ move pad in the 3D viewport and confirm X/Z coordinates change
  const canvas = page.getByTestId("scene-canvas").locator("canvas");
  const box = (await canvas.boundingBox())!;
  const cx = box.x + box.width * 0.5;
  const cy = box.y + box.height * 0.61;
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 130, cy + 25, { steps: 10 });
  await page.mouse.up();

  const movedPos = await page.evaluate(() => {
    const raw = JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft") || "{}");
    return { x: raw.items?.[0]?.x ?? 0, z: raw.items?.[0]?.z ?? 0 };
  });
  expect(Math.hypot(movedPos.x, movedPos.z)).toBeGreaterThan(0.5);

  // Open a second effect and test one-click 横向对比 vs 居中叠合
  await openDesign(page, "strike", "测试雷击");
  await page.getByRole("button", { name: "横向排列对比" }).click();
  const spread = await page.evaluate(() => {
    const raw = JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft") || "{}");
    return (raw.items || []).map((i: { x: number; z: number }) => ({ x: i.x, z: i.z }));
  });
  expect(spread).toHaveLength(2);
  expect(Math.abs(spread[1].x - spread[0].x)).toBeGreaterThan(4);

  await page.getByTestId("viewport").getByRole("button", { name: "居中叠合" }).click();
  const stacked = await page.evaluate(() => {
    const raw = JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft") || "{}");
    return (raw.items || []).map((i: { x: number; z: number }) => ({ x: i.x, z: i.z }));
  });
  expect(stacked).toEqual([
    { x: 0, z: 0 },
    { x: 0, z: 0 },
  ]);
});

test("逐帧批注留言、MCP实时修改直播、3D视口截帧回传与改前改后一键对比端到端可用", async ({ page }) => {
  test.setTimeout(600_000);
  page.setDefaultTimeout(60_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await openWorkshop(page);

  // Open the shield and select its 波纹 sub-layer
  await openDesign(page, "shield", "测试护盾");
  await page.locator(".timeline-subrow").filter({ hasText: "波纹" }).locator(".sub-layer-name").click();
  await page.getByRole("slider", { name: "时间游标" }).fill("24");

  // Open Frame Notes Drawer and create a per-frame annotation at F024
  await page.getByRole("button", { name: "逐帧批注留言" }).click();
  const drawer = page.getByRole("region", { name: "逐帧 AI 审片与批注面板" });
  await expect(drawer).toBeVisible();
  await drawer.getByLabel("逐帧修改留言").fill("第 24 帧把地表霜纹换成哥特血纹法阵并压低冰锥");
  await drawer.getByRole("button", { name: "添加帧批注" }).click();

  await expect(drawer.getByText("第 24 帧把地表霜纹换成哥特血纹法阵并压低冰锥")).toBeVisible({ timeout: 10_000 });
  await expect(page.getByRole("button", { name: "定位到第 24 帧批注" }).first()).toBeVisible();

  // Simulate an external MCP Agent claiming the note via live backend API:
  // 1) Read open notes from /__studio/api/notes
  const noteInfo = await page.evaluate(async () => {
    const res = await fetch("/__studio/api/notes?status=open", {
      headers: { "X-Studio-Client": "workspace" },
    });
    const data = await res.json();
    const notes = data.notes || [];
    return notes[notes.length - 1] || null;
  });
  expect(noteInfo).toBeTruthy();
  expect(noteInfo.frame).toBe(24);
  expect(noteInfo.layerId).toBe("form0");

  // 2) Dispatch live AI progress + a live viewport.capture command through /commands
  const captureResult = await page.evaluate(async (note: { id: string; itemId: string | null; frame: number; layerId: string | null }) => {
    const headers = { "Content-Type": "application/json", "X-Studio-Client": "workspace" };
    await fetch(`/__studio/api/notes/${note.id}/progress`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        status: "in_progress",
        progress: "正在截取第 24 帧画面并重绘地表贴图…",
        stepMessage: "AI 已定位到第 24 帧并开始修改地表投影",
      }),
    });
    await fetch("/__studio/api/commands", {
      method: "POST",
      headers,
      body: JSON.stringify({
        id: "cmd-live-" + Date.now(),
        command: {
          type: "ai.live.status",
          active: true,
          noteId: note.id,
          frame: note.frame,
          itemId: note.itemId,
          layerId: note.layerId,
          step: "正在重绘哥特血纹地表贴图",
          currentStep: 2,
          totalSteps: 3,
        },
      }),
    });
    const capId = "cmd-cap-" + Date.now();
    await fetch("/__studio/api/commands", {
      method: "POST",
      headers,
      body: JSON.stringify({
        id: capId,
        command: {
          type: "viewport.capture",
          frame: note.frame,
          itemId: note.itemId,
          layerId: note.layerId,
          maxWidth: 640,
        },
      }),
    });
    // Poll until the live UI receiver executes viewport.capture and acks with PNG dataUrl
    for (let i = 0; i < 40; i++) {
      await new Promise((r) => setTimeout(r, 150));
      const r = await fetch(`/__studio/api/commands/${capId}`, { headers: { "X-Studio-Client": "workspace" } });
      const job = await r.json();
      if (job.status === "succeeded" || job.status === "failed") return job.result;
    }
    return null;
  }, noteInfo);

  expect(captureResult?.ok).toBe(true);
  expect(String(captureResult?.data?.imageDataUrl || "")).toMatch(/^data:image\/png;base64,/);
  await expect(page.getByRole("status", { name: "AI 实时修改状态" })).toContainText("正在重绘哥特血纹地表贴图");

  // 3) Apply an actual edit so we have a distinct afterRevision, mark note resolved, and test 对比改前 / 采纳
  await page.getByRole("button", { name: "隐藏图层 波纹" }).click();
  await expect(page.getByRole("button", { name: "显示图层 波纹" })).toBeVisible();

  await page.evaluate(async (note: { id: string; beforeRevision: string | null }) => {
    const raw = JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft") || "{}");
    const afterRev = raw?.history?.head || null;
    const headers = { "Content-Type": "application/json", "X-Studio-Client": "workspace" };
    await fetch(`/__studio/api/notes/${note.id}/progress`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        status: "resolved",
        progress: "",
        stepMessage: "已生成并替换地表贴图，验收截图已保存",
        reply: "已完成第 24 帧哥特血纹地表替换，可点「对比改前」对照效果。",
        beforeRevision: note.beforeRevision,
        afterRevision: afterRev,
      }),
    });
    await fetch("/__studio/api/commands", {
      method: "POST",
      headers,
      body: JSON.stringify({
        id: "cmd-done-" + Date.now(),
        command: { type: "ai.live.status", active: false, step: "第 24 帧修改完成" },
      }),
    });
  }, noteInfo);

  const compareBtn = drawer.getByRole("button", { name: "对比第 24 帧改前效果" });
  await expect(compareBtn).toBeVisible({ timeout: 10_000 });
  await compareBtn.click();
  // Comparing stays in the workshop that owns the note (it once jumped to the director stage).
  await expect(page.getByRole("button", { name: "特效工坊", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(drawer.getByRole("button", { name: "查看第 24 帧改后效果" })).toBeVisible();
  await drawer.getByRole("button", { name: "采纳第 24 帧修改" }).click();
  await expect(drawer.getByText("已采纳")).toBeVisible();

  // Clean up test note so backend DB stays tidy
  await drawer.getByRole("button", { name: "删除第 24 帧批注" }).click();
});

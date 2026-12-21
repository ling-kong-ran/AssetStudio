// Run with node tests/check-ui-editor.mjs. No server, account or saved projects required.
import assert from "node:assert/strict";
import { existsSync, readdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { buildSync } from "esbuild";
import { chromium, expect } from "@playwright/test";

function cachedPlaywrightChromium() {
  const cacheDir = process.env.PLAYWRIGHT_BROWSERS_PATH || (
    process.platform === "win32"
      ? join(process.env.LOCALAPPDATA ?? "", "ms-playwright")
      : process.platform === "darwin"
        ? join(homedir(), "Library", "Caches", "ms-playwright")
        : join(homedir(), ".cache", "ms-playwright")
  );
  if (!cacheDir || !existsSync(cacheDir)) return [];
  const entries = readdirSync(cacheDir)
    .filter(name => /^chromium-\d+$/.test(name))
    .sort((a, b) => Number(b.split("-")[1]) - Number(a.split("-")[1]));
  const rel = process.platform === "win32"
    ? join("chrome-win", "chrome.exe")
    : process.platform === "darwin"
      ? join("chrome-mac", "Chromium.app", "Contents", "MacOS", "Chromium")
      : join("chrome-linux64", "chrome");
  return entries.map(name => join(cacheDir, name, rel));
}

test("editing survives delayed acknowledgements, split focus, failed saves and immediate export", async () => {
  const exe = [
    process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
    chromium.executablePath(),
    ...cachedPlaywrightChromium(),
    ...["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"].map(k =>
      join(process.env[k] ?? "", "Microsoft", "Edge", "Application", "msedge.exe")),
  ].find(p => p && existsSync(p));
  const { outputFiles } = buildSync({
    stdin: { resolveDir: process.cwd(), loader: "tsx", contents: `
      import { createRoot } from "react-dom/client";
      import Editor from "./src/UiVectorStudio";
      const root = createRoot(document.querySelector("#app"));
      let open = true;
      root.render(<Editor/>);
      document.querySelector("#toggle").onclick = () => {
        open = !open;
        root.render(open ? <Editor/> : null);
      };
    ` },
    write: false, bundle: true, jsx: "automatic", outdir: "bundle", platform: "browser",
  });
  const browser = await chromium.launch({ headless: true, executablePath: exe });
  try {
    const page = await browser.newPage({ viewport: {width:1450,height:800} });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    const doc = {
      projectId: "ui_test", name: "编辑测试", themeId: "one", tokens: {},
      artboards: ["甲", "乙"].map((name,i) => ({
        id: "ab"+i, name, x: i*340, y: 0, width: 320, height: 180,
        root: { type: "frame", id:"root"+i, width:320,height:180,
          children: [{type:"text",id:"title"+i,name:"标题"+i,text:name}] },
      })),
    };
    let writes = 0, active = 0, peak = 0, exported, failOnce = false, loseReply = false;
    let activeProject = doc;
    let release;
    const blocked = new Promise(resolve => {release = resolve;});
    await page.route("**/*", async route => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/") return route.fulfill({ contentType:"text/html",body:`
        <meta charset="utf-8"><style>body{margin:0;background:#111;color:#fff;font:14px sans-serif;display:flex}
        *{box-sizing:border-box}#app{width:calc(100vw - 120px);height:100vh}</style>
        <div id="app"></div><button id="scene">场景</button><button id="toggle">切换</button>` });
      if (path.endsWith("/ui/state")) return route.fulfill({json:{document:activeProject,projects:[],templates:[],icons:{},themes:[]}});
      if (path.endsWith("/ui/mutate")) {
        const body = route.request().postDataJSON();
        assert.equal(body.projectId,"ui_test");
        ++writes;
        peak = Math.max(peak, ++active);
        if (writes === 1) await blocked;
        --active;
        if (failOnce) {
          failOnce = false;
          return route.fulfill({status:503,json:{detail:"测试保存失败"}});
        }
        for (const op of body.operations) {
          if (op.op === "update_artboard") {
            doc.artboards.find(ab => ab.id === op.artboardId).width = op.width;
          } else {
            assert.equal(op.op,"update_node");
            Object.assign(doc.artboards[0].root.children[0],op.patch);
          }
        }
        if (loseReply) {
          loseReply = false;
          return route.fulfill({status:503,json:{detail:"确认响应丢失"}});
        }
        return route.fulfill({json:{document:doc,canUndo:true}});
      }
      if (path.endsWith("/ui/export")) {
        exported = doc.artboards[0].root.children[0].text;
        return route.fulfill({json:{filename:"test.svg",format:"svg",content:exported,bytes:20}});
      }
      return route.abort();
    });
    await page.goto("http://127.0.0.1:5291/");
    for (const o of outputFiles) {
      if (o.path.endsWith(".css")) await page.addStyleTag({content:o.text});
      if (o.path.endsWith(".js")) await page.addScriptTag({content:o.text});
    }
    await page.locator(".uiv-layer-row").filter({hasText:"标题0"}).click();
    const field = page.getByLabel("文字内容");
    await field.fill("first");
    await expect.poll(() => writes).toBe(1);
    await field.pressSequentially("ABC0123456789");
    await field.press("End");
    await page.keyboard.insertText("中文测试");
    const expected = "firstABC0123456789中文测试";
    await expect(field).toHaveValue(expected);
    release();
    await expect.poll(() => doc.artboards[0].root.children[0].text).toBe(expected);
    await expect(field).toHaveValue(expected);
    assert.equal(writes,2);
    assert.equal(peak,1);
    await page.locator("#scene").click();
    await page.keyboard.press("Delete");
    await expect(field).toHaveValue(expected);
    assert.equal(writes,2);
    const remount = async () => {
      await page.locator("#toggle").click();
      await expect(page.locator(".uiv-root")).toHaveCount(0);
      await page.locator("#toggle").click();
      await page.locator(".uiv-layer-row").filter({hasText:"标题0"}).click();
    };
    const retry = page.getByText("保存失败 · 重试");
    failOnce = true;
    await field.fill("保留草稿");
    await expect(retry).toBeVisible();
    activeProject = {...doc, projectId:"other_project"};
    await remount();
    await expect(field).toHaveValue(expected);
    await expect(retry).toHaveCount(0);
    activeProject = doc;
    await remount();
    await expect(field).toHaveValue("保留草稿");
    await expect(retry).toBeVisible();
    assert.equal(writes,3);
    await retry.click();
    await expect.poll(() => doc.artboards[0].root.children[0].text).toBe("保留草稿");
    await remount();
    await expect(field).toHaveValue("保留草稿");
    await expect(retry).toHaveCount(0);
    assert.equal(writes,4);
    loseReply = true;
    await field.fill("后端已保存");
    await expect(retry).toBeVisible();
    await remount();
    await expect(field).toHaveValue("后端已保存");
    await expect(retry).toHaveCount(0);
    assert.equal(writes,5);
    loseReply = true;
    await field.fill("已保存后直接重试");
    await retry.click();
    await expect(page.locator(".uiv-save")).toHaveText("已保存");
    assert.equal(writes,6);
    failOnce = true;
    await field.fill("尚未保存");
    await expect(retry).toBeVisible();
    await field.fill("补写后立即失焦");
    await page.locator("#scene").click();
    await expect.poll(() => doc.artboards[0].root.children[0].text).toBe("补写后立即失焦");
    assert.equal(writes,8);
    await field.fill("导出前修改");
    await page.getByRole("button",{name:"导出",exact:true}).click();
    await page.getByRole("menuitem",{name:"SVG"}).click();
    await expect(page.locator(".uiv-export-pre")).toHaveText("导出前修改");
    assert.equal(exported,"导出前修改");
    await page.keyboard.press("Escape");
    await page.setViewportSize({width:820,height:670});
    await page.getByTitle("属性面板",{exact:true}).click();
    await expect(field).toBeVisible();
    await page.getByRole("button",{name:"关闭属性面板"}).click();
    await expect(field).not.toBeVisible();
    await page.locator(".uiv-ab-frame").first().dblclick();
    await page.getByTitle("下一张画板",{exact:true}).click();
    await page.getByTitle("属性面板",{exact:true}).click();
    await expect(page.getByLabel("画板标题")).toHaveValue("乙");
    const width = page.getByLabel("宽 (px)");
    await width.fill("");
    await width.pressSequentially("1280");
    await width.press("Enter");
    await expect(width).toHaveValue("1280");
    await expect.poll(() => doc.artboards[1].width).toBe(1280);
    if (process.env.STUDIO_UI_PROOF) await page.screenshot({path:process.env.STUDIO_UI_PROOF});
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
});

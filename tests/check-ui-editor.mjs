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
    const words = (most) => ({type:"string",most});
    const px = {type:"integer",min:16,max:8192,unit:"px"};
    const format = {
      version: 2, document: {}, component: {}, closed: {}, states: {}, state: {}, part: {}, gradient: {}, icons: {}, faces: {}, roles: {},
      textStyle: {size:{type:"number",min:1,max:999,unit:"px"},weight:px},
      artboard: {name:words(120),width:px,height:px},
      common: {name:{...words(120),optional:true},width:{type:"size",min:0,max:8192,unit:"px"},height:{type:"size",min:0,max:8192,unit:"px"}},
      types: {box:{layout:{type:"choice",options:["stack","column"],optional:true}},text:{text:words(4000),style:{type:"style"}}},
    };
    const doc = {
      version: 2, projectId: "ui_test", name: "编辑测试", gameTag: "", revision: 1, updatedAt: 0,
      colors: {}, numbers: {}, fonts: {}, textStyles: {plain:{size:16,weight:400}}, texts: {}, components: [],
      artboards: ["甲", "乙"].map((name,i) => ({
        id: "ab"+i, name, x: i*340, y: 0, width: 320, height: 180,
        root: { type: "box", id:"root", width:"fill",height:"fill",layout:"column",ink:"#FFFFFF",
          children: [{type:"text",id:"title",name:"标题"+i,width:"hug",height:"hug",text:name,style:"plain"}] },
      })),
    };
    let writes = 0, active = 0, peak = 0, exported, failOnce = false, loseReply = false, refused;
    const sent = [], placed = [];
    let activeProject = doc;
    let release;
    const blocked = new Promise(resolve => {release = resolve;});
    let answer;
    const answered = new Promise(resolve => {answer = resolve;});
    await page.route("**/*", async route => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/") return route.fulfill({ contentType:"text/html",body:`
        <meta charset="utf-8"><style>body{margin:0;background:#111;color:#fff;font:14px sans-serif;display:flex}
        *{box-sizing:border-box}#app{width:calc(100vw - 120px);height:100vh}</style>
        <div id="app"></div><button id="scene">场景</button><button id="toggle">切换</button>` });
      if (path.endsWith("/ui/state")) await answered;
      if (path.endsWith("/ui/state")) return route.fulfill({json:{document:activeProject,projects:[],examples:[],total:1}});
      if (path.endsWith("/ui/format")) return route.fulfill({json:format});
      if (path.endsWith("/production/vfx/format")) return route.fulfill({json:{compiled:{}}});
      if (path.endsWith("/ui/operations")) {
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
        if (body.operations.some(op => refused?.(op)))
          return route.fulfill({status:422,json:{detail:"不符合格式",code:"UI_FORMAT"}});
        for (const op of body.operations) {
          assert.equal(op.op,"set");
          const board = doc.artboards.find(ab => ab.id === op.artboardId);
          if (op.on === "node") assert.equal(op.id,"title");
          Object.assign(op.on === "artboard" ? board : board.root.children[0],op.fields);
        }
        if (loseReply) {
          loseReply = false;
          return route.fulfill({status:503,json:{detail:"确认响应丢失"}});
        }
        return route.fulfill({json:{document:doc,canUndo:true}});
      }
      if (path.includes("/ui/send/") || (path.endsWith("/ui/export") && route.request().postDataJSON().format !== "svg")) {
        sent.push([path.split("/").pop(),route.request().postDataJSON(),doc.artboards[0].root.children[0].text]);
        if (sent.length === 1) return route.fulfill({status:409,json:{detail:"工程里的文件改过了",code:"FILES_CHANGED"}});
        return route.fulfill({json:{path:"/games/one/ui",reused:false,updated:false,notes:["滚动：不一样 (list)"],filename:"ui.zip",mime:"application/zip",contentBase64:"UEs="}});
      }
      if (path.includes("/production/placed/")) {
        placed.push(new URL(route.request().url()).searchParams.get("ident"));
        return route.fulfill({json:{delivered:false,updatable:[{ident:"older",name:"旧界面",path:"/games/one/old"}],unreadable:[]}});
      }
      if (path.endsWith("/ui/export")) {
        exported = doc.artboards[0].root.children[0].text;
        return route.fulfill({json:{filename:"test.svg",format:"svg",mime:"image/svg+xml",path:"/exports/test.svg",notes:[],
          contentBase64:Buffer.from(exported).toString("base64"),bytes:20}});
      }
      return route.abort();
    });
    await page.addInitScript(() => { window.assetStudio = {chooseProject: async (engine) => "/games/" + engine}; });
    await page.goto("http://127.0.0.1:5291/");
    for (const o of outputFiles) {
      if (o.path.endsWith(".css")) await page.addStyleTag({content:o.text});
      if (o.path.endsWith(".js")) await page.addScriptTag({content:o.text});
    }
    // Before it is known which document is open, a request would put its screens into a new one.
    const box = page.getByRole("textbox",{name:"UI 矢量 AI 指令栏",exact:true});
    await expect(box).toBeDisabled();
    answer();
    await expect(box).toBeEnabled();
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
    // What the format refuses is given up and said; other fields changed with it are saved.
    refused = op => op.fields.text === "太长";
    await field.fill("太长");
    await page.locator(".uiv-insp").getByLabel("名称",{exact:true}).fill("新名");
    await expect.poll(() => doc.artboards[0].root.children[0].name).toBe("新名");
    await expect(field).toHaveValue("补写后立即失焦");
    const why = page.locator("[data-field='text.text']").getByRole("alert");
    await expect(why).toHaveText("不符合格式");
    await expect(retry).toHaveCount(0);
    // It stays while another field is changed, also when the refusal was there first, and goes with the next change of this one.
    await page.locator(".uiv-insp").getByLabel("名称",{exact:true}).fill("又一个名");
    await expect.poll(() => doc.artboards[0].root.children[0].name).toBe("又一个名");
    await expect(why).toHaveText("不符合格式");
    refused = undefined;
    await field.fill("放得下");
    await expect(why).toHaveCount(0);
    await field.fill("导出前修改");
    await page.getByRole("button",{name:"导出",exact:true}).click();
    await page.getByRole("menuitem",{name:"SVG"}).click();
    await expect(page.locator(".uiv-export-pre")).toHaveText("导出前修改");
    assert.equal(exported,"导出前修改");
    await page.keyboard.press("Escape");
    // Into an engine goes what is saved, as a package or into the project that was chosen. A refusal and what differs are shown.
    await field.fill("交付前修改");
    await page.locator(".uiv-insp").getByRole("button",{name:"交付",exact:true}).last().click();
    const deliver = page.getByRole("dialog",{name:/^交付到/});
    await expect(deliver.getByRole("button",{name:"发送到工程"})).toBeDisabled();
    await deliver.getByRole("button",{name:/^选择 .* 工程目录$/}).click();
    await deliver.getByLabel(/的方式$/).selectOption({label:"更新 旧界面"});
    await deliver.getByRole("button",{name:"发送到工程"}).click();
    await expect(deliver.getByRole("alert")).toHaveText("工程里的文件改过了");
    await deliver.getByLabel("交付的内容").selectOption({label:"当前画板：甲"});
    await deliver.getByLabel(/的方式$/).selectOption({label:"作为新界面加入"});
    await deliver.getByRole("button",{name:"发送到工程"}).click();
    await expect(deliver.getByRole("status")).toContainText("滚动：不一样 (list)");
    const saved = page.waitForEvent("download");
    await deliver.getByRole("button",{name:"下载资源包"}).click();
    assert.equal((await saved).suggestedFilename(),"ui.zip");
    const engine = sent[0][0], whole = {projectId:"ui_test"}, one = {...whole,artboardId:"ab0"}, projectPath = "/games/"+engine;
    assert.deepEqual(sent,[
      [engine,{...whole,projectPath,replaces:"older"},"交付前修改"],
      [engine,{...one,projectPath},"交付前修改"],
      ["export",{...one,format:engine},"交付前修改"],
    ]);
    assert.deepEqual([...new Set(placed)],["ui_test","ui_test/ab0"]);
    await page.keyboard.press("Escape");
    await expect(deliver).toHaveCount(0);
    await page.setViewportSize({width:820,height:670});
    await page.getByTitle("属性面板",{exact:true}).click();
    await expect(field).toBeVisible();
    await page.getByRole("button",{name:"关闭属性面板"}).click();
    await expect(field).not.toBeVisible();
    await page.locator(".uiv-ab-frame").first().dblclick();
    await page.getByTitle("下一张画板",{exact:true}).click();
    await page.getByTitle("属性面板",{exact:true}).click();
    const panel = page.locator(".uiv-insp");
    await expect(panel.getByLabel("画板标题")).toHaveValue("乙");
    const width = panel.getByLabel("宽度",{exact:true});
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

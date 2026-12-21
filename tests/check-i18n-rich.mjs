// node --import ./tests/ts-resolve.mjs --test tests/check-i18n-rich.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { tRich } from "../src/i18n.ts";

const html = (nodes) => renderToStaticMarkup(createElement("span", null, ...nodes));
const b = (text) => createElement("b", null, text);
const code = (text) => createElement("code", null, text);

test("tags become the caller's elements and placeholders are filled inside and outside them", () => {
  assert.equal(
    html(tRich("检测到附近角色「<b>{actor}</b>」，一键挂载「{item}」？", { actor: "骑士", item: "火把", b })),
    "<span>检测到附近角色「<b>骑士</b>」，一键挂载「火把」？</span>",
  );
  assert.equal(
    html(tRich("• <code>{undo}</code> / <code>{redo}</code> 撤销与重做", { undo: "Ctrl+Z", redo: "Ctrl+Y", code })),
    "<span>• <code>Ctrl+Z</code> / <code>Ctrl+Y</code> 撤销与重做</span>",
  );
});

test("markup inside a value stays text", () => {
  assert.equal(
    html(tRich("已挂载至<b>{name}</b>", { name: "<b>x</b><i>y</i>", b })),
    "<span>已挂载至<b>&lt;b&gt;x&lt;/b&gt;&lt;i&gt;y&lt;/i&gt;</b></span>",
  );
});

test("a tag without a function is shown as written", () => {
  assert.equal(html(tRich("按 <kbd>{key}</kbd> 返回", { key: "Esc" })), "<span>按 &lt;kbd&gt;Esc&lt;/kbd&gt; 返回</span>");
});

test("numbers are formatted and the count still selects the text", () => {
  assert.equal(html(tRich("共 <b>{n}</b> 个", { n: 12345, b })), "<span>共 <b>12,345</b> 个</span>");
});

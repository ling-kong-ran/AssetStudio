import { expect, test } from "@playwright/test";
import * as library from "../src/library";
import { emptyGraph, evaluateParam, integratedRate, normalizeGraph, type VfxGraph } from "../src/vfx";
import { design } from "./fixtures/vfxDesigns";

// A preset is its layered design, and finished presets are cloud presets: these tests edit synthetic designs.
const preset = (id: string): VfxGraph => design(id === "sparks" ? "strike" : "campfire");

test("成品预设是云端预设，客户端不打包任何设计；分层设计通过严格校验", () => {
  expect("assets" in library).toBe(false);
  for (const name of ["campfire", "shield", "strike", "rain"] as const) {
    const graph = design(name);
    expect(graph.design).toBeTruthy();
    expect(normalizeGraph(graph)).toEqual(graph);
  }
});

test("变速与旋转曲线按时间积分，减速到零后保持位置，跳帧可复现", () => {
  const node = preset("rune").layers[0].nodes[0];
  node.keys.speed = [{ frame: 0, value: 2 }, { frame: 30, value: 0 }];
  node.keys.spin = [{ frame: 0, value: -2 }, { frame: 30, value: 2 }];
  expect(integratedRate(node, "speed", 15)).toBeCloseTo(0.75);
  expect(integratedRate(node, "speed", 30)).toBeCloseTo(1);
  expect(integratedRate(node, "speed", 90)).toBeCloseTo(1);
  expect(integratedRate(node, "spin", 30)).toBeCloseTo(0);
  expect(integratedRate(node, "spin", 15)).toBeCloseTo(-0.5);
});

test("特效关键帧在本地时间插值，修改副本不影响预设", () => {
  const graph = preset("rune");
  const node = graph.layers[0].nodes[0];
  node.keys.count = [
    { frame: 2, value: 12 },
    { frame: 6, value: 20 },
  ];
  expect(evaluateParam(node, "count", 4)).toBe(16);
  graph.layers[0].visible = false;
  expect(preset("rune").layers[0].visible).toBe(true);
  expect(preset("rune").layers[0].nodes[0].keys.count).toBeUndefined();
});

test("导入曲线约束帧范围并合并重复帧；不是分层设计的图变成空图", () => {
  const graph = preset("sparks");
  graph.layers[0].nodes[0].keys.count = [
    { frame: 15, value: 2 },
    { frame: 0, value: -3 },
    { frame: 15, value: 6 },
    { frame: 180, value: 500 },
  ];
  expect(normalizeGraph(graph).layers[0].nodes[0].keys.count).toEqual([
    { frame: 0, value: 0 },
    { frame: 15, value: 6 },
  ]);
  const { design: _design, ...layersOnly } = graph;
  expect(normalizeGraph(layersOnly)).toEqual(emptyGraph());
  expect(normalizeGraph({ version: 1, layers: [{ id: "surface", nodes: [] }] })).toEqual(emptyGraph());
});

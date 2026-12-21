import * as T from "three";
import { createDesignView } from "./vfxDesign";
import { evaluateParam, type VfxGraph } from "./vfx";
import { vertical } from "./vfxMotion";
import { formatList, t } from "./i18n";
import { createLinearOutput } from "./postProcess";

const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
export async function sampleReady(
  view: ReturnType<typeof createDesignView>,
  graph: VfxGraph,
  frame: number,
  color: string,
  intensity: number,
) {
  const deadline = performance.now() + 15000;
  for (;;) {
    view.render(graph, frame, color, intensity);
    const state = view.group.userData;
    if (state.spatialError || performance.now() > deadline)
      throw new Error(t("空间素材未就绪。请检查本地资源，或关闭空间效果。"));
    if (!state.loading) break;
    await wait(16);
  }
  view.group.scale.setScalar(1);
}

export async function inspectSpatial(
  graph: VfxGraph,
  color: string,
  intensity: number,
) {
  const size = 160;
  const renderer = new T.WebGLRenderer({
    alpha: true,
    antialias: true,
    preserveDrawingBuffer: true,
  });
  renderer.setSize(size, size, false);
  renderer.setClearColor(0, 0);
  const output = createLinearOutput(renderer, { alpha: true });
  output.setSize(size, size, 1);
  let failed = false;
  renderer.debug.onShaderError = () => {
    failed = true;
  };
  const view = createDesignView(),
    scene = new T.Scene(),
    cam = new T.PerspectiveCamera(40, 1, 0.02, 60);
  scene.add(view.group);
  const d = graph.design!,
    end = d.frames - 1;
  const frames = new Set(
    Array.from({ length: 9 }, (_, i) => Math.round((end * i) / 8)),
  );
  if (d.event)
    for (const delay of [0, 2, 6]) frames.add(Math.min(end, d.event + delay));
  const names = [t("正面"), t("侧面"), t("俯视")];
  const angles = [
    [0, 0.24],
    [1.41, 0.27],
    [0, 1.46],
  ];
  const height = graph.layers.some((l) => l.visible && l.motion === "updraft")
    ? 0.91
    : 0.68;
  const strip = document.createElement("canvas");
  strip.width = size * 3;
  strip.height = size;
  const ctx = strip.getContext("2d")!;
  const gl = renderer.getContext(),
    pixels = new Uint8Array(size * size * 4);
  const clipped = new Set<string>(),
    areas = [0, 0, 0];
  let best = -1,
    frame = 0,
    calls = 0;
  try {
    for (const f of [...frames].sort((a, b) => a - b)) {
      await sampleReady(view, graph, f, color, intensity);
      let area = 0;
      for (const [i, [a, e]] of angles.entries()) {
        cam.position.set(
          3.8 * Math.cos(e) * Math.sin(a),
          height + 3.8 * Math.sin(e),
          3.8 * Math.cos(e) * Math.cos(a),
        );
        cam.lookAt(0, height, 0);
        output.render(scene, cam);
        if (failed || gl.isContextLost())
          throw new Error(t("WebGL 空间材质绘制失败"));
        calls = Math.max(calls, renderer.info.render.calls);
        gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        let seen = 0,
          border = 0;
        for (let k = 0; k < size * size; k++) {
          const j = k * 4;
          if (
            Math.max(pixels[j], pixels[j + 1], pixels[j + 2], pixels[j + 3]) <
            12
          )
            continue;
          seen++;
          if (
            k < size ||
            k >= size * (size - 1) ||
            k % size === 0 ||
            k % size === size - 1
          )
            border++;
        }
        areas[i] = Math.max(areas[i], seen);
        if (border >= 3) clipped.add(names[i]);
        if (i === 0) area = seen;
        if (area > best) {
          ctx.fillStyle = "#081421";
          ctx.fillRect(i * size, 0, size, size);
          ctx.drawImage(renderer.domElement, i * size, 0);
        }
      }
      if (area > best) {
        best = area;
        frame = f;
      }
      await wait(0);
    }
    const empty = names.filter((_, i) => !areas[i]);
    return {
      text: [
        t("WebGL 实测 {n} 帧，3 个视角", { n: frames.size }),
        t("最多 {n} 次绘制", { n: calls }),
        empty.length ? t("未看到效果 {views}", { views: formatList(empty), n: empty.length }) : "",
        clipped.size ? t("边缘可能裁切 {views}", { views: formatList([...clipped]), n: clipped.size }) : "",
      ]
        .filter(Boolean)
        .join(" · "),
      image: strip.toDataURL("image/png"),
      frame,
    };
  } finally {
    view.dispose();
    output.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
  }
}

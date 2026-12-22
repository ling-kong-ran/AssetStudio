import { useEffect, useRef, useState } from "react";
import { formatFixed, formatList, t, tc, useT } from "./i18n";
import { Download } from "lucide-react";
import type { GeneratedVfxSpec } from "./AssetLibrary";
import type { SceneItem } from "./types";
import { apiBytes, apiJson, post } from "./coreApi";
import { hasVolume } from "./vfxDesign";
import { volumeNotices } from "./vfxVolume";
import { inspectSpatial } from "./vfxSpatialBake";
import { vertical } from "./vfxMotion";
import { LicenceNoticeLine } from "./LicenceNoticeLine";
import { PaidExportNotice, type PaidExportPreflight } from "./PaidExportNotice";
import {
  bakeItem,
  formChoices,
  formShapeName,
  validFormBudget,
  removeVfxLayer,
  type VfxGraph,
  type VfxLayer,
  type VfxLock,
} from "./vfx";
import "./vfxComposer.css";

export function saveVfxSource(item: SceneItem, graph: VfxGraph) {
  const json = JSON.stringify(
    {
      name: item.name,
      kind: item.kind,
      color: item.color,
      graph,
      category: item.category,
    },
    null,
    2,
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  a.download = "source.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 15000);
}

export async function downloadVfxPackage(
  item: SceneItem,
  graph: VfxGraph,
  engine: string,
  expectedCredits?: number,
) {
  // Every layer reaches the engines in 3D: art as meshes, ambient particles as sprites.
  const bytes = await apiBytes(
    "/production/vfx/native/" + engine,
    post({
      name: item.name,
      items: [bakeItem({ ...item, vfx: graph })],
      ...(typeof expectedCredits === "number" ? { expectedCredits } : {}),
    }),
  );
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([bytes], { type: "application/zip" }),
  );
  link.download = "AssetStudio-" + engine + "-" + item.id + ".zip";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 15000);
}

export function DesignEditor({
  item,
  graph,
  apply,
}: {
  item: SceneItem;
  graph: VfxGraph;
  apply: (g: VfxGraph) => void;
}) {
  const t = useT();
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [engine, setEngine] = useState("godot");
  const [exportPreflight, setExportPreflight] = useState<PaidExportPreflight | null>(null);
  const [exportPreflightTick, setExportPreflightTick] = useState(0);
  const latest = useRef(graph);
  latest.current = graph;
  const d = graph.design!;
  const locks = d.locks ?? [];
  const hasSpatialPasses = graph.layers.some((l) => Boolean(l.solid || l.volume || l.art || l.atmosphere));
  const [report, setReport] = useState("");
  const [inspection, setInspection] =
    useState<Awaited<ReturnType<typeof inspectSpatial>>>();
  useEffect(() => {
    setReport("");
    setInspection(undefined);
  }, [graph, item.color, item.intensity]);
  // Volumes this design names that the account cannot load now: the basic volume is drawn instead.
  const [missing, setMissing] = useState<string[]>([]);
  useEffect(() => {
    if (!hasVolume(graph)) {
      setMissing((was) => (was.length ? [] : was));
      return;
    }
    let current = true;
    const look = () =>
      void volumeNotices(graph)
        .then((lines) => {
          if (current) setMissing((was) => (was.join() === lines.join() ? was : lines));
        })
        .catch((err) => {
          if (!current) return;
          const msg = err instanceof Error ? err.message : String(err);
          setMissing((was) => (was.length === 1 && was[0] === msg ? was : [msg]));
        });
    look();
    const timer = setInterval(look, 6000);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [graph]);
  function resize(frames: number) {
    const next = structuredClone(graph);
    const design = next.design!;
    design.frames = frames;
    if (design.event !== undefined)
      design.event = Math.min(design.event, frames - 1);
    for (const layer of next.layers) {
      if (layer.locked) continue;
      for (const node of layer.nodes)
        for (const [param, curve] of Object.entries(node.keys)) {
          const points = new Map<number, number>();
          for (const key of curve)
            points.set(
              Math.min(179, Math.round((key.frame * frames) / d.frames)),
              key.value,
            );
          node.keys[param] = Array.from(points, ([frame, value]) => ({
            frame,
            value,
          }));
        }
    }
    apply(next);
  }
  async function review() {
    setBusy(true);
    setNotice("");
    setInspection(undefined);
    try {
      const r = await apiJson<NonNullable<GeneratedVfxSpec["checks"]>[number]>(
        "/production/vfx/review",
        post({ graph }),
      );
      const actual =
        d.spatial && d.surface === "flow"
          ? await inspectSpatial(graph, item.color, item.intensity)
          : undefined;
      if (JSON.stringify(graph) !== JSON.stringify(latest.current)) return;
      setInspection(actual);
      const names = (ids: string[]) =>
        formatList(ids.map((id) => tc(graph.layers.find((l) => l.id === id)?.name)));
      const edge = r.components.filter((l) => l.clips).map((l) => l.id);
      setReport(
        [
          actual
            ? t("源图层采样 · {layers} 层，最多 {instances} 实例", { layers: r.layers, instances: r.instances })
            : t("{layers} 层，最多 {instances} 实例", { layers: r.layers, instances: r.instances }),
          r.changes ? t("有动态变化") : t("采样未见变化"),
          r.missing.length ? t("采样未见 {views}", { views: names(r.missing), n: r.missing.length }) : "",
          edge.length ? t("接近取景边界 {views}", { views: names(edge), n: edge.length }) : "",
        ]
          .filter(Boolean)
          .join(" · "),
      );
    } catch (e) {
      setNotice(e instanceof Error ? e.message : t("检查失败"));
    } finally {
      setBusy(false);
    }
  }
  function addLayer() {
    const id = "form" + graph.layers.length;
    const next = {
      ...graph,
      layers: [
        ...graph.layers,
        {
          id,
          shape: "star",
          layout: "center",
          motion: "pulse",
          order: "all",
          tone: "base",
          visible: true,
          name: t("星尘"),
          nodes: [
            {
              id,
              kind: "form",
              name: t("星尘"),
              keys: {},
              params: { count: 1, speed: 1, spin: 0, size: 0.2, opacity: 1 },
            },
          ],
        },
      ],
    };
    if (!validFormBudget(next)) setNotice(t("同时显示的实例已达到 192 个"));
    else apply(next);
  }
  async function exportPackage() {
    setBusy(true);
    setNotice("");
    try {
      await downloadVfxPackage(
        item,
        graph,
        engine,
        exportPreflight?.willCostCredits && exportPreflight.cost > 0 ? exportPreflight.cost : undefined,
      );
      setExportPreflightTick((n) => n + 1);
      setNotice(t("已生成资源包，安装方法见包内 README。"));
    } catch (e) {
      setNotice(e instanceof Error ? e.message : t("操作失败，请重试。"));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="form-adjust">
      <div>
        <label>
          {t("半径（米）")}
          <input
            type="number"
            disabled={locks.includes("radius")}
            key={d.radius}
            defaultValue={d.radius}
            min=".1"
            max="50"
            step=".1"
            onBlur={(e) => {
              const radius = e.target.valueAsNumber;
              if (radius >= 0.1 && radius <= 50 && radius !== d.radius)
                apply({ ...graph, design: { ...d, radius } });
              else e.target.value = String(d.radius);
            }}
          />
        </label>
        <label>
          {t("持续帧数")}
          <input
            type="number"
            disabled={locks.includes("frames")}
            key={d.frames}
            defaultValue={d.frames}
            min="6"
            max="179"
            onBlur={(e) => {
              const frames = e.target.valueAsNumber;
              if (
                Number.isInteger(frames) &&
                frames >= 6 &&
                frames <= 179 &&
                frames !== d.frames &&
                !(locks.includes("event") && frames <= (d.event ?? 0))
              )
                resize(frames);
              else e.target.value = String(d.frames);
            }}
          />
        </label>
      </div>
      <label>
        <input
          type="checkbox"
          disabled={locks.includes("loop")}
          checked={d.loop}
          onChange={(e) =>
            apply({ ...graph, design: { ...d, loop: e.target.checked } })
          }
        />{" "}
        {t("循环播放")}
      </label>
      {d.event !== undefined && (
        <label>
          {t("生效帧 · {frame} F", { frame: String(d.event) })}
          <input
            type="range"
            min={1}
            max={d.frames - 1}
            value={d.event}
            disabled={locks.includes("event")}
            onChange={(e) =>
              apply({ ...graph, design: { ...d, event: +e.target.value } })
            }
          />
        </label>
      )}
      <label>
        {t("材质")}
        <select
          aria-label={t("特效材质")}
          value={d.surface ?? "classic"}
          disabled={locks.includes("style") || hasSpatialPasses}
          onChange={(e) =>
            apply({
              ...graph,
              design: {
                ...d,
                surface: e.target.value === "flow" ? "flow" : "classic",
              },
            })
          }
        >
          <option value="flow">{t("动态材质与淡入淡出")}</option>
          <option value="classic">{t("经典贴图与缩放")}</option>
        </select>
      </label>
      <label>
        <input
          type="checkbox"
          aria-label={t("空间效果与场景交互")}
          checked={!!d.spatial && d.surface === "flow"}
          disabled={locks.includes("style") || d.surface !== "flow" || hasSpatialPasses}
          onChange={(e) =>
            apply({ ...graph, design: { ...d, spatial: e.target.checked } })
          }
        />
        {t("空间效果与场景交互")}
      </label>
      <details className="vfx-constraints">
        <summary>{locks.length ? t("锁定参数 · {count}", { count: locks.length }) : t("锁定参数")}</summary>
        {(["radius", "frames", "loop", "event", "style"] as VfxLock[])
          .filter((k) => k !== "event" || d.event !== undefined)
          .map((k) => (
            <label key={k}>
              <input
                type="checkbox"
                checked={locks.includes(k)}
                onChange={(e) =>
                  apply({
                    ...graph,
                    design: {
                      ...d,
                      locks: e.target.checked
                        ? [...locks, k]
                        : locks.filter((l) => l !== k),
                    },
                  })
                }
              />
              {
                {
                  radius: t("半径"),
                  frames: t("时长"),
                  loop: t("循环"),
                  event: t("生效帧"),
                  style: t("配色与材质"),
                }[k]
              }
            </label>
          ))}
      </details>
      {graph.layers.some((l) => l.motion === "fall") && (
        <details className="vfx-constraints">
          <summary>{d.roof ? t("屋顶遮挡 · 开") : t("屋顶遮挡 · 关")}</summary>
          <label>
            <input
              type="checkbox"
              checked={!!d.roof}
              onChange={(e) => {
                const design = { ...d };
                if (e.target.checked)
                  design.roof = { width: 0.45, depth: 0.42, height: 0.65 };
                else delete design.roof;
                apply({ ...graph, design });
              }}
            />
            {t("模拟中心屋顶")}
          </label>
          {d.roof &&
            (["width", "depth", "height"] as const).map((key) => (
              <label key={key}>
                {{ width: t("半宽"), depth: t("半深"), height: t("高度") }[key]}{" "}
                {t("{value} 米", { value: formatFixed(d.roof![key] * d.radius, 2) })}
                <input
                  type="range"
                  min={0.01}
                  max={key === "height" ? 1.6 : 1}
                  step={0.01}
                  value={d.roof![key]}
                  onChange={(e) =>
                    apply({
                      ...graph,
                      design: {
                        ...d,
                        roof: { ...d.roof!, [key]: +e.target.value },
                      },
                    })
                  }
                />
              </label>
            ))}
        </details>
      )}
      <div>
        <button disabled={graph.layers.length >= 10} onClick={addLayer}>
          {t("添加图层")}
        </button>
        <button disabled={busy} onClick={review}>
          {t("检查画面")}
        </button>
        <button onClick={() => saveVfxSource(item, graph)}>{t("存源文件")}</button>
      </div>
      {report && <small role="status">{report}</small>}
      {inspection && (
        <>
          <img
            src={inspection.image}
            alt={t("空间效果多视角检查")}
            style={{ width: "100%", borderRadius: 5 }}
          />
          <small>{t("第 {frame} 帧 · 正面 / 侧面 / 俯视", { frame: String(inspection.frame) })}</small>
          <small role="status">{inspection.text}</small>
        </>
      )}
      <small>{t("当前实例 · 可编辑引擎资源包")}</small>
      <div>
        <select
          aria-label={t("引擎资源包")}
          value={engine}
          onChange={(e) => setEngine(e.target.value)}
        >
          <option value="godot">Godot 4</option>
          <option value="unity">Unity 6</option>
          <option value="unreal">UE 5</option>
        </select>
        <button disabled={busy} onClick={() => void exportPackage()}>
          <Download size={13} />{" "}
          {exportPreflight?.willCostCredits && exportPreflight.cost > 0
            ? t("资源包（{cost} 点）", { cost: exportPreflight.cost })
            : t("资源包")}
        </button>
      </div>
      <PaidExportNotice
        target={`vfx_${engine}`}
        items={[{ ...item, vfx: graph }]}
        refreshKey={exportPreflightTick}
        onPreflight={setExportPreflight}
      />
      {hasVolume(graph) && (
        <small>{t("火焰和烟雾导出为三维体积，与工坊同一算法，任意机位都是立体的。")}</small>
      )}
      {missing.map((line) => (
        <small key={line} role="status">
          {line}
        </small>
      ))}
      {d.spatial &&
        d.surface === "flow" &&
        graph.layers.some((l) => ["fall", "stream"].includes(l.motion!)) && (
          <small>
            {t("Unity 和 Godot 可与场景碰撞体交互。UE 和 GLB 按原轨迹播放。")}
          </small>
        )}
      {engine === "unreal" && (
        <small>
          {t("UE 5.8 · 三维实例版需编译 C++ 插件，可直接调用 Trigger。另附 Niagara 固定视角兼容版。")}
        </small>
      )}
      {notice && <small role="status">{notice}</small>}
      <LicenceNoticeLine />
    </div>
  );
}

const formLabels = {
  get shape() { return t("造型"); },
  get layout() { return t("排列"); },
  get motion() { return t("运动"); },
  get order() { return t("次序"); },
  get tone() { return t("配色"); },
};
type FormField = keyof typeof formChoices;
const radialMotion = new Set(["open", "chase", "burst"]);

export function FormControls({
  layer,
  graph,
  apply,
}: {
  layer: VfxLayer;
  graph: VfxGraph;
  apply: (graph: VfxGraph) => void;
}) {
  const t = useT();
  const [error, setError] = useState("");
  const put = (next: VfxLayer) =>
    apply({
      ...graph,
      layers: graph.layers.map((l) => (l === layer ? next : l)),
    });
  const restyle = graph.design?.locks?.includes("style");
  function copy() {
    const id = "form" + graph.layers.length;
    const added = {
      ...structuredClone(layer),
      id,
      locked: false,
      nodes: layer.nodes.map((n) => ({ ...structuredClone(n), id })),
    };
    const next = { ...graph, layers: [...graph.layers, added] };
    if (validFormBudget(next)) apply(next);
    else setError(t("复制后超过 192 个实例，请先减少数量"));
  }
  function remove() {
    apply(removeVfxLayer(graph, layer.id));
  }
  function importMask(file: File) {
    setError("");
    if (file.size > 310000 || file.type !== "image/png") {
      setError(t("请选择 300 KB 以内的透明 PNG。"));
      return;
    }
    const reader = new FileReader();
    reader.onload = async () => {
      const img = new Image();
      img.src = String(reader.result);
      try {
        await img.decode();
        if (img.width > 1024 || img.height > 1024) throw Error();
        put({
          ...layer,
          texture: {
            url: img.src,
            strength: 1,
            tile: 1,
            alphaFromLuma: false,
            label: file.name.slice(0, 120),
          },
        });
      } catch {
        setError(t("请检查图片，最大边长为 1024 像素。"));
      }
    };
    reader.readAsDataURL(file);
  }
  function update(field: FormField, value: string) {
    const next = { ...layer, [field]: value };
    if (field === "shape") {
      next.name = formShapeName(value);
      next.nodes = layer.nodes.map((n) => ({ ...n, name: next.name }));
    }
    // Opening, chasing and bursting each determine their own radial paths.
    if (field === "motion" && radialMotion.has(value)) next.layout = "radial";
    if (
      field === "layout" &&
      value !== "radial" &&
      radialMotion.has(next.motion!)
    )
      next.motion = "pulse";
    put(next);
  }
  return (
    <details className="form-controls">
      <summary>
        {formChoices.layout[layer.layout!]} ·{" "}
        {formChoices.motion[layer.motion!]} · {formChoices.order[layer.order!]}{" "}
        · {formChoices.tone[layer.tone!]}
      </summary>
      <div>
        {(Object.keys(formLabels) as FormField[]).map((field) => (
          <label key={field}>
            {formLabels[field]}
            <select
              disabled={layer.locked || (field === "tone" && restyle)}
              value={layer[field]}
              onChange={(e) => update(field, e.target.value)}
            >
              {Object.entries(formChoices[field]).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      <small>
        {radialMotion.has(layer.motion!)
          ? t("环形路径改为其他排列会切换到脉动。")
          : vertical.has(layer.motion!)
            ? t("立面图层，UE 按平面序列图播放。")
            : t("水平图层，UE 使用平均高度。")}
      </small>
      <nav>
        <button
          type="button"
          onClick={() => put({ ...layer, locked: !layer.locked })}
        >
          {layer.locked ? t("解锁") : t("锁定")}
        </button>
        <button
          type="button"
          disabled={graph.layers.length >= 10}
          onClick={copy}
        >
          {t("复制")}
        </button>
        <button
          type="button"
          disabled={layer.locked || graph.layers.length === 1 ||
            graph.layers.some(other => other.locked && (other.medium?.bind?.source === layer.id || other.emitter?.followStream === layer.id))}
          onClick={remove}
        >
          {t("删除")}
        </button>
      </nav>
      {!layer.locked &&
        (layer.texture ? (
          <button
            onClick={() => {
              const l = { ...layer };
              delete l.texture;
              put(l);
            }}
          >
            {t("还原内置造型")}
          </button>
        ) : (
          <label className="vfx-upload">
            {t("导入透明 PNG")}
            <input
              type="file"
              accept="image/png"
              onChange={(e) => {
                if (e.target.files?.[0]) importMask(e.target.files[0]);
              }}
            />
          </label>
        ))}
      {error && <small role="alert">{error}</small>}
    </details>
  );
}

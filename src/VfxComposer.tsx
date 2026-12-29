import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type SyntheticEvent } from "react";
import { ChevronRight, Copy, Download, Eye, EyeOff, Focus, ImagePlus, Loader2, Lock, LockOpen, PackageCheck, Paperclip, Plus, Sparkles, Trash2, Upload } from "lucide-react";
import { useAgentAttachments } from "./agentAttachments";
import { AttachmentChip } from "./AttachmentChip";
import { apiBytes, apiJson, chooseProject, fetchPlaced, post, type PublishTarget } from "./coreApi";
import { rememberVfxData } from "./draftTextures";
import { useT } from "./i18n";
import { useDeliveredVersions } from "./model/deliveredVersions";
import { useDeliveryPrefs } from "./model/deliveryPrefs";
import { DeliveryPlace, ENGINE_LABELS, EngineFolder } from "./model/EngineDelivery";
import { checkDesign, type VfxProblem } from "./prepareCommand";
import { CheckRow, Section, Select, useSections } from "./shell/Plate";
import type { EffectSource, SceneItem } from "./types";
import {
  dependents, freeId, phaseStart, previewLength, textureUsers, withLayer,
  type VfxDesign, type VfxGraph, type VfxLayer, type VfxPhase,
} from "./vfx";
import { FormProvider, Fields, Num, TextInput, type FormContext } from "./vfxFields";
import { compileNotes, useVfxFormat, type VfxFields, type VfxFormat } from "./vfxFormat";
import { fieldLabel, kindLabel, problemPlace, unitLabel } from "./vfxLabels";
import { drawTexture, importTexture } from "./vfxTextures";
import MaterialButton from "./materials/MaterialButton";
import { inspection } from "./vfx/output";
import { InspectionControls } from "./vfx/InspectionControls";
import PatternReview from "./vfx/PatternReview";
import "./vfxComposer.css";

export const engineName = (target: string) => (ENGINE_LABELS as Record<string, string>)[target] ?? target;

function saveFile(blob: Blob, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 15000);
}

export function saveVfxSource(item: SceneItem & { category: string }, graph: VfxGraph) {
  const source: EffectSource = { name: item.name, category: item.category, color: item.color ?? graph.design.color, graph };
  saveFile(new Blob([JSON.stringify(source, null, 2)], { type: "application/json" }), "source.json");
}

/** The effect as it leaves a scene for an engine package: what it is and where it came from, not where it stands. */
const packaged = ({ id, assetId, name, category, color, vfx, originPreset, previewOnly }: SceneItem) =>
  ({ id, assetId, name, category, color, graph: vfx, originPreset, previewOnly });

export async function downloadVfxPackage(item: SceneItem, engine: string) {
  const bytes = await apiBytes("/production/vfx/native/" + engine, post({ item: packaged(item) }));
  saveFile(new Blob([bytes], { type: "application/zip" }), `AssetStudio-${engine}-${item.id}.zip`);
}

interface SentEffect { path: string; reused: boolean; updated?: boolean; notes: string[] }

const sendToProject = (item: SceneItem, engine: PublishTarget, projectPath: string, replaces: string | null) =>
  apiJson<SentEffect>("/production/vfx/send/" + engine, post({
    item: packaged(item), projectPath, ...(replaces ? { replaces } : {}),
  }));

const NAME = /^[a-z][a-z0-9_]{0,23}$/;
type Edit = (change: (graph: VfxGraph) => VfxGraph) => void;

/**
 * Edits go into a working copy first. The copy reaches the effect as soon as the checker has nothing against it; until
 * then the stage keeps showing the last good design and the form says what is missing.
 */
function useDesignEdit(vfx: VfxGraph, apply: (graph: VfxGraph) => void, cacheData: boolean) {
  const [working, setWorking] = useState<VfxGraph | null>(null);
  const [problems, setProblems] = useState<VfxProblem[]>([]);
  const [failure, setFailure] = useState("");
  const latest = useRef(vfx);
  const applyRef = useRef(apply);
  applyRef.current = apply;
  const reset = () => {
    latest.current = vfx;
    setWorking(null);
    setProblems([]);
    setFailure("");
  };
  useEffect(reset, [vfx]);
  const edit: Edit = (change) => {
    const next = change(latest.current);
    if (next === latest.current) return;
    latest.current = next;
    setWorking(next);
    void (async () => {
      try {
        const { problems: found, graph: ready } = await checkDesign(next, true);
        if (latest.current !== next) return;
        if (cacheData && !found.length) await rememberVfxData(ready);
        if (latest.current !== next) return;
        setFailure("");
        setProblems(found);
        if (!found.length) applyRef.current(ready);
      } catch (error) {
        if (latest.current === next) setFailure(error instanceof Error ? error.message : String(error));
      }
    })();
  };
  return { graph: working ?? vfx, edit, reset, problems, failure };
}

const withDesign = (graph: VfxGraph, change: Partial<VfxDesign>): VfxGraph => ({ ...graph, design: { ...graph.design, ...change } });

function renamedPhase(graph: VfxGraph, from: string, to: string): VfxGraph {
  const { design } = graph;
  return {
    ...graph,
    design: {
      ...design,
      phases: design.phases.map((p) => (p.id === from ? { ...p, id: to } : p)),
      markers: Object.fromEntries(Object.entries(design.markers).map(([k, m]) => [k, m.phase === from ? { ...m, phase: to } : m])),
      ...Object.fromEntries(GIVEN.flatMap((kind) => (design[kind] ? [[kind, Object.fromEntries(Object.entries(design[kind]).map(([k, p]) => [k, p.phase === from ? { ...p, phase: to } : p]))]] : []))),
    },
    layers: graph.layers.map((l) => (l.phase === from ? { ...l, phase: to } : l)),
  };
}
/** What the game gives an effect under a name of its own. */
const GIVEN = ["points", "bodies"] as const;
type GivenKind = (typeof GIVEN)[number];
/** The field that puts a layer on a body, by its kind. */
const ON_BODY: Record<string, string> = { mesh: "shape", particles: "area" };
const placeOf = (layer: VfxLayer) => layer[ON_BODY[layer.kind]] as { type?: string; name?: string } | undefined;
/** The names of each kind that a layer uses. */
const uses: Record<GivenKind, (layer: VfxLayer) => string[]> = {
  points: (layer) => (Array.isArray(layer.heldBy) ? (layer.heldBy as string[]) : []),
  bodies: (layer) => {
    const place = placeOf(layer);
    return place?.type === "body" && place.name ? [place.name] : [];
  },
};
function renamedGiven(graph: VfxGraph, kind: GivenKind, from: string, to: string): VfxGraph {
  const renamed = (l: VfxLayer): VfxLayer =>
    kind === "points" ? { ...l, heldBy: uses.points(l).map((k) => (k === from ? to : k)) } : { ...l, [ON_BODY[l.kind]]: { ...placeOf(l), name: to } };
  return {
    ...withDesign(graph, { [kind]: Object.fromEntries(Object.entries(graph.design[kind] ?? {}).map(([k, p]) => [k === from ? to : k, p])) }),
    layers: graph.layers.map((l) => (uses[kind](l).includes(from) ? renamed(l) : l)),
  };
}
function renamedMarker(graph: VfxGraph, from: string, to: string): VfxGraph {
  return {
    ...withDesign(graph, { markers: Object.fromEntries(Object.entries(graph.design.markers).map(([k, m]) => [k === from ? to : k, m])) }),
    layers: graph.layers.map((l) => (l.marker === from ? { ...l, marker: to } : l)),
  };
}

function EditorInspection() {
  const view = useSyncExternalStore(inspection.listen, inspection.current);
  useEffect(() => inspection.reset, []);
  return <InspectionControls view={view} onChange={inspection.set}/>;
}

export function EffectEditor({ item, frame, activeLayerId, soloLayerId, onSelectLayer, onSoloLayer, onSeek, onUpdate }: {
  item: SceneItem & { vfx: VfxGraph };
  /** Frame of the effect that is shown, counted from its start. */
  frame: number;
  activeLayerId: string | null;
  soloLayerId: string | null;
  onSelectLayer: (id: string | null) => void;
  onSoloLayer: (id: string) => void;
  /** Shows a frame of the effect, counted from its start. */
  onSeek: (frame: number) => void;
  onUpdate: (vfx: VfxGraph) => void;
}) {
  const t = useT();
  const { format, error } = useVfxFormat();
  const { graph, edit, reset, problems, failure } = useDesignEdit(item.vfx, onUpdate, !item.originPreset && !item.previewOnly);
  const sections = useSections("vfx-effect", { design: true, textures: true });
  const wrong = useMemo(() => new Set(problems.map((p) => p.path)), [problems]);
  if (error) return <p className="section-note" role="alert">{t("读不到特效格式，无法编辑：{reason}", { reason: error })}</p>;
  if (!format) return <p className="section-note">{t("加载中")}…</p>;
  const { design } = graph;
  const context: FormContext = { format, graph, wrong, color: design.color };
  const textures = Object.keys(graph.textures ?? {});
  return (
    <div className="dr vfx-editor">
      {(problems.length > 0 || failure) && (
        <div className="vfx-problems" role="alert">
          <strong>{failure ? t("修改没有生效") : t("补齐后才会生效")}</strong>
          <ul>
            {failure && <li>{failure}</li>}
            {problems.map((p) => <li key={p.path + p.message}><b>{problemPlace(p.path, graph.layers)}</b> {p.message}</li>)}
          </ul>
          <button type="button" className="btn btn-secondary" onClick={reset}>{t("放弃这次修改")}</button>
        </div>
      )}
      <EditorInspection />
      <Section id="layers" title={t("图层")} count={graph.layers.length} collapsed={sections.collapsed("layers")} onToggle={() => sections.toggle("layers")}>
        <div className="vfx-layers">
          {graph.layers.map((layer, index) => (
            <LayerRow key={layer.id} layer={layer} index={index} graph={graph} format={format} context={context} edit={edit}
              open={activeLayerId === layer.id} solo={soloLayerId === layer.id}
              onToggle={() => onSelectLayer(activeLayerId === layer.id ? null : layer.id)} onSolo={() => onSoloLayer(layer.id)}
              onCopied={onSelectLayer} />
          ))}
        </div>
        <p className="section-note">{t("要增加新的图层，在下方输入框告诉 AI；也可以复制一个图层再改。")}</p>
      </Section>
      <FormProvider value={context}>
        <Section id="design" title={t("阶段、触发点与外部内容")} summary={t("{n} 帧", { n: previewLength(design) })} collapsed={sections.collapsed("design")} onToggle={() => sections.toggle("design")}>
          <DesignFields graph={graph} format={format} edit={edit} frame={frame} onSeek={onSeek} context={context} />
        </Section>
        <Section id="textures" title={t("贴图")} count={textures.length} collapsed={sections.collapsed("textures")} onToggle={() => sections.toggle("textures")}>
          <TextureFields graph={graph} edit={edit} paid={!!item.originPreset} />
        </Section>
      </FormProvider>
      <Section id="export" title={t("导出")} collapsed={sections.collapsed("export")} onToggle={() => sections.toggle("export")}>
        <ExportFields item={item} format={format} />
      </Section>
    </div>
  );
}

/** Fields that say when and where a layer plays, apart from what it draws. */
const PLACE = ["phase", "marker", "start", "length", "position", "rotation", "scale", "follow", "pin", "repeat"];

function LayerRow({ layer, index, graph, format, context, edit, open, solo, onToggle, onSolo, onCopied }: {
  layer: VfxLayer; index: number; graph: VfxGraph; format: VfxFormat; context: FormContext; edit: Edit;
  open: boolean; solo: boolean; onToggle: () => void; onSolo: () => void; onCopied: (id: string) => void;
}) {
  const t = useT();
  const row = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (open) row.current?.scrollIntoView({ block: "nearest" });
  }, [open]);
  const visible = layer.visible !== false, locked = !!layer.locked;
  const path = `layers[${index}]`;
  const bad = [...context.wrong].some((p) => p === path || p.startsWith(path + "."));
  const users = dependents(graph, layer.id);
  const change = (next: VfxLayer) => edit((g) => withLayer(g, layer.id, () => next));
  const { repeat, ...once } = format.layer;
  const common = layer.kind === "particles" ? once : { ...once, repeat };
  const own = format.kinds[layer.kind];
  return (
    <div ref={row} className={"vfx-layer" + (open ? " is-open" : "")}>
      <div className={"row" + (open ? " is-selected" : "") + (visible ? "" : " is-hidden")}>
        <button type="button" className="vfx-layer-name" aria-expanded={open} onClick={onToggle}>
          <span className="name">{layer.name}</span>
          <span className="meta">{kindLabel(layer.kind)}{graph.design.phases.length > 1 ? ` · ${layer.phase}` : ""}</span>
        </button>
        {bad && <i className="dot bad" />}
        <button type="button" className={"ibtn cmp" + (solo ? " is-on" : "")} aria-pressed={solo} aria-label={t("只看图层「{name}」", { name: layer.name })} title={t("只看这个图层，不改变特效")} onClick={onSolo}><Focus className="i" /></button>
        <button type="button" className={"ibtn cmp" + (locked ? " is-on" : "")} aria-pressed={locked} aria-label={locked ? t("解锁图层「{name}」", { name: layer.name }) : t("锁定图层「{name}」", { name: layer.name })}
          title={locked ? t("解锁") : t("锁定后 AI 和手工修改都不会动它")} onClick={() => change({ ...layer, locked: !locked })}>{locked ? <Lock className="i" /> : <LockOpen className="i" />}</button>
        <button type="button" className="ibtn cmp" aria-pressed={visible} disabled={locked} aria-label={visible ? t("隐藏图层 {name}", { name: layer.name }) : t("显示图层 {name}", { name: layer.name })}
          title={visible ? t("隐藏") : t("显示")} onClick={() => change({ ...layer, visible: !visible })}>{visible ? <Eye className="i" /> : <EyeOff className="i" />}</button>
      </div>
      {open && (
        <FormProvider value={{ ...context, phase: layer.phase, layerId: layer.id, disabled: locked }}>
          <div className="vfx-layer-body">
            <div className="vfx-layer-acts">
              <TextInput label={t("图层名称")} value={layer.name} onChange={(name) => change({ ...layer, name })} />
              <button type="button" className="ibtn" aria-label={t("复制图层")} title={t("复制图层")}
                onClick={() => {
                  const id = freeId(graph.layers.map((l) => l.id), layer.id);
                  edit((g) => ({ ...g, layers: g.layers.flatMap((l) => (l.id === layer.id ? [l, { ...structuredClone(l), id, locked: false }] : [l])) }));
                  onCopied(id);
                }}><Copy className="i" /></button>
              <button type="button" className="ibtn" disabled={locked || users.length > 0 || graph.layers.length < 2} aria-label={t("删除图层")}
                title={users.length ? t("还有图层依赖它：{names}", { names: users.map((id) => graph.layers.find((l) => l.id === id)!.name).join(" / ") }) : t("删除图层")}
                onClick={() => edit((g) => ({ ...g, layers: g.layers.filter((l) => l.id !== layer.id) }))}><Trash2 className="i" /></button>
            </div>
            <PatternReview graph={graph} layer={layer} />
            <Fields fields={own} value={layer} onChange={(next) => change(next as VfxLayer)} owner={layer.kind} path={path} />
            <h4 className="vfx-sub">{t("时间与位置")}</h4>
            <Fields fields={Object.fromEntries(PLACE.filter((k) => k in common).map((k) => [k, common[k]]))} value={layer} onChange={(next) => change(next as VfxLayer)} owner="layer" path={path} />
          </div>
        </FormProvider>
      )}
    </div>
  );
}

function LockButton({ name, design, edit }: { name: string; design: VfxDesign; edit: Edit }) {
  const t = useT();
  const locks = design.locks ?? [];
  const on = locks.includes(name);
  return (
    <button type="button" className={"ibtn cmp" + (on ? " is-on" : "")} aria-pressed={on} title={on ? t("AI 修改时保持不变，点击取消") : t("AI 修改时保持不变")}
      aria-label={on ? t("取消锁定「{name}」", { name: lockLabel(name, t) }) : t("锁定「{name}」", { name: lockLabel(name, t) })}
      onClick={() => edit((g) => withDesign(g, { locks: on ? locks.filter((k) => k !== name) : [...locks, name] }))}>
      {on ? <Lock className="i" /> : <LockOpen className="i" />}
    </button>
  );
}
const lockLabel = (name: string, t: ReturnType<typeof useT>) =>
  name === "phases" ? t("阶段") : name === "markers" ? t("触发点") : name === "points" ? t("外部点") : name === "bodies" ? t("外部模型") : fieldLabel("design", name);

function DesignFields({ graph, format, edit, frame, onSeek, context }: {
  graph: VfxGraph; format: VfxFormat; edit: Edit; frame: number; onSeek: (frame: number) => void; context: FormContext;
}) {
  const t = useT();
  const { design } = graph;
  const [name, setName] = useState("");
  const markers = Object.entries(design.markers);
  const given = GIVEN.flatMap((kind) => Object.values(design[kind] ?? {}));
  // Where the shown frame lies: its phase and the frame in it.
  let left = Math.max(0, Math.min(frame, previewLength(design) - 1));
  const here = design.phases.find((p) => {
    const span = p.frames * p.repeats;
    if (left < span) return true;
    left -= span;
    return false;
  })!;
  const spot = { phase: here.id, frame: left % here.frames };
  const radius = format.design.radius, seed = format.design.seed;
  const taken = name in design.markers;
  // Which panels the user folded or unfolded. A renamed one stays as it was.
  const [unfolded, setUnfolded] = useState<Record<string, boolean>>({});
  const panel = (key: string, first: boolean) => {
    const open = unfolded[key] ?? first;
    return { open, onToggle: (e: SyntheticEvent<HTMLDetailsElement>) => { const now = e.currentTarget.open; if (now !== open) setUnfolded((all) => ({ ...all, [key]: now })); } };
  };
  // Whoever works in a panel keeps it open: when it is renamed, and when the last thing missing in it is filled in.
  const keep = (key: string) => setUnfolded((all) => (all[key] ? all : { ...all, [key]: true }));
  return (
    <>
      <div className="prop"><span className="k">{fieldLabel("design", "radius")}</span><div className="v">
        {"min" in radius && <Num label={fieldLabel("design", "radius")} min={radius.min} max={radius.max} unit="m" value={design.radius} onChange={(v) => v !== null && edit((g) => withDesign(g, { radius: v as number }))} />}
        <LockButton name="radius" design={design} edit={edit} /></div></div>
      <div className="prop"><span className="k">{fieldLabel("design", "seed")}</span><div className="v">
        {"min" in seed && <Num label={fieldLabel("design", "seed")} min={seed.min} max={seed.max} whole value={design.seed} onChange={(v) => v !== null && edit((g) => withDesign(g, { seed: v as number }))} />}
        <LockButton name="seed" design={design} edit={edit} /></div></div>
      <div className="prop"><span className="k">{t("设计主色")}</span><div className="v">
        <span className="vfx-color-chip" style={{ background: design.color }} /><span className="val">{design.color}</span><LockButton name="color" design={design} edit={edit} /></div></div>

      <h4 className="vfx-sub">{t("阶段")}<LockButton name="phases" design={design} edit={edit} /></h4>
      {design.phases.map((phase, i) => {
        const used = graph.layers.some((l) => l.phase === phase.id) || markers.some(([, m]) => m.phase === phase.id) || given.some((one) => one.phase === phase.id);
        const put = (next: typeof phase) => edit((g) => withDesign(g, { phases: g.design.phases.map((p) => (p.id === phase.id ? next : p)) }));
        return (
          <details key={phase.id} className="vfx-phase" {...panel(`phase ${phase.id}`, design.phases.length === 1)}>
            <summary><ChevronRight className="i" aria-hidden /><span className="name">{phase.id}</span><span className="meta">{phase.frames} {unitLabel("frames")}{phase.loop ? ` · ${t("循环")} ×${phase.repeats}` : ""}</span></summary>
            <NameField label={t("阶段名称")} value={phase.id} taken={design.phases.map((p) => p.id)} onChange={(to) => { keep(`phase ${to}`); edit((g) => renamedPhase(g, phase.id, to)); }} />
            <Fields fields={phase.loop ? format.phase : Object.fromEntries(Object.entries(format.phase).filter(([k]) => k !== "repeats" && k !== "fade"))} value={phase} owner="phase" path={`design.phases[${i}]`}
              onChange={(next) => {
                const value = next as typeof phase;
                // Only a loop is played several times and fades in and out.
                put(phase.loop && !value.loop ? { ...value, repeats: 1, fade: 0 } : value);
              }} />
            <div className="vfx-acts">
              <button type="button" className="btn btn-quiet" onClick={() => onSeek(phaseStart(design, phase.id))}>{t("看这一段")}</button>
              <button type="button" className="btn btn-quiet"
                onClick={() => edit((g) => withDesign(g, { phases: g.design.phases.flatMap((p) => (p.id === phase.id ? [p, { ...p, id: freeId(g.design.phases.map((x) => x.id), p.id) }] : [p])) }))}>{t("在后面加一段")}</button>
              <button type="button" className="btn btn-quiet" disabled={used || design.phases.length < 2} title={used ? t("还有图层、触发点、外部点或外部模型在这一段里") : undefined}
                onClick={() => edit((g) => withDesign(g, { phases: g.design.phases.filter((p) => p.id !== phase.id) }))}>{t("删除")}</button>
            </div>
          </details>
        );
      })}

      <h4 className="vfx-sub">{t("触发点")}<LockButton name="markers" design={design} edit={edit} /></h4>
      <p className="section-note">{t("命中、落地这类时刻的名字。图层可以从它开始计时，游戏和音效也按它对齐。")}</p>
      {markers.map(([id, marker]) => {
        const users = graph.layers.filter((l) => l.marker === id);
        const phase = design.phases.find((p) => p.id === marker.phase)!;
        return (
          <div key={id} className="vfx-marker">
            <NameField label={t("触发点名称")} value={id} taken={Object.keys(design.markers)} onChange={(to) => edit((g) => renamedMarker(g, id, to))} />
            <Num label={t("{name} 在 {phase} 的第几帧", { name: id, phase: marker.phase })} whole min={0} max={phase.frames - 1} unit={design.phases.length > 1 ? marker.phase : unitLabel("frames")} value={marker.frame}
              wrong={context.wrong.has(`design.markers.${id}.frame`)}
              onChange={(v) => v !== null && edit((g) => withDesign(g, { markers: { ...g.design.markers, [id]: { ...marker, frame: v as number } } }))} />
            <button type="button" className="ibtn cmp" aria-label={t("跳到触发点 {name}", { name: id })} title={t("跳到这一帧")} onClick={() => onSeek(phaseStart(design, marker.phase) + marker.frame)}><Focus className="i" /></button>
            <button type="button" className="ibtn cmp" disabled={users.length > 0} aria-label={t("删除触发点 {name}", { name: id })}
              title={users.length ? t("还有图层依赖它：{names}", { names: users.map((l) => l.name).join(" / ") }) : t("删除")}
              onClick={() => edit((g) => {
                const { [id]: _gone, ...rest } = g.design.markers;
                return withDesign(g, { markers: rest });
              })}><Trash2 className="i" /></button>
          </div>
        );
      })}
      <form className="vfx-new" onSubmit={(e) => {
        e.preventDefault();
        if (!NAME.test(name) || taken) return;
        edit((g) => withDesign(g, { markers: { ...g.design.markers, [name]: spot } }));
        setName("");
      }}>
        <span className="input fill"><input value={name} aria-label={t("新触发点的名称")} placeholder={t("英文名称，如 impact")} maxLength={24} onChange={(e) => setName(e.target.value)} /></span>
        <button type="submit" className="btn btn-secondary has-icon" disabled={!NAME.test(name) || taken}><Plus className="i" />{t("加在第 {frame} 帧", { frame: String(phaseStart(design, spot.phase) + spot.frame) })}</button>
      </form>

      <Given kind="points" graph={graph} fields={format.point} edit={edit} here={here} panel={panel} keep={keep} wrong={context.wrong} />
      <Given kind="bodies" graph={graph} fields={format.body} edit={edit} here={here} panel={panel} keep={keep} wrong={context.wrong} />
    </>
  );
}

/** What the game gives an effect under a name: the places that ribbons are held by, or the models that layers lie on. */
function Given({ kind, graph, fields, edit, here, panel, keep, wrong }: {
  kind: GivenKind; graph: VfxGraph; fields: VfxFields; edit: Edit; here: VfxPhase; wrong: FormContext["wrong"];
  panel: (key: string, first: boolean) => { open: boolean; onToggle: (e: SyntheticEvent<HTMLDetailsElement>) => void }; keep: (key: string) => void;
}) {
  const t = useT();
  const { design } = graph;
  const [name, setName] = useState("");
  const all = Object.entries(design[kind] ?? {});
  const says = kind === "points"
    ? { title: t("外部点"), note: t("特效以外、由游戏移动的位置，例如骨骼、目标或物体的一端。条带可以由它们带动。这里写的运动只用于预览。"), name: t("外部点名称"), fresh: t("新外部点的名称"), example: "end_a", add: t("加一个外部点") }
    : { title: t("外部模型"), note: t("由游戏给出的模型，例如角色或道具。形体图层可以贴在它的表面，粒子可以从它的表面出发。这里写的形体和运动只用于预览。"), name: t("外部模型名称"), fresh: t("新外部模型的名称"), example: "wearer", add: t("加一个外部模型") };
  const taken = all.some(([k]) => k === name);
  return (
    <>
      <h4 className="vfx-sub">{says.title}<LockButton name={kind} design={design} edit={edit} /></h4>
      <p className="section-note">{says.note}</p>
      {all.map(([id, one]) => {
        const users = graph.layers.filter((l) => uses[kind](l).includes(id)), path = `design.${kind}.${id}`, key = `${kind} ${id}`;
        const first = all.length === 1 || [...wrong].some((p) => p === path || p.startsWith(path + "."));
        return (
          <details key={id} className="vfx-phase" {...panel(key, first)}>
            <summary><ChevronRight className="i" aria-hidden /><span className="name">{id}</span><span className="meta">{design.phases.length > 1 ? String(one.phase) : ""}</span></summary>
            <NameField label={says.name} value={id} taken={all.map(([k]) => k)} onChange={(to) => { keep(`${kind} ${to}`); edit((g) => renamedGiven(g, kind, id, to)); }} />
            <Fields fields={fields} value={one} owner={kind === "points" ? "point" : "body"} path={path}
              onChange={(next) => { keep(key); edit((g) => withDesign(g, { [kind]: { ...g.design[kind], [id]: next as typeof one } })); }} />
            <div className="vfx-acts">
              <button type="button" className="btn btn-quiet" disabled={users.length > 0}
                title={users.length ? t("还有图层依赖它：{names}", { names: users.map((l) => l.name).join(" / ") }) : undefined}
                onClick={() => edit((g) => {
                  const { [id]: _gone, ...rest } = g.design[kind] ?? {};
                  return withDesign(g, { [kind]: rest });
                })}>{t("删除")}</button>
            </div>
          </details>
        );
      })}
      <form className="vfx-new" onSubmit={(e) => {
        e.preventDefault();
        if (!NAME.test(name) || taken) return;
        // It moves over the whole phase; where it is, and what it looks like, stays open until the user says so.
        edit((g) => withDesign(g, { [kind]: { ...g.design[kind], [name]: { phase: here.id, start: 0, length: here.frames } } }));
        setName("");
      }}>
        <span className="input fill"><input value={name} aria-label={says.fresh} placeholder={t("英文名称，如 {example}", { example: says.example })} maxLength={24} onChange={(e) => setName(e.target.value)} /></span>
        <button type="submit" className="btn btn-secondary has-icon" disabled={!NAME.test(name) || taken}><Plus className="i" />{says.add}</button>
      </form>
    </>
  );
}

/** Phases, markers and outside places are named for code: small letters, digits and underscores. */
function NameField({ value, label, taken, onChange }: { value: string; label: string; taken: string[]; onChange: (name: string) => void }) {
  const t = useT();
  const [refused, setRefused] = useState("");
  return (
    <span className="vfx-name">
      <TextInput label={label} most={24} value={value} wrong={!!refused} onChange={(next) => {
        const ok = NAME.test(next) && !taken.includes(next);
        setRefused(ok ? "" : next);
        if (ok) onChange(next);
      }} />
      {refused && <small role="alert">{taken.includes(refused) ? t("「{name}」已经有了", { name: refused }) : t("名称用小写字母开头，只含小写字母、数字和下划线")}</small>}
    </span>
  );
}

/** `paid`: the pictures of the design belong to an effect that is not given away, not even to the model that paints one of them anew. */
function TextureFields({ graph, edit, paid }: { graph: VfxGraph; edit: Edit; paid: boolean }) {
  const t = useT();
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [words, setWords] = useState("");
  const [newRgba, setNewRgba] = useState(false);
  const files = useAgentAttachments({ onError: setError }), pick = useRef<HTMLInputElement>(null);
  const drawing = !!busy || files.uploading;
  const rows = Object.entries(graph.textures ?? {});
  const make = async (name: string, work: () => ReturnType<typeof drawTexture>) => {
    setBusy(name);
    setError("");
    try {
      const { texture, warning } = await work();
      edit((g) => ({ ...g, textures: { ...g.textures, [name]: texture } }));
      if (warning) setError(warning);
      setWords("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  };
  const wantsColor = (name: string) => graph.textures?.[name] ? graph.textures[name].rgba : newRgba || undefined;
  const draw = async (name: string, prompt: string, soFar?: string) => {
    const made = await drawTexture(name, textureUsers(graph, name), prompt, files.attachments, soFar, wantsColor(name));
    files.clear();
    return made;
  };
  const fresh = () => {
    for (let n = 1; ; n++) if (!graph.textures?.[`texture_${n}`]) return `texture_${n}`;
  };
  const upload = (name: string, shows: string, label: string) => (
    <label className={"btn btn-quiet has-icon vfx-file" + (busy || !shows.trim() ? " is-disabled" : "")}>
      <Upload className="i" />{label}
      <input type="file" accept="image/png,image/jpeg,image/webp" disabled={!!busy || !shows.trim()} onChange={(e) => {
        const file = e.target.files?.[0];
        e.target.value = "";
        if (file) void make(name, () => importTexture(file, shows.trim(), wantsColor(name)));
      }} />
    </label>
  );
  return (
    <>
      <p className="section-note">{t("保留原色时，图片颜色与图层颜色相乘，透明度由图片控制。关闭后，亮度决定可见度，黑色透明。")}</p>
      {rows.map(([name, texture]) => {
        const users = textureUsers(graph, name);
        const prompt = texture.prompt ?? "";
        return (
          <div key={name} className="vfx-texture">
            <img src={texture.url} alt={prompt || name} />
            <div>
              <strong>{name}</strong>
              <CheckRow disabled={!!busy} checked={texture.rgba === true} onChange={rgba =>
                edit(g => ({ ...g, textures: { ...g.textures, [name]: { ...texture, rgba } } }))}>{t("保留贴图原色")}</CheckRow>
              <TextInput label={t("{name} 画的是什么", { name })} value={prompt} placeholder={t("描述画面内容")}
                onChange={(next) => edit((g) => ({ ...g, textures: { ...g.textures, [name]: { ...texture, prompt: next } } }))} />
              <div className="vfx-acts">
                <button type="button" className="btn btn-quiet has-icon" disabled={drawing || !prompt.trim()} title={paid ? t("原来的图片属于付费特效，不交给画图的模型看") : undefined}
                  onClick={() => void make(name, () => draw(name, prompt.trim(), paid ? undefined : texture.url))}><Sparkles className="i" />{busy === name ? t("正在画…") : t("重画")}</button>
                {upload(name, prompt, t("换成图片"))}
                <MaterialButton disabled={drawing} onPick={async (file, label) => {
                  const made = await importTexture(file, label, wantsColor(name));
                  edit(g => ({ ...g, textures: { ...g.textures, [name]: made.texture } }));
                }} />
                <button type="button" className="ibtn cmp" disabled={!!busy || users.length > 0} aria-label={t("删除贴图 {name}", { name })}
                  title={users.length ? t("还有图层依赖它：{names}", { names: users.map((l) => l.name).join(" / ") }) : t("删除")}
                  onClick={() => edit((g) => {
                    const { [name]: _gone, ...rest } = g.textures!;
                    return { ...g, textures: rest };
                  })}><Trash2 className="i" /></button>
              </div>
            </div>
          </div>
        );
      })}
      <div className="vfx-new">
        <span className="input fill"><input value={words} aria-label={t("新贴图的内容")} placeholder={t("描述新贴图的内容")} onChange={(e) => setWords(e.target.value)} /></span>
      </div>
      <CheckRow checked={newRgba} disabled={!!busy} onChange={setNewRgba}>{t("新贴图保留原色")}</CheckRow>
      {(files.attachments.length > 0 || files.uploading) && (
        <div className="vfx-acts">
          {files.attachments.map((file) => <AttachmentChip key={file.id} file={file} onRemove={() => files.remove(file.id)} />)}
          {files.uploading && <Loader2 className="i spin" role="img" aria-label={t("正在添加文件…")} />}
        </div>
      )}
      <div className="vfx-acts">
        <button type="button" className="ibtn" disabled={drawing} title={t("附上参考图或视频，画贴图时照着画")} aria-label={t("附上参考图或视频，画贴图时照着画")} onClick={() => pick.current?.click()}><Paperclip className="i" /></button>
        <input ref={pick} type="file" hidden multiple accept="image/*,video/*" onChange={(e) => {
          void files.addFiles(Array.from(e.target.files ?? []));
          e.target.value = "";
        }} />
        <button type="button" className="btn btn-secondary has-icon" disabled={drawing || !words.trim()} onClick={() => {
          const name = fresh();
          void make(name, () => draw(name, words.trim()));
        }}><ImagePlus className="i" />{busy && !graph.textures?.[busy] ? t("正在画…") : t("AI 画一张")}</button>
        {upload(fresh(), words, t("导入图片"))}
        <MaterialButton disabled={drawing} onPick={async (file, label) => {
          const name = fresh();
          const made = await importTexture(file, label, wantsColor(name));
          edit(g => ({ ...g, textures: { ...g.textures, [name]: made.texture } }));
        }} />
      </div>
      {error && <p className="vfx-error" role="alert">{error}</p>}
    </>
  );
}

function ExportFields({ item, format }: { item: SceneItem & { vfx: VfxGraph }; format: VfxFormat }) {
  const t = useT();
  const [engine, setEngine] = useState(format.targets[0]);
  const [busy, setBusy] = useState(false);
  const { engineFolders, setEngineFolder } = useDeliveryPrefs();
  const folder = engineFolders[engine];
  const placed = useDeliveredVersions(
    folder ? { id: item.id, ask: (target, path) => fetchPlaced("vfx", item.id, target, path!) } : null, [engine], engineFolders);
  const there = placed.list.find((version) => version.engine === engine);
  const [notice, setNotice] = useState<{ text: string; bad?: boolean } | null>(null);
  /** `work` says what came of it. */
  async function attempt(work: () => Promise<string>) {
    setBusy(true);
    setNotice(null);
    try {
      const text = await work();
      setNotice(text ? { text } : null);
    } catch (e) {
      setNotice({ text: e instanceof Error ? e.message : t("操作失败，请重试。"), bad: true });
    } finally {
      setBusy(false);
    }
  }
  async function exportPackage() {
    await downloadVfxPackage(item, engine);
    return t("已生成资源包，安装方法见包内 README。");
  }
  async function pickFolder() {
    const chosen = await chooseProject(engine);
    if (chosen) setEngineFolder(engine, chosen);
    return "";
  }
  async function send() {
    const label = ENGINE_LABELS[engine];
    try {
      const sent = await sendToProject(item, engine, folder!, await placed.resolve(engine));
      return [
        sent.reused ? t("{engine} 工程里已经是这个版本：{path}", { engine: label, path: sent.path })
          : sent.updated ? t("已更新 {engine} 工程里的特效，对它的引用保持不变：{path}", { engine: label, path: sent.path })
            : t("已发送到 {engine} 工程：{path}", { engine: label, path: sent.path }),
        ...sent.notes,
      ].join("\n");
    } finally {
      placed.reload();
    }
  }
  return (
    <>
      <div className="vfx-acts">
        <Select label={t("引擎资源包")} value={engine} onChange={(target) => setEngine(target as PublishTarget)} options={format.targets.map((target) => ({ value: target, label: engineName(target) }))} />
        <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={() => void attempt(exportPackage)}>
          <Download className="i" />{t("资源包")}
        </button>
      </div>
      <EngineFolder engine={engine} folder={folder} none={t("没有选择工程目录")} noneTitle={t("选好工程目录就能把特效直接发送进去，之后再发送会更新它")}
        clear={t("不再使用这个工程目录")} onPick={() => void attempt(pickFolder)} onClear={() => setEngineFolder(engine, null)} />
      {there && <DeliveryPlace version={there} disabled={busy} added={t("作为新特效加入")}
        replacing={t("替换工程里的这个特效，对它的引用都会保留。")} adding={t("工程里已有的特效不会改变。")}
        onChoose={(replaces) => placed.choose(engine, replaces)} />}
      {there?.delivered && <p className="section-note">{t("这个特效已经在工程里，发送会更新它，对它的引用都会保留。")}</p>}
      {!!there?.unreadable.length && <p className="vfx-error" role="alert">{t("工程里有读不出的发送记录：{names}", { names: there.unreadable.join("; ") })}</p>}
      <div className="vfx-acts">
        <button type="button" className="btn btn-primary has-icon" disabled={busy || !folder} onClick={() => void attempt(send)}>
          <PackageCheck className="i" />{t("发送到工程")}
        </button>
      </div>
      {compileNotes(format, engine).map((text) => <p key={text} className="section-note">{text}</p>)}
      {notice && <p className={"vfx-said " + (notice.bad ? "vfx-error" : "section-note")} role={notice.bad ? "alert" : "status"}>{notice.text}</p>}
    </>
  );
}

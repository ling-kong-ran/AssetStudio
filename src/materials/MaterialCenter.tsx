import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Color } from "three";
import { Download, Layers, Plus, RotateCcw, Save, Sparkles, Square, Upload } from "lucide-react";
import { apiJson, apiBytes, post, saveModelFile, stoppable, wasStopped } from "../coreApi";
import { useT } from "../i18n";
import NumField from "../shell/NumField";
import { DaemonImage, Modal } from "../workflow/ui";
import { LIGHTING_PRESETS, type LightingPreset } from "../model/lighting";
import type { SurfaceInspection } from "../modelInspection";
import type { MaterialsProps } from "./MaterialButton";
import NodeControls from "./NodeControls";
import "./center.css";

const Viewer = lazy(() => import("../ModelViewer"));
const API = "/production/materials";
type Surface = { assetId: string; sha256: string; node: number; primitive: number };
type InputMap = { surface: Surface; slot: string; imageId: string };
type Entry = {
  node: number; nodeName: string; primitive: number; material: number | null; materialName: string;
  variantMaterials: number[];
  textures: string[]; factors: { baseColorFactor: number[]; metallicFactor: number; roughnessFactor: number;
    alphaMode: "OPAQUE" | "MASK" | "BLEND"; alphaCutoff: number };
};
type HistoryRow = { editId: string; version: Recipe; slots: string[]; surfaces: { node: number; primitive: number }[] };
type Inventory = { sha256: string; surfaces: Entry[]; snapshotEditId?: string; sourceHistory: HistoryRow[]; warnings?: string[] };
type Recipe = { id: string; name: string; createdAt: number; files: Record<string, string>; side: number; parent?: string;
  swatch?: string; tile?: { designation: { substance: string; finish: string; tone: string }; parameters: unknown[]; density: number; through?: boolean } };
type Listing = { items: Recipe[]; skipped: number };
type Version = Recipe & {
  graph: object; images: string[]; prompt: string; baked: string[]; reused: string[]; openedSnapshot: boolean;
  seconds: number; surface: Surface | null; sources?: InputMap[];
};
type Edit = { id: string; affected: unknown[]; warnings: string[]; seconds: number; snapshot: object | null };
const route = (id: string, slot: string) => API + "/versions/" + id + "/" + slot;
const describe = (e: unknown) => e instanceof Error ? e.message : String(e);
const format = (doc: object) => JSON.stringify(doc, null, 2);
const sameSurface = (a: Surface | null, b: Surface | null) => !!a && !!b && a.assetId === b.assetId
  && a.sha256 === b.sha256 && a.node === b.node && a.primitive === b.primitive;

export default function MaterialCenter({ model, onPick, close }: MaterialsProps & { close: () => void }) {
  const t = useT();
  const labels: Record<string, string> = {
    baseColorTexture: t("底色"), metallicRoughnessTexture: t("金属度与粗糙度"), normalTexture: t("法线"),
    occlusionTexture: t("环境遮蔽"), emissiveTexture: t("自发光"),
  };
  const [library, setLibrary] = useState<Recipe[]>([]);
  const [samples, setSamples] = useState<Recipe[]>([]);
  const [filter, setFilter] = useState("");
  const [concept, setConcept] = useState<string>();
  const [studyBrief, setStudyBrief] = useState("");
  const conceptInput = useRef<HTMLInputElement>(null);
  const [showSample, setShowSample] = useState(false);
  const [skipped, setSkipped] = useState(0);
  const [version, setVersion] = useState<Version>();
  const [inventory, setInventory] = useState<Inventory>();
  const [target, setTarget] = useState<Entry>();
  const [name, setName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [source, setSource] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const [sources, setSources] = useState<InputMap[]>([]);
  const [side, setSide] = useState(512);
  const [mesh, setMesh] = useState(false);
  const [scope, setScope] = useState<"shared" | "instance">("instance");
  const [patch, setPatch] = useState<Partial<Entry["factors"]>>({});
  const mode = patch.alphaMode ?? target?.factors.alphaMode;
  const [slots, setSlots] = useState<string[]>([]);
  const [selectedMap, setMap] = useState("");
  const [inspectMap, setInspectMap] = useState(false);
  const [snapshot, setSnapshot] = useState(true);
  const [preview, setPreview] = useState<{ result: Edit; bytes: ArrayBuffer }>();
  const [lighting, setLighting] = useState<LightingPreset>("studio");
  const [inspection, setInspection] = useState<SurfaceInspection>("standard");
  const [locate, setLocate] = useState(false);
  const [original, setOriginal] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [operation, setOperation] = useState<ReturnType<typeof stoppable>>();
  const [advanced, setAdvanced] = useState(false);
  const [copyName, setCopyName] = useState(model?.name ?? "");
  const input = useRef<HTMLInputElement>(null);
  const surface = target && inventory && model ? { assetId: model.id, sha256: inventory.sha256,
    node: target.node, primitive: target.primitive } : null;
  const shared = useMemo(() => target?.material != null && inventory
    ? inventory.surfaces.filter(e => e.material === target.material || e.variantMaterials.includes(target.material!)) : [], [target, inventory]);
  const highlighted = useMemo(() => locate && target ? scope === "shared" ? shared : [target] : undefined,
    [locate, target, scope, shared]);
  const channels = Object.keys(version?.files ?? {}).filter(k => k !== "blend");
  const fresh = Boolean(version && source === format(version.graph) && version.side === side && name.trim() === version.name
    && prompt === version.prompt && mesh === Boolean(version.surface)
    && images.length === version.images.length && images.every((id, i) => id === version.images[i])
    && sources.length === (version.sources?.length ?? 0) && sources.every((row, i) => row === version.sources?.[i]));
  const compatible = !version?.surface || sameSurface(surface, version.surface);
  const saved = library.some(v => v.id === version?.id);
  const changed = () => { setPreview(undefined); setNotice(""); setOriginal(false); setInspectMap(false); };
  const reset = () => {
    setShowSample(false);
    setName(""); setSource(""); setPrompt(""); setImages([]); setSources([]); setVersion(undefined); setMap(""); setSlots([]);
    setPatch({}); setMesh(false); setError(""); setLocate(false); changed();
  };
  const load = (next: Version) => {
    setShowSample(!!next.swatch);
    setVersion(next); setSource(format(next.graph)); setPrompt(next.prompt); setSide(next.side); setName(next.name);
    setImages(next.images); setSources(next.sources ?? []); setMesh(next.surface != null); setSlots([]); setPatch({});
    if (next.surface) setScope("instance");
    setMap(Object.keys(next.files).find(k => k !== "blend") ?? ""); changed();
  };
  const select = (entry: Entry | undefined) => {
    setTarget(entry); setPatch({}); setSlots([]); setScope("instance");
    setMesh(!!version?.surface); setLocate(false); changed();
  };
  const act = async (label: string, task: () => Promise<void>) => {
    setError(""); setNotice(""); setBusy(label);
    try { await task(); }
    catch (e) { if (wasStopped(e)) setNotice(t("已停止")); else setError(describe(e)); }
    finally { setBusy(""); setOperation(undefined); }
  };
  const request = async <T,>(path: string, body: unknown) => {
    const op = stoppable(crypto.randomUUID());
    setOperation(op);
    try { return await apiJson<T>(op.route(API + path), post(body)); }
    finally { setOperation(undefined); }
  };
  useEffect(() => {
    const ctl = new AbortController(), signal = ctl.signal;
    Promise.allSettled([apiJson<Listing>(API, { signal }), apiJson<Listing>(API + "/samples", { signal })])
      .then(([kept, drafts]) => {
        if (signal.aborted) return;
        const failures: string[] = [];
        let skipped = 0;
        if (kept.status === "fulfilled") { setLibrary(kept.value.items); skipped += kept.value.skipped; }
        else { setLibrary([]); failures.push(describe(kept.reason)); }
        if (drafts.status === "fulfilled") { setSamples(drafts.value.items); skipped += drafts.value.skipped; }
        else { setSamples([]); failures.push(describe(drafts.reason)); }
        setSkipped(skipped);
        if (failures.length) setError(failures.join(" · "));
      });
    if (model) Promise.all([apiJson<Inventory>(API + "/models/" + encodeURIComponent(model.id), { signal }),
      crypto.subtle.digest("SHA-256", model.bytes)])
      .then(([r, hash]) => {
        if (signal.aborted) return;
        if (Array.from(new Uint8Array(hash), n => n.toString(16).padStart(2, "0")).join("") !== r.sha256)
          throw new Error(t("当前画面与模型版本不一致，请重新打开模型"));
        setInventory(r);
      })
      .catch(e => { if (!signal.aborted) setError(describe(e)); });
    return () => ctl.abort();
  }, [model?.id, model?.bytes, t]);
  const open = (id: string) => void act(t("读取中…"), async () => load(await apiJson<Version>(API + "/versions/" + id)));
  const study = () => concept && void act(t("从概念图制样"), async () => {
    const result = await request<{ items: Version[] }>("/study", { concept, prompt: studyBrief });
    if (!result.items.length) throw new Error(t("材质烘焙未完成"));
    const drafts = result.items.filter(row => !library.some(saved => saved.id === row.id));
    setSamples(prev => [...drafts, ...prev.filter(row => !drafts.some(next => next.id === row.id))]);
    setFilter("");
    if (result.items.length === 1) load(result.items[0]);
    setNotice(t("材质样片") + " · " + result.items.length);
  });
  const build = (design: boolean) => void act(design ? t("设计并烘焙") : t("烘焙材质"), async () => {
    changed();
    let graph = source.trim() ? JSON.parse(source) : null;
    if (design) {
      const answer = await request<{ graph: object }>("/design", { prompt, graph, images, sources, surface });
      graph = answer.graph; setSource(format(graph));
    }
    if (!graph) throw new Error(t("请填写材质要求"));
    const next = await request<Version>("/bake", { name, prompt, graph, side, images, sources,
      surface: mesh ? surface : null, parent: version?.id });
    load(next);
  });
  const save = () => version && void act(t("保存中…"), async () => {
    const item = await apiJson<Version>(route(version.id, "accept"), post({}));
    setLibrary(prev => [item, ...prev.filter(p => p.id !== item.id)]);
    setSamples(prev => prev.filter(p => p.id !== item.id));
    setNotice(t("已保存"));
  });
  const apply = () => void act(t("生成预览"), async () => {
    changed(); setLocate(false);
    const result = await request<Edit>("/preview", { surface, scope, patch, slots, snapshot,
      versionId: slots.length && fresh ? version?.id : undefined });
    const bytes = await apiBytes(API + "/edits/" + result.id + "/glb");
    setInspection("standard"); setShowSample(false); setPreview({ result, bytes });
  });
  const pick = (channel: string) => void act(t("应用"), async () => {
    if (!version || !onPick) return;
    const bytes = await apiBytes(route(version.id, channel));
    await onPick(new File([bytes], channel + ".png", { type: "image/png" }),
      [version.name, labels[channel], version.id.slice(0, 8)].join(" · "));
    close();
  });
  const download = (path: string, filename: string) => void act(t("下载"), async () => {
    await saveModelFile(path, filename.replace(/[\\/:*?"<>|]/g, "_") + ".blend");
  });
  const changedPatch = (next: typeof patch) => { setPatch(next); changed(); };
  const keyOf = (r: Entry) => r.node + "/" + r.primitive;
  const show = (r: Entry) => [r.nodeName, r.materialName, "#" + keyOf(r)].filter(Boolean).join(" · ");
  const active = Boolean(busy);
  const matches = (item: Recipe) => item.name.toLocaleLowerCase().includes(filter.trim().toLocaleLowerCase());
  const studying = !!version?.swatch && fresh && showSample;
  const swatch = studying && <div className="mc-hero mc-swatch">
    <DaemonImage src={route(version.id, "swatch")} alt={t("材质样片")} />
    <span>{LIGHTING_PRESETS.studio.label}</span><span>{LIGHTING_PRESETS.soft.label}</span>
    {version.tile?.through && <span>{t("透光")}</span>}
  </div>;
  const history = inventory?.sourceHistory?.filter(row => !target ||
    row.surfaces.some(s => s.node === target.node && s.primitive === target.primitive));
  const card = (item: Recipe, row?: HistoryRow) =>
    <button type="button" key={row?.editId ?? item.id} className="mc-version" aria-pressed={version?.id === item.id}
      onClick={() => open(item.id)} disabled={active}>
      <DaemonImage src={route(item.id, row ? row.slots[0] : item.swatch ? "swatch" : Object.keys(item.files).find(k => k !== "blend")!)} alt="" />
      <span>{item.name}<small>{item.side}px · {item.id.slice(0, 8)}</small>
        {row && <small>{row.slots.map(k => labels[k]).join(" · ")}</small>}</span>
    </button>;
  return <Modal wide label={t("材质中心")} onClose={() => {
    if (busy) setError(t("任务进行中，请先停止或等待完成")); else close();
  }}>
    <div className="mc-window">
      <aside className="mc-library">
        <button className="btn btn-secondary has-icon" disabled={active} onClick={reset}><Plus className="i" />{t("新建材质")}</button>
        <input type="search" className="mc-filter" value={filter} placeholder={t("搜索材质")} aria-label={t("搜索材质")}
          onChange={e => setFilter(e.target.value)} />
        {samples.length > 0 && <>
          <h3>{t("待验收")} · {samples.length}</h3>
          {samples.filter(matches).map(item => card(item))}
        </>}
        {!!history?.length && <><h3>{t("材质源")} · {t("修改记录")}</h3>
          {history.map(row => card(row.version, row))}</>}
        {version?.parent && <button type="button" className="btn btn-quiet has-icon" disabled={active}
          onClick={() => open(version.parent!)}><RotateCcw className="i" />{t("打开上版材质")}</button>}
        <h3>{t("已保存的版本")}</h3>
        {skipped > 0 && <p role="alert">{t("跳过 {n} 条损坏记录", { n: skipped })}</p>}
        {!library.length && <p>{t("验收并保存后，可在其他工坊复用。")}</p>}
        {library.filter(matches).map(item => card(item))}
        {filter.trim() && ![...library, ...samples].some(matches) && <p>{t("没有匹配的材质")}</p>}
      </aside>
      <div className={model ? "mc-preview with-model" : "mc-preview"}>
        {model && <>
          {!studying && <div className="mc-line mc-toolbar">
            <small>{t("点击模型选择表面，拖动旋转")}</small>
            <select aria-label={t("质检视图")} value={inspection} onChange={e => {
              setInspectMap(false); setLocate(false); setInspection(e.target.value as SurfaceInspection);
            }}>
              <option value="standard">{t("标准")}</option>
              <option value="baseColor">{t("无光底色")}</option>
              <option value="clay">{t("中性灰检视")}</option>
              <option value="normals">{t("网格法线")}</option>
            </select>
            <select aria-label={t("检视灯光")} value={lighting} disabled={inspection === "baseColor" || inspection === "normals"}
              onChange={e => setLighting(e.target.value as LightingPreset)}>
              {(Object.keys(LIGHTING_PRESETS) as LightingPreset[]).map(k =>
                <option key={k} value={k}>{LIGHTING_PRESETS[k].label}</option>)}
            </select>
          </div>}
          <div className="mc-view">
            <Suspense fallback={null}><Viewer bytes={!original && preview ? preview.bytes : model.bytes} framingGroup={model.id}
              hideOverlayControls hidePartToolbar partSelectEnabled={false} clickPickEnabled={!active && !!inventory}
              lighting={lighting} inspection={inspection} highlightSurfaces={highlighted}
              onSelectSurface={(node, primitive) => {
                const entry = inventory?.surfaces.find(s => s.node === node && s.primitive === primitive);
                if (!entry) { setError(t("无法定位该表面，请重新打开模型")); return; }
                if (entry !== target) select(entry);
              }} onError={setError} /></Suspense>
            {swatch}
            {inspectMap && version && fresh && <button className="mc-zoom" type="button"
              aria-label={t("关闭")} onClick={() => setInspectMap(false)}>
              <DaemonImage src={route(version.id, selectedMap)} alt={labels[selectedMap]} />
            </button>}
          </div>
          {!studying && <div className="mc-line">
            <button className="btn btn-quiet" aria-pressed={!preview || original} disabled={!preview} onClick={() => { setInspectMap(false); setOriginal(true); }}>{t("修改前")}</button>
            <button className="btn btn-quiet" aria-pressed={!!preview && !original} disabled={!preview} onClick={() => { setInspectMap(false); setOriginal(false); }}>{t("本次预览")}</button>
            {preview && <small>{t("影响 {n} 处表面", { n: preview.result.affected.length })} · {preview.result.seconds.toFixed(2)}s</small>}
            {target && <button className="btn btn-quiet mc-right" aria-pressed={locate} onClick={() => setLocate(!locate)}>{t("高亮范围")}</button>}
          </div>}
          {inventory?.warnings?.map(w => <p role="alert" key={w}>{w}</p>)}
          {inventory?.snapshotEditId && <button className="btn btn-quiet has-icon" disabled={active}
            onClick={() => download(API + "/edits/" + inventory.snapshotEditId + "/blend", model.name)}>
            <Download className="i" />{t("下载当前模型的工程副本")}</button>}
        </>}
        {version && fresh && <>
          {!model && swatch}
          {version.swatch && <div className="mc-line">
            <button type="button" className="btn btn-quiet" aria-pressed={studying}
              onClick={() => { setShowSample(true); setInspectMap(false); }}>{t("材质样片")}</button>
            {model && <button type="button" className="btn btn-quiet" aria-pressed={!studying && !inspectMap}
              onClick={() => { setShowSample(false); setInspectMap(false); }}>{t("模型预览")}</button>}
            <small>{version.name}</small>
          </div>}
          {!model && !studying && <div className="mc-hero"><DaemonImage src={route(version.id, selectedMap)} alt={labels[selectedMap]} /></div>}
          <div className="mc-channels">{channels.map(slot =>
            <button type="button" key={slot} aria-pressed={!studying && slot === selectedMap && (!model || inspectMap)}
              onClick={() => { setShowSample(false); setInspectMap(!inspectMap || slot !== selectedMap); setMap(slot); }}>
              <DaemonImage src={route(version.id, slot)} alt={labels[slot]} />
              <span>{labels[slot]}</span><small>{version.reused.includes(slot) ? t("复用") : t("烘焙")}</small>
            </button>)}</div>
          <div className="mc-line"><small>{version.openedSnapshot ? t("已复用 Blender 快照") : t("Blender 源文件")} · {version.seconds.toFixed(2)}s</small>
            <button className="btn btn-quiet has-icon" disabled={active} onClick={() => download(route(version.id, "blend"), version.name)}>
              <Download className="i" />.blend</button>
            <button className="btn btn-secondary has-icon" disabled={active || saved} onClick={save}><Save className="i" />{saved ? t("已保存") : t("验收并保存")}</button>
            {onPick && compatible && !studying && <button className="btn btn-primary" disabled={active || !selectedMap} onClick={() => pick(selectedMap)}>
              {t("使用{channel}", { channel: labels[selectedMap] })}</button>}
          </div>
        </>}
        {fresh && !compatible && <p role="status">{t("独立 UV 的烘焙结果只能用于原表面")}</p>}
        {!model && !fresh && <div className="mc-empty"><Layers size={40} />
          <h3>{t("创建可编辑的 Blender 材质")}</h3><p>{t("描述材质或编辑节点。烘焙后可逐通道检查，确认后再保存。")}</p></div>}
      </div>
      <div className="mc-panel">
      <fieldset className="mc-editor" disabled={active}>
        <section>
          <h3>{t("从概念图制样")}</h3>
          <div className="mc-line mc-input">
            {concept && <DaemonImage src={API + "/images/" + concept} alt={t("概念图")} />}
            <button type="button" className="btn btn-secondary has-icon" onClick={() => conceptInput.current?.click()}>
              <Upload className="i" />{t("选择概念图")}</button>
            <input ref={conceptInput} hidden type="file" accept="image/png,image/jpeg,image/webp" onChange={e => {
              const file = e.target.files?.[0]; e.target.value = "";
              if (file) void act(t("正在加入图片"), async () => {
                setConcept(undefined);
                setConcept((await apiJson<{ id: string }>(API + "/images", { method: "POST", body: file })).id);
              });
            }} />
          </div>
          {concept && <>
            <textarea rows={2} value={studyBrief} aria-label={t("制样要求")} placeholder={t("描述需要制作或修改的材质")}
              onChange={e => setStudyBrief(e.target.value)} />
            <button type="button" className="btn btn-primary has-icon" onClick={study}><Sparkles className="i" />{t("生成材质样片")}</button>
          </>}
        </section>
        {model && <section>
          <h3>{t("目标表面")}</h3>
          <select aria-label={t("目标表面")} value={target ? keyOf(target) : ""} onChange={e => select(inventory?.surfaces.find(row => keyOf(row) === e.target.value))}>
            <option value="">{t("选择节点与图元")}</option>
            {inventory?.surfaces.map(r => <option key={keyOf(r)} value={keyOf(r)}>{show(r)}</option>)}
          </select>
          {target && <>
            <div className="mc-line">
              <button type="button" className="btn btn-quiet" aria-pressed={scope === "instance"} onClick={() => { setScope("instance"); changed(); }}>{t("仅此表面")}</button>
              <button type="button" className="btn btn-quiet" aria-pressed={scope === "shared"} disabled={!shared.length || mesh} onClick={() => { setScope("shared"); changed(); }}>{t("共享 · {n} 处", { n: shared.length })}</button>
            </div>
            {scope === "shared" && <details><summary>{t("影响范围")}</summary>{shared.map(s =>
              <p key={keyOf(s)}>{show(s)}{s.material !== target.material && " · " + t("变体")}</p>)}</details>}
            <label className="mc-row">{t("底色系数")}
              <input type="color" value={"#" + new Color().fromArray(patch.baseColorFactor ?? target.factors.baseColorFactor).getHexString()}
                onChange={e => changedPatch({ ...patch, baseColorFactor: [...new Color(e.target.value).toArray(),
                  (patch.baseColorFactor ?? target.factors.baseColorFactor)[3]] })} />
            </label>
            {(["roughnessFactor", "metallicFactor"] as const).map(k =>
              <label className="mc-row" key={k}>{k === "roughnessFactor" ? t("粗糙度") : t("金属度")}
                <input type="range" min={0} max={1} step={0.01} value={patch[k] ?? target.factors[k]}
                  onChange={e => changedPatch({ ...patch, [k]: e.target.valueAsNumber })} />
                <output>{(patch[k] ?? target.factors[k]).toFixed(2)}</output>
              </label>)}
            <label>{t("透明模式")}
              <select value={mode} onChange={e => {
                const alphaMode = e.target.value as Entry["factors"]["alphaMode"];
                const next: typeof patch = { ...patch, alphaMode };
                if (alphaMode !== "MASK") delete next.alphaCutoff;
                if (alphaMode === target.factors.alphaMode) delete next.alphaMode;
                changedPatch(next);
              }}>
                <option value="OPAQUE">{t("不透明")} · OPAQUE</option>
                <option value="MASK">{t("镂空")} · MASK</option>
                <option value="BLEND">{t("透明混合")} · BLEND</option>
              </select>
            </label>
            {mode && mode !== "OPAQUE" && <label className="mc-row">{t("不透明度")}
              <input type="range" min={0} max={1} step={.01} value={(patch.baseColorFactor ?? target.factors.baseColorFactor)[3]}
                onChange={e => changedPatch({ ...patch, baseColorFactor: [
                  ...(patch.baseColorFactor ?? target.factors.baseColorFactor).slice(0, 3), e.target.valueAsNumber] })} />
              <output>{(patch.baseColorFactor ?? target.factors.baseColorFactor)[3].toFixed(2)}</output>
            </label>}
            {mode === "MASK" && <label className="mc-line">{t("镂空阈值")}
              <NumField label={t("镂空阈值")} value={patch.alphaCutoff ?? target.factors.alphaCutoff} min={0}
                digits={5} trim step={.01} onChange={alphaCutoff => changedPatch({ ...patch, alphaCutoff })} />
            </label>}
            <button type="button" className="btn btn-quiet has-icon" disabled={!Object.keys(patch).length} onClick={() => changedPatch({})}>
              <RotateCcw className="i" />{t("恢复原参数")}</button>
          </>}
        </section>}
        <section>
          <h3>{t("材质源")}</h3>
          <input value={name} placeholder={t("材质名称")} aria-label={t("材质名称")} onChange={e => { setName(e.target.value); changed(); }} />
          <textarea rows={3} value={prompt} placeholder={t("描述需要制作或修改的材质")} aria-label={t("材质要求")}
            onChange={e => { setPrompt(e.target.value); changed(); }} />
          <div className="mc-line">
            <button type="button" className="btn btn-quiet has-icon" onClick={() => input.current?.click()}>
              <Upload className="i" />{t("原始纹理")}{images.length ? " · " + images.length : ""}</button>
            <input ref={input} hidden type="file" multiple accept="image/png,image/jpeg,image/webp" onChange={e => {
              const files = Array.from(e.target.files ?? []); e.target.value = "";
              if (files.length) void act(t("正在加入图片"), async () => {
                changed();
                for (const file of files) {
                  const { id } = await apiJson<{ id: string }>(API + "/images", { method: "POST", body: file });
                  setImages(list => [...new Set([...list, id])]);
                }
              });
            }} />
            <label className="mc-size"><input type="number" min="1" aria-label={t("贴图边长")} value={side || ""} onChange={e => { setSide(Number(e.target.value)); changed(); }} />px</label>
          </div>
          {target && surface && target.textures.length > 0 && <details>
            <summary>{t("使用表面原图")}</summary>
            <div className="mc-line">{target.textures.map(slot =>
              <button type="button" key={slot} className="btn btn-quiet has-icon"
                disabled={sources.some(s => s.slot === slot && sameSurface(s.surface, surface))}
                onClick={() => void act(t("正在加入图片"), async () => {
                  const { id } = await request<{ id: string }>("/extract", { surface, slot });
                  setImages(list => [...new Set([...list, id])]);
                  setSources(list => [...list, { surface, slot, imageId: id }]);
                  changed();
                })}><Plus className="i" />{labels[slot]}</button>)}</div>
          </details>}
          {images.map(id => <div className="mc-line mc-input" key={id}>
            <DaemonImage src={API + "/images/" + id} alt={t("原始纹理")} />
            <code title={id}>{id.slice(0, 12)}</code>
            {sources.filter(s => s.imageId === id).map(s => <small key={s.surface.assetId + "/" + s.surface.node + "/" + s.surface.primitive + "/" + s.slot}
              title={s.surface.assetId}>{labels[s.slot]} · #{s.surface.node}/{s.surface.primitive}</small>)}
            <button className="btn btn-quiet" onClick={() => {
              setImages(list => list.filter(k => k !== id));
              setSources(list => list.filter(s => s.imageId !== id)); changed();
            }}>{t("移除")}</button></div>)}
          {model && target && <label><input type="checkbox" checked={mesh} onChange={e => {
            setMesh(e.target.checked); if (e.target.checked) setScope("instance"); changed();
          }} /> {t("按此表面的独立 UV 烘焙")}</label>}
          <NodeControls source={source} labels={labels} onChange={graph => { setSource(format(graph)); changed(); }} />
          <details open={advanced} onToggle={e => setAdvanced(e.currentTarget.open)}><summary>{t("编辑节点")} · JSON</summary>
            <textarea className="mc-code" rows={9} aria-label={t("编辑节点")} spellCheck={false} value={source} onChange={e => { setSource(e.target.value); changed(); }} />
            <button type="button" className="btn btn-quiet" disabled={!source.trim()}
              onClick={() => void act(t("检查材质节点"), async () => {
                const next = await request<{ graph: object }>("/repair", { graph: JSON.parse(source), images });
                changed(); setSource(format(next.graph)); setNotice(t("节点接口已核对"));
              })}>{t("用 AI 校正节点接口")}</button>
          </details>
          <div className="mc-line">
            <button type="button" className="btn btn-secondary has-icon" disabled={!name.trim() || !prompt.trim() || (mesh && !surface)} onClick={() => build(true)}>
              <Sparkles className="i" />{t("设计并烘焙")}</button>
            <button type="button" className="btn btn-quiet" disabled={!source.trim() || !name.trim() || (mesh && !surface)} onClick={() => build(false)}>{t("烘焙材质")}</button>
          </div>
        </section>
        {model && target && <section>
          {fresh && compatible && <><h3>{t("替换通道")}</h3><p>{t("只换勾选的贴图，保留其余通道与 UV。")}</p>
            {channels.map(k => <label key={k}><input type="checkbox" checked={slots.includes(k)}
              onChange={e => { setSlots(e.target.checked ? [...slots, k] : slots.filter(v => v !== k)); changed(); }} /> {labels[k]}</label>)}</>}
        </section>}
      </fieldset>
      {model && target && <fieldset className="mc-actions" disabled={active}>
          <label><input type="checkbox" checked={snapshot} onChange={e => { setSnapshot(e.target.checked); changed(); }} /> {t("同步生成 Blender 工程副本")}</label>
          {!preview ? <button type="button" className="btn btn-primary" onClick={apply}
            disabled={(!slots.length && !Object.keys(patch).length) || (!!slots.length && (!fresh || !compatible))}>{t("生成预览")}</button> : <>
            {preview.result.warnings.map(w => <p key={w} role="alert">{w}</p>)}
            {preview.result.snapshot && <button type="button" className="btn btn-quiet has-icon"
              onClick={() => download(API + "/edits/" + preview.result.id + "/blend", copyName)}><Download className="i" />{t("工程副本")}</button>}
            <input aria-label={t("模型名称")} value={copyName} onChange={e => setCopyName(e.target.value)} />
            <button type="button" className="btn btn-primary has-icon"
              disabled={!copyName.trim() || original || inspectMap || locate || studying || inspection !== "standard"}
              onClick={() => void act(t("保存中…"), async () => {
                const response = await apiJson<{ asset: { id: string } }>(API + "/edits/" + preview.result.id + "/save", post({ name: copyName }));
                model.select(response.asset.id); close();
              })}><Save className="i" />{t("另存模型副本")}</button>
          </>}
      </fieldset>}
      </div>
    </div>
    {(busy || error || notice) && <div className="mc-status" role={error ? "alert" : "status"}>
      {busy && <span className="spinner sm is-spinning" />}{error || busy || notice}
      {operation && <button type="button" className="btn btn-secondary has-icon" onClick={() => {
        void operation.stop().catch(e => setError(describe(e)));
      }}><Square className="i" />{t("停止")}</button>}
    </div>}
  </Modal>;
}

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Box, Focus, Grid2X2, Layers3, LockKeyhole, RotateCcw, ScanEye, Sun, X } from "lucide-react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { EffectSource } from "../types";
import { apiBytes } from "../coreApi";
import { t, useT } from "../i18n";
import { frameOn, frameSequence } from "../effectThumb";
import { layerSpan, markerFrame, phaseStart, previewLength, type VfxGraph } from "../vfx";
import { kindLabel } from "../vfxLabels";
import { compiledEffect } from "../vfxCompiled";
import { FPS } from "../sceneLimits";
import { PlaybackControls, timecode } from "../Timeline";
import { messageOf } from "../useProduction";
import type { InterruptRequest } from "../workflow/types";
import type { ReviewClock } from "../workflow/reviewClock";
import { readEffect, travelAt, type EffectHeader } from "./effect";
import { daemonGas } from "./gas";
import { createEffectStage, NEUTRAL } from "./stage";
import { Popover } from "../workflow/Popover";
import { InspectionControls } from "./InspectionControls";
import { neutral, type Inspection } from "./output";
import "./reviewStage.css";

type Point = [number, number, number];
type View = { eye: Point; target: Point };
type Trial = {
  componentId: string; version: number; clip: string; components: string[]; previous: string[];
  lastDecision: string | null; camera?: View;
};
type ReviewIndex = {
  trial?: Trial;
  name: string;
  graph: Pick<VfxGraph, "design" | "layers">;
  upstream: string[];
  together: boolean;
};
type Screen = ReviewIndex & { bytes: ArrayBuffer; route: string };

function indexOfReview(bytes: ArrayBuffer, together: boolean) {
  const header = readEffect(bytes).header as EffectHeader & {review?: ReviewIndex};
  const review = header.review;
  if (!review || review.together !== together || !Array.isArray(review.upstream) || !Array.isArray(review.graph?.layers)) {
    throw new Error(t("特效审片数据无效，请重新加载"));
  }
  return review;
}

/** The render server resolves the pending question, checks the source and compiles it once.
 * Only names and timing go in the header, mesh data stays in the binary player tables. */
export async function loadReview(request: InterruptRequest, signal: AbortSignal): Promise<ReviewPlayer> {
  const route = `/workflow/runs/${encodeURIComponent(request.runId)}/vfx/${encodeURIComponent(request.interruptId)}`;
  const bytes = await apiBytes(route, {signal});
  return new ReviewPlayer({...indexOfReview(bytes, false), bytes, route}, request);
}

/** This draft is rendered from the parent checkpoint. It cannot change the library or answer a gate. */
export async function loadTrial(runId: string, component: string, clip: {version: number; src: string}, signal: AbortSignal) {
  const route = `/workflow/runs/${encodeURIComponent(runId)}/vfx-trial/${clip.version}?clip=${encodeURIComponent(clip.src)}`;
  const bytes = await apiBytes(route, {signal});
  const index = indexOfReview(bytes, false);
  const trial = index.trial;
  if (!trial || trial.componentId !== component || trial.version !== clip.version || trial.clip !== clip.src ||
      !trial.components.includes(component)) throw new Error(t("特效审片数据无效，请重新加载"));
  const player = new ReviewPlayer({...index, bytes, route}, {assetId: runId});
  player.pauseAt(0);
  return {player, trial};
}

type Reading = { inspection: Inspection; together: boolean; frame: number; playing: boolean; speed: number; loop: boolean; only: string | null };

/** The stage, layer list and transport read the same clock. No playhead or edit is sent back to the open scene. */
export class ReviewPlayer implements ReviewClock {
  readonly interruptId: string;
  get length() { return this.#length; }
  #length: number;
  readonly camera?: View;
  readonly frames: number[];
  readonly clip?: {version: number; count: number};
  readonly #listeners = new Set<() => void>();
  #state: Reading = { inspection: neutral, together: false, frame: 0, playing: true, speed: 1, loop: true, only: null };
  readonly library: boolean;
  #combined?: ArrayBuffer;
  get upstream() { return "upstream" in this.effect ? this.effect.upstream : []; }
  async bytes(together: boolean, signal: AbortSignal) {
    const source = this.effect;
    if (!("route" in source)) return compiledEffect(source.graph, source.color);
    if (!together) return source.bytes;
    if (this.#combined) return this.#combined;
    const bytes = await apiBytes(source.route + "?together=true", {signal});
    const index = indexOfReview(bytes, true);
    if (index.upstream.length !== source.upstream.length || index.upstream.some((k, i) => k !== source.upstream[i]))
      throw new Error(t("前置组件已改变，请重新加载"));
    this.#combined = bytes;
    return bytes;
  }
  constructor(readonly effect: EffectSource | Screen, source: InterruptRequest | { assetId: string }) {
    const request = "interruptId" in source ? source : undefined;
    this.library = !request;
    this.interruptId = "interruptId" in source ? source.interruptId : source.assetId;
    this.clip = request?.data?.clip as ReviewPlayer["clip"];
    // A recorded preview includes the final phase's tail, after the last emission.
    this.#length = this.clip?.count ?? previewLength(effect.graph.design);
    this.camera = "trial" in effect && effect.trial ? effect.trial.camera : request?.data?.camera as View | undefined;
    this.frames = (request?.data?.frames as number[] | undefined)?.filter(f => f >= 0 && f < this.length) ?? [];
  }
  useCompiledLength(count: number) {
    if (this.clip || this.length === count) return;
    this.#length = count;
    this.set({ frame: Math.min(count - 1, this.#state.frame) });
  }
  subscribe = (f: () => void) => { this.#listeners.add(f); return () => { this.#listeners.delete(f); }; };
  read = () => this.#state;
  set = (change: Partial<Reading>) => {
    this.#state = { ...this.#state, ...change };
    this.#listeners.forEach(notify => notify());
  };
  pauseAt = (frame = this.#state.frame) => {
    const to = Math.max(0, Math.min(this.length - 1, Math.round(frame)));
    this.set({ frame: to, playing: false });
    return to;
  };
  follow = (frame: number) => { this.pauseAt(frame); };
  focused = () => this.#state.only;
  togglePlay = () => {
    const { playing, frame } = this.#state;
    this.set({ playing: !playing, frame: !playing && frame === this.length - 1 ? 0 : frame });
  };
}

function useReading(player: ReviewPlayer) {
  return useSyncExternalStore(player.subscribe, player.read);
}

export function ReviewStage({ player, gap, plain }: {player: ReviewPlayer; gap: boolean; plain?: boolean}) {
  const t = useT();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [loaded, setLoaded] = useState(false);
  const [problem, setProblem] = useState("");
  const [light, setLight] = useState(NEUTRAL);
  const [grid, setGrid] = useState(false);
  const tools = useRef<{reset: () => void; lighting: (amount: number, ruled: boolean) => void} | null>(null);
  const { frame, only, speed, loop, playing, together, inspection } = useReading(player);
  const [anchor, showInspection] = useState<DOMRect>();
  const inspecting = inspection.channel !== neutral.channel || inspection.ev !== neutral.ev;

  useEffect(() => {
    if (!loaded || !playing) return;
    let raf = 0;
    const start = performance.now();
    const from = player.read().frame;
    const tick = (now: number) => {
      const time = from + Math.floor((now - start) * FPS * speed / 1000);
      if (!loop && time >= player.length) { player.pauseAt(player.length - 1); return; }
      const at = Math.min(player.length - 1, time % (player.length + (gap ? FPS / 2 : 0)));
      if (player.read().frame !== at) player.set({frame: at});
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [loaded, player, playing, speed, loop, gap]);

  useEffect(() => {
    const node = canvas.current!;
    let closed = false, failed = false, dispose: (() => void) | undefined;
    const controller = new AbortController();
    setLoaded(false);
    setProblem("");
    function fail(e: unknown) {
      if (closed || failed) return;
      failed = true;
      player.pauseAt();
      setProblem(messageOf(e));
      setLoaded(false);
    }
    async function open() {
      const data = await player.bytes(false, controller.signal);
      if (closed) return;
      const stage = createEffectStage(node, daemonGas, { eye: [0, 2, 6], target: [0, 1, 0], fov: 40, reach: 9, fps: FPS });
      dispose = () => stage.dispose();
      const showing = await stage.addEffect(data, { id: player.interruptId, x: 0, y: 0, z: 0, rotation: 0, scale: 1, startFrame: 0, intensity: 1, visible: true });
      if (closed) return;
      let header = showing.header!;
      player.useCompiledLength(header.total);
      const fitted = player.library && !player.camera ? frameSequence(stage, node, header.extent, header.total) : undefined;
      const view = player.camera ?? fitted;
      const [eye, aim] = view ? [view.eye, view.target] : frameOn(...header.extent);
      const control = stage.camera.clone();
      const orbit = new OrbitControls(control, node);
      const travel = new THREE.Vector3();
      // Keep one WebGL context and orbit. Disposing a stage deliberately loses its canvas context.
      let requested = false, replacing = false;
      async function change(joined: boolean) {
        replacing = true;
        failed = false;
        setProblem("");
        setLoaded(false);
        try {
          const bytes = await player.bytes(joined, controller.signal);
          if (closed) return;
          await stage.changeEffect(player.interruptId, bytes);
          if (closed) return;
          header = showing.header!;
          setLoaded(true);
        } catch (error) { fail(error); }
        finally {
          replacing = false;
          draw();
        }
      }
      function draw() {
        if (closed || replacing) return;
        const current = player.read();
        if (current.together !== requested) {
          requested = current.together;
          void change(requested);
          return;
        }
        if (failed) return;
        try {
          travelAt(header, current.frame, travel);
          stage.look(control.position.clone().add(travel).toArray(), orbit.target.clone().add(travel).toArray());
          stage.render(current.frame, { only: current.only, inspection: current.inspection });
        } catch (error) { fail(error); }
      }
      function resize() {
        const { clientWidth: w, clientHeight: h } = node;
        if (closed || failed || !w || !h) return;
        stage.setSize(w, h);
        // In the wipe viewer the stage fills the reference's frame at the original vertical field of view.
        const referenceAspect = plain ? control.aspect : (fitted?.aspect ?? 16 / 9);
        control.aspect = w / h;
        control.fov = stage.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(20)) * Math.max(1, referenceAspect / control.aspect)));
        stage.camera.updateProjectionMatrix();
        control.updateProjectionMatrix();
        draw();
      }
      function safelyResize() {
        try { resize(); } catch (error) { fail(error); }
      }
      const observer = new ResizeObserver(safelyResize);
      const unsubscribe = player.subscribe(draw);
      dispose = () => {
        unsubscribe();
        observer.disconnect();
        orbit.dispose();
        stage.dispose();
      };
      control.position.fromArray(eye);
      orbit.target.fromArray(aim);
      orbit.update();
      orbit.saveState();
      orbit.addEventListener("change", draw);
      tools.current = {
        reset: () => { orbit.reset(); draw(); },
        lighting: (amount, ruled) => { stage.light(amount); stage.rule(ruled); draw(); },
      };
      observer.observe(node);
      setLoaded(true);
      safelyResize();
    }
    void open().catch(fail);
    return () => { closed = true; controller.abort(); tools.current = null; dispose?.(); };
  }, [player, plain]);
  useEffect(() => { if (loaded) tools.current?.lighting(light, grid); }, [light, grid, loaded]);

  const viewing = player.effect.graph.layers.find(layer => layer.id === only);
  return <div className="fx-screen">
    <canvas ref={canvas} style={{visibility: loaded ? "visible" : "hidden"}} aria-label={t("可旋转的三维特效预览场景")} />
    {player.upstream.length > 0 && <button className="fx-context" type="button"
      aria-pressed={together} title={player.upstream.join(" · ")}
      onClick={() => player.set({together: !together, only: null, playing: false})}>
      <Layers3 size={14}/>{t("与前置组件同看")}<small>{player.upstream.length}</small>
    </button>}
    {problem ? <span role="alert" className="bad">{problem}</span> : !loaded && <span>{t("读取中…")}</span>}
    {!plain && <><div className="fx-screen-tools">
      <label><Sun size={15}/><input type="range" aria-label={t("舞台亮度")} min="-1" max="1" step="0.01" value={light}
        onChange={e => setLight(e.currentTarget.valueAsNumber)} /></label>
      <button type="button" aria-pressed={grid} title={t("网格")} aria-label={t("网格")} onClick={() => setGrid(!grid)}><Grid2X2 size={15} /></button>
      <button type="button" className="fx-inspect" aria-expanded={!!anchor} aria-haspopup="dialog"
        data-active={inspecting} aria-label={t("显示")} title={t("显示")}
        onClick={e => showInspection(anchor ? undefined : e.currentTarget.getBoundingClientRect())}><ScanEye size={15}/></button>
      <button type="button" title={t("恢复审片视角")} aria-label={t("恢复审片视角")}
        onClick={() => { player.set({inspection: neutral}); tools.current?.reset(); setLight(NEUTRAL); setGrid(false); }}><RotateCcw size={15}/></button>
    </div>
    {anchor && <Popover anchor={anchor} wide label={t("显示")} keep=".fx-inspect" onClose={() => showInspection(undefined)}>
      <InspectionControls view={inspection} onChange={next => player.set({inspection: next})}/>
    </Popover>}
    <div className="fx-screen-tag"><Box size={14}/>{viewing ? viewing.name : player.effect.name}</div>
    <output>F {String(frame).padStart(3,"0")}</output></>}
  </div>;
}

export function ReviewTimeline({player}: {player: ReviewPlayer}) {
  const t = useT();
  const { frame, playing, loop, speed } = useReading(player);
  const { length, effect } = player;
  const end = length - 1;
  const { design } = effect.graph;
  const at = (f: number) => (100 * f / Math.max(1, end)) + "%";
  const title = player.library ? t("时间轴") : t("草稿时间轴");
  return <section className="timeline fx-time" aria-label={title}>
    <header className="time-head">
      <h2>{title}</h2>
      {[.25,.5,1].map(value => <button type="button" key={value} aria-pressed={value === speed}
        className="btn btn-quiet" onClick={() => player.set({speed: value})}>{value}×</button>)}
      <PlaybackControls frame={frame} length={length} playing={playing} loop={loop} end={end}
        seek={player.pauseAt} togglePlay={player.togglePlay} toggleLoop={() => player.set({loop: !loop})} />
      <output className="timecode" aria-label={t("当前时间码")}>{timecode(frame)}
        <small> / {t("{s} s · {n} 帧", { s: (length / FPS).toFixed(2), n: String(length) })}</small></output>
    </header>
    <div className="fx-track">
      <div className="fx-phases">
        {design.phases.map(phase => <button type="button" key={phase.id} style={{ flex: phase.frames * phase.repeats }}
          title={phase.id} onClick={() => player.pauseAt(phaseStart(design, phase.id))}>{phase.id}</button>)}
        {length > previewLength(design) && <button type="button" style={{ flex: length - previewLength(design) }}
          title={t("余效")} onClick={() => player.pauseAt(previewLength(design))}>{t("余效")}</button>}
      </div>
      {player.frames.map(f => <i key={f} style={{left: at(f)}} />)}
      <input type="range" min={0} max={end} value={frame} step={1} aria-label={player.library ? t("预览进度") : t("草稿进度")}
        onChange={e => player.pauseAt(e.currentTarget.valueAsNumber)} />
    </div>
    <div className="fx-stops">
      {Object.keys(design.markers).map(id => {
        const f = markerFrame(design, id);
        return <button className="btn btn-quiet" type="button" key={id} aria-pressed={f === frame}
          onClick={() => player.pauseAt(f)}><span>F{f}</span>{id}</button>;
      })}
    </div>
  </section>;
}

export function ReviewLayers({ player, close }: {player: ReviewPlayer; close: () => void}) {
  const { frame, only } = useReading(player);
  const t = useT(), {graph} = player.effect;
  return <div className="fx-layers">
    <header><Layers3 size={16} /><strong>{player.library ? t("图层") : t("草稿图层")}</strong><span>{graph.layers.length}</span>
      <button className="mobile-close" type="button" aria-label={t("关闭检查器")} onClick={close}><X size={15}/></button></header>
    <button className="btn btn-secondary" type="button" disabled={!only} onClick={() => player.set({only: null})}>{t("显示全部图层")}</button>
    <div className="fx-layer-list">
      {graph.layers.map(layer => {
        const { start, length } = layerSpan(graph.design, layer);
        const phase = graph.design.phases.find(p => p.id === layer.phase)!;
        // Highlight the authored span. A particle emitted during it can still be visible afterwards.
        const from = phaseStart(graph.design, phase.id);
        const within = frame - from;
        const entered = within % phase.frames - (start - from);
        const active = layer.visible !== false && within >= 0 && within < phase.frames * phase.repeats &&
          entered >= 0 && entered < length;
        return <div key={layer.id} data-active={active} data-solo={only === layer.id}>
          <button type="button" className="fx-layer-label" title={layer.id} onClick={() => player.pauseAt(start)}>
            <strong>{layer.locked && <LockKeyhole size={11} />} {layer.name}</strong>
            <span>{kindLabel(layer.kind)} · F{start} – {start + length - 1}</span>
          </button>
          <button type="button" className="ibtn" disabled={layer.visible === false}
            aria-label={t("单独查看 {name}", {name: layer.name})} title={t("单独查看 {name}", {name: layer.name})}
            aria-pressed={only === layer.id} onClick={() => player.set({together: false, only: only === layer.id ? null : layer.id})}>
            <Focus size={15} />
          </button>
        </div>;
      })}
    </div>
  </div>;
}

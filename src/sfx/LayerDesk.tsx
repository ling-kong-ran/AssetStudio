import { useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";
import { AudioWaveform, ChevronDown, Headphones, Layers, MoveUpRight, Plus, Volume2, VolumeX, Waves, Zap } from "lucide-react";
import { formatFixed, formatNumber, useT } from "../i18n";
import { at, layerTone, lengthOf, type Heard, type SoundDesign, type SoundLayer } from "./model";
import { timeStep, useElementSize } from "./SfxStage";
import { usePlayback, type PlaybackStore } from "./useSfxPlayer";

const GLYPHS = { motion: MoveUpRight, sfx: AudioWaveform, vfx: Zap, note: Waves };
/** What makes the sound of a layer, in its colour. */
export function LayerGlyph({ source }: { source: string }) {
  const tone = layerTone(source), Glyph = GLYPHS[tone];
  return <Glyph className={`i sm layer-ic tone-${tone}`} aria-hidden="true" />;
}

const SHORTEST = 0.005; // s
const FLOOR = -48; // dB at the bottom of a clip
const POINTS = 48;
const LABEL = 48; // px a label of the ruler needs
const tidy = (seconds: number) => Number(Math.max(0, seconds).toFixed(3));
/** How loud a layer is over its length, as an outline; keys may lie anywhere, so theirs are drawn exactly. */
function outline(layer: SoundLayer): string {
  const keys = typeof layer.gain === "number" ? [] : layer.gain.map(([time]) => time);
  const times = [...new Set([...Array.from({ length: POINTS + 1 }, (_, i) => i / POINTS), ...keys])].sort((a, b) => a - b);
  const y = (u: number) => 100 - Math.max(0, Math.min(1, (at(layer.gain, u) - FLOOR) / (6 - FLOOR))) * 100;
  return `M0,100${times.map((u) => `L${(u * 100).toFixed(2)},${y(u).toFixed(2)}`).join("")}L100,100Z`;
}

/** Where a drag of a layer would leave it. In a sound that plays once, a layer ends with it; in a loop it runs on into the beginning. */
function dragged(layer: SoundLayer, design: SoundDesign, by: number, edge: boolean): SoundLayer {
  const start = layer.start ?? 0, length = lengthOf(layer, design.seconds);
  if (edge) return { ...layer, seconds: tidy(Math.min(design.loop ? design.seconds : design.seconds - start, Math.max(SHORTEST, length + by))) };
  const last = layer.seconds === undefined || design.loop ? design.seconds - SHORTEST : design.seconds - layer.seconds;
  return { ...layer, start: tidy(Math.min(last, Math.max(0, start + by))) };
}

/** The desk of the sound workshop: every layer of the design as a lane. A clip is moved to begin earlier or later and pulled
 * at its end to last longer; its shape is how loud the layer is over its length. */
export default function LayerDesk({ design, seconds, heard, active, muted, solo, selected, playback, playing, hint, collapsed, most, onCollapse, onSelect, onLayer, onMute, onSolo, onAdd, onLaneMenu }: {
  design: SoundDesign | null;
  /** Length of the time line: that of the sound, or of what still rings after it. */
  seconds: number;
  heard: Heard | null;
  active: string[];
  muted: string[];
  solo: string[];
  selected: string | null;
  playback: PlaybackStore;
  playing: boolean;
  hint: string;
  collapsed: boolean;
  /** Layers a sound can have. */
  most: number;
  onCollapse: (next: boolean) => void;
  onSelect: (name: string) => void;
  onLayer: (index: number, layer: SoundLayer) => void;
  onMute: (name: string) => void;
  onSolo: (name: string) => void;
  onAdd: (e: ReactMouseEvent) => void;
  onLaneMenu: (e: ReactMouseEvent, index: number) => void;
}) {
  const t = useT();
  const { progress } = usePlayback(playback);
  const layers = design?.layers ?? [];
  const total = Math.max(0.01, seconds);
  const tracks = useRef<HTMLDivElement>(null);
  useEffect(() => { void tracks.current?.querySelector(".is-selected .tl-head")?.scrollIntoView({ block: "nearest" }); }, [selected]);
  const [ruler, { w }] = useElementSize<HTMLDivElement>({ w: 700, h: 24 });
  const ticks = useMemo(() => {
    const step = timeStep(total, w, 70);
    return Array.from({ length: Math.floor(total / step + 1e-6) + 1 }, (_, i) => ({ share: (i * step) / total, label: `${formatFixed(i * step, step < 0.1 ? 2 : step < 1 ? 1 : 0)} s` }));
  }, [total, w]);
  return (
    <section className={"plate sfx-desk" + (collapsed ? " is-collapsed" : "")} aria-label={t("图层")}>
      <div className="tl-bar">
        <button type="button" className="ibtn cmp" aria-expanded={!collapsed} aria-label={collapsed ? t("展开图层") : t("收起图层")} title={collapsed ? t("展开图层") : t("收起图层")} onClick={() => onCollapse(!collapsed)}>
          <ChevronDown className={"i disc" + (collapsed ? " is-closed" : "")} />
        </button>
        <Layers className="i sm sfx-desk-ic" aria-hidden="true" />
        <span className="plate-title">{t("图层")}</span>
        <span className="plate-sub num">{active.length < layers.length ? `${active.length}/${layers.length}` : layers.length}</span>
        <button type="button" className="btn btn-quiet has-icon" disabled={!design || layers.length >= most} title={layers.length >= most ? t("一个声音最多 {n} 层", { n: most }) : undefined} onClick={onAdd}>
          <Plus className="i sm" />{t("加一层")}
        </button>
        <span className="sfx-desk-hint trunc" role="status" title={hint}>{hint}</span>
      </div>
      {!collapsed && design && (
        <div className="sfx-tracks" ref={tracks}>
          <div className={"sfx-tracks-in" + (layers.length < 4 ? " is-few" : "")}>
            <div className="tl-ruler sfx-corner num">{formatFixed(design.seconds, 2)} s</div>
            <div className="tl-ruler sfx-ruler" ref={ruler}>
              {ticks.map((tick) => (
                <span key={tick.share}>
                  <span className="tk maj" style={{ left: `${tick.share * 100}%` }} />
                  {(1 - tick.share) * w > LABEL && <span className="lb" style={{ left: `${tick.share * 100}%` }}>{tick.label}</span>}
                </span>
              ))}
            </div>
            {layers.map((layer, i) => {
              const off = !active.includes(layer.name), quiet = muted.includes(layer.name), alone = solo.includes(layer.name), level = heard?.layers[layer.name];
              return (
                <div key={i} className={"sfx-track" + (off ? " is-off" : "") + (selected === layer.name ? " is-selected" : "")} onContextMenu={(e) => onLaneMenu(e, i)}>
                  <div className={`tl-head tone-${layerTone(layer.source.type)}`}>
                    <LayerGlyph source={layer.source.type} />
                    <button type="button" className="txt" aria-pressed={selected === layer.name} onClick={() => onSelect(layer.name)} title={layer.name}>
                      <span className="t">{layer.name}</span>
                      {level && <span className="s num" title={t("这一层单独的响度")}>{formatNumber(level.loudness, { maximumFractionDigits: 0 })}</span>}
                    </button>
                    <span className="trail">
                      <button type="button" className={"ibtn cmp" + (quiet ? " is-on" : "")} aria-pressed={quiet} aria-label={t("静音「{name}」", { name: layer.name })} title={t("静音，只影响试听")} onClick={() => onMute(layer.name)}>
                        {quiet ? <VolumeX className="i sm" /> : <Volume2 className="i sm" />}
                      </button>
                      <button type="button" className={"ibtn cmp" + (alone ? " is-on" : "")} aria-pressed={alone} aria-label={t("只听「{name}」", { name: layer.name })} title={t("只听这一层，只影响试听")} onClick={() => onSolo(layer.name)}>
                        <Headphones className="i sm" />
                      </button>
                    </span>
                  </div>
                  <Lane layer={layer} design={design} total={total} ticks={ticks.map((tick) => tick.share)} selected={selected === layer.name} onSelect={() => onSelect(layer.name)} onLayer={(next) => onLayer(i, next)} />
                </div>
              );
            })}
            {(playing || progress > 0) && <div className="sfx-heads"><span className="playhead" style={{ left: `${progress * 100}%` }} /></div>}
          </div>
        </div>
      )}
    </section>
  );
}

function Lane({ layer, design, total, ticks, selected, onSelect, onLayer }: {
  layer: SoundLayer; design: SoundDesign; total: number; ticks: number[]; selected: boolean; onSelect: () => void; onLayer: (layer: SoundLayer) => void;
}) {
  const t = useT();
  const [moved, setMoved] = useState<SoundLayer | null>(null);
  const shown = moved ?? layer, start = shown.start ?? 0, length = lengthOf(shown, design.seconds), end = start + length;
  const pull = (e: ReactPointerEvent<HTMLElement>, edge: boolean) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    onSelect();
    const lane = e.currentTarget.closest(".tl-lane")!, clip = e.currentTarget.closest<HTMLElement>(".clip")!, perPixel = total / Math.max(1, lane.getBoundingClientRect().width), from = e.clientX;
    clip.focus({ preventScroll: true });
    let next: SoundLayer | null = null;
    const move = (ev: PointerEvent) => {
      const step = ev.shiftKey ? 0.001 : 0.005, by = Math.round(((ev.clientX - from) * perPixel) / step) * step;
      if (!next && Math.abs(ev.clientX - from) < 3) return;
      next = dragged(layer, design, by, edge);
      setMoved(next);
    };
    const done = (ev: PointerEvent) => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", done);
      window.removeEventListener("pointercancel", done);
      setMoved(null);
      if (next && ev.type === "pointerup") onLayer(next);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", done);
    window.addEventListener("pointercancel", done);
  };
  const keyed = (e: ReactKeyboardEvent) => {
    const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!by) return;
    e.preventDefault();
    onLayer(dragged(layer, design, by * (e.shiftKey ? 0.001 : 0.01), e.altKey));
  };
  const place = `${formatFixed(start, 3)}–${formatFixed(end, 3)} s`;
  const piece = (from: number, to: number, first: boolean) => (
    <div key={from} className={`clip tone-${layerTone(layer.source.type)}` + (selected ? " is-selected" : "") + (moved ? " is-moving" : "")} style={{ left: `${(from / total) * 100}%`, width: `${((to - from) / total) * 100}%`, right: "auto" }}
      {...(first ? {
        role: "slider", tabIndex: 0, "aria-label": t("「{name}」的开始时间", { name: layer.name }), "aria-valuemin": 0, "aria-valuemax": design.seconds, "aria-valuenow": start, "aria-valuetext": place,
        title: t("{place} · 拖动改变开始时间，拖右边改变长度", { place }), onKeyDown: keyed,
      } : { "aria-hidden": true })}
      onPointerDown={(e) => pull(e, false)}>
      {/* The outline spans the whole layer; a piece shows its part. */}
      <svg className="shape" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" style={{ left: `${first ? 0 : -((design.seconds - start) / (to - from)) * 100}%`, width: `${(length / (to - from)) * 100}%` }}>
        <path d={outline(shown)} />
      </svg>
      {first && shown.source.events?.map((event, i) => <i key={i} className="hit" style={{ left: `${(event.t / (to - from)) * 100}%` }} />)}
      {moved && first && <span className="cs num">{place}</span>}
      {(first ? end <= design.seconds : true) && <span className="edge" onPointerDown={(e) => pull(e, true)} />}
    </div>
  );
  return (
    <div className="tl-lane" onPointerDown={onSelect}>
      {ticks.map((share) => <span key={share} className="sfx-gridline" style={{ left: `${share * 100}%` }} />)}
      {total > design.seconds + 0.02 && <span className="sfx-after" style={{ left: `${(design.seconds / total) * 100}%` }} title={t("声音到这里结束，后面是余音")} />}
      {piece(start, Math.min(end, design.seconds), true)}
      {design.loop && end > design.seconds + 1e-6 && piece(0, end - design.seconds, false)}
    </div>
  );
}

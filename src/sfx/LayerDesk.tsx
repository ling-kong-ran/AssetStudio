import { useMemo, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";
import { ChevronDown, Headphones, Layers, Volume2, VolumeX } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { layerTone, roleLabel, sampleBipolarMiniPath, type LayerInfo, type LayerOverride, type LayerOverrides } from "./model";
import { LayerGlyph } from "./LayerGlyph";
import { usePlayback, type PlaybackStore } from "./useSfxPlayer";

/**
 * The desk of the SFX workshop: the layers of the rendered sound as lanes in the timeline grammar (SPEC §11).
 * The lanes come from the sound itself (a recipe's voices or the library sources a layering picked); each clip
 * is dragged (or moved with the arrow keys) to shift that layer, and re-rendering applies the change.
 */
export default function LayerDesk({
  layers,
  overrides,
  solo,
  effective,
  totalDurationMs,
  playback,
  isPlaying,
  draggingLayer,
  hint,
  collapsed,
  onCollapse,
  onClipPointerDown,
  onOffset,
  onToggleMute,
  onToggleSolo,
  onRulerMenu,
  onLaneMenu,
}: {
  layers: LayerInfo[];
  overrides: LayerOverrides;
  solo: Record<string, boolean>;
  effective: LayerOverrides;
  totalDurationMs: number;
  playback: PlaybackStore;
  isPlaying: boolean;
  draggingLayer: string | null;
  hint: string;
  collapsed: boolean;
  onCollapse: (next: boolean) => void;
  onClipPointerDown: (role: string, e: ReactPointerEvent<HTMLDivElement>) => void;
  onOffset: (role: string, offsetMs: number) => void;
  onToggleMute: (role: string) => void;
  onToggleSolo: (role: string) => void;
  onRulerMenu: (e: ReactMouseEvent<HTMLDivElement>, ms: number) => void;
  onLaneMenu: (e: ReactMouseEvent<HTMLDivElement>, role: string, lane: HTMLElement | null) => void;
}) {
  const t = useT();
  const { progress: playProgress } = usePlayback(playback);
  const showPlayhead = isPlaying || playProgress > 0;
  const activeCount = layers.filter((l) => effective[l.role]?.enabled !== false).length;

  // Ruler marks on real millisecond boundaries.
  const ticks = useMemo(() => {
    const stepMs = totalDurationMs <= 500 ? 100 : totalDurationMs <= 1600 ? 250 : totalDurationMs <= 3200 ? 500 : 1000;
    const list: Array<{ ms: number; pct: number; major: boolean }> = [];
    for (let ms = 0; ms <= totalDurationMs; ms += stepMs / 2) {
      list.push({ ms, pct: (ms / totalDurationMs) * 100, major: ms % stepMs === 0 });
    }
    return list;
  }, [totalDurationMs]);

  return (
    <section className={"plate sfx-desk" + (collapsed ? " is-collapsed" : "")} aria-label={t("分层时间轴混音器")}>
      <div className="tl-bar">
        <button type="button" className="ibtn cmp" aria-expanded={!collapsed}
          aria-label={collapsed ? t("展开分层") : t("收起分层")} title={collapsed ? t("展开分层") : t("收起分层")}
          onClick={() => onCollapse(!collapsed)}>
          <ChevronDown className={"i disc" + (collapsed ? " is-closed" : "")} />
        </button>
        <Layers className="i sm sfx-desk-ic" aria-hidden="true" />
        <span className="plate-title">{t("分层混音")}</span>
        <span className="plate-sub num">{activeCount}/{layers.length}</span>
        <span className="sfx-desk-hint trunc" role="status" title={hint}>{hint}</span>
      </div>
      {!collapsed && layers.length > 0 && (
        <div className="tline sfx-tline">
          <div className="tl-heads">
            <div className="tl-ruler">{t("{n} 层 · {ms} ms", { n: layers.length, ms: totalDurationMs })}</div>
            {layers.map((l, i) => {
              const o = overrides[l.role];
              const muted = o?.enabled === false;
              const label = roleLabel(l.role);
              return (
                <div key={l.role} className={`tl-head tone-${layerTone(i)}` + (effective[l.role]?.enabled === false ? " is-off" : "")}>
                  <LayerGlyph tone={layerTone(i)} />
                  <span className="txt">
                    <span className="t">{label}</span>
                    <span className="s num">{formatNumber(o?.gainDb ?? 0, { signDisplay: "exceptZero", maximumFractionDigits: 1 })} dB</span>
                  </span>
                  <span className="trail">
                    <button type="button" className={"ibtn cmp" + (muted ? " is-on" : "")} aria-pressed={muted}
                      aria-label={t("静音{layer}", { layer: label })} title={t("静音{layer}", { layer: label })}
                      onClick={() => onToggleMute(l.role)}>
                      {muted ? <VolumeX className="i sm" /> : <Volume2 className="i sm" />}
                    </button>
                    <button type="button" className={"ibtn cmp" + (solo[l.role] ? " is-on" : "")} aria-pressed={Boolean(solo[l.role])}
                      aria-label={t("独奏{layer}", { layer: label })} title={t("独奏{layer}", { layer: label })}
                      onClick={() => onToggleSolo(l.role)}>
                      <Headphones className="i sm" />
                    </button>
                  </span>
                </div>
              );
            })}
          </div>
          <div className="tl-lanes">
            <div className="tl-ruler" onContextMenu={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
              onRulerMenu(e, Math.round(ratio * totalDurationMs));
            }}>
              {ticks.map((tk) => (
                <span key={tk.ms}>
                  <span className={"tk" + (tk.major ? " maj" : "")} style={{ left: `${tk.pct}%` }} />
                  {tk.major && tk.pct < 94 && <span className="lb" style={{ left: `${tk.pct}%` }}>{formatNumber(tk.ms)} ms</span>}
                </span>
              ))}
            </div>
            {layers.map((l, i) => (
              <Lane
                key={l.role}
                layer={l}
                index={i}
                override={overrides[l.role]}
                active={effective[l.role]?.enabled !== false}
                totalDurationMs={totalDurationMs}
                dragging={draggingLayer === l.role}
                ticks={ticks}
                onPointerDown={(e) => onClipPointerDown(l.role, e)}
                onOffset={(ms) => onOffset(l.role, ms)}
                onMenu={(e, lane) => onLaneMenu(e, l.role, lane)}
              />
            ))}
            {showPlayhead && <span className="playhead" style={{ left: `${playProgress * 100}%` }} />}
          </div>
        </div>
      )}
    </section>
  );
}

function Lane({
  layer,
  index,
  override,
  active,
  totalDurationMs,
  dragging,
  ticks,
  onPointerDown,
  onOffset,
  onMenu,
}: {
  layer: LayerInfo;
  index: number;
  override?: LayerOverride;
  active: boolean;
  totalDurationMs: number;
  dragging: boolean;
  ticks: Array<{ ms: number; pct: number; major: boolean }>;
  onPointerDown: (e: ReactPointerEvent<HTMLDivElement>) => void;
  onOffset: (ms: number) => void;
  onMenu: (e: ReactMouseEvent<HTMLDivElement>, lane: HTMLElement | null) => void;
}) {
  const t = useT();
  const tone = layerTone(index);
  const label = roleLabel(layer.role);
  const offset = Math.round(override?.offsetMs ?? 0);
  // The stored waveform spans the whole sound, so the clip spans it too; a user offset slides it.
  const leftPct = Math.max(-50, Math.min(86, (offset / totalDurationMs) * 100));
  const wavePath = sampleBipolarMiniPath(layer.waveform, 10 ** ((override?.gainDb ?? 0) / 20));
  return (
    <div className={"tl-lane" + (active ? "" : " is-off")} onContextMenu={(e) => onMenu(e, e.currentTarget)}>
      {ticks.filter((tk) => tk.major).map((tk) => <span key={tk.ms} className="sfx-gridline" style={{ left: `${tk.pct}%` }} />)}
      <div
        className={`clip tone-${tone}` + (dragging ? " is-selected" : "")}
        style={{ left: `${Math.max(0, leftPct)}%`, width: `${100 - Math.max(0, leftPct)}%`, right: "auto" }}
        onPointerDown={onPointerDown}
        title={layer.source ? t("{layer} · {source} · 拖动微调起点，重新生成后生效", { layer: label, source: layer.source })
          : t("{layer} · 拖动微调起点，重新生成后生效", { layer: label })}
        role="slider"
        tabIndex={0}
        aria-label={t("{layer}偏移（毫秒）", { layer: label })}
        aria-valuemin={-200}
        aria-valuemax={400}
        aria-valuenow={offset}
        onKeyDown={(e) => {
          if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
          e.preventDefault();
          const delta = (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 1 : 10);
          onOffset(Math.max(-200, Math.min(400, offset + delta)));
        }}
      >
        <LayerGlyph tone={tone} />
        <span className="ct">{label}</span>
        <span className="cs">{offset ? `${formatNumber(offset, { signDisplay: "exceptZero" })} ms` : ""}</span>
        {wavePath && (
          <svg className="wave" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <path d={wavePath} />
          </svg>
        )}
      </div>
    </div>
  );
}

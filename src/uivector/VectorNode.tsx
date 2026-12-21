import type { CSSProperties, MouseEvent as ReactMouseEvent } from "react";
import { flexAlign, flexJustify, padToCss, radialSectorPath, rarityStroke, resolveTok, type UiArtboard, type UiNode } from "./model";

export interface VectorNodeEnv {
  ab: UiArtboard;
  tokens: Record<string, string | number>;
  icons: Record<string, string>;
  selectedNodeId: string | null;
  onSelect: (ab: UiArtboard, node: UiNode) => void;
  onMenu: (e: ReactMouseEvent, node: UiNode, ab: UiArtboard) => void;
  /** A click on a radial slice makes it the active one. */
  onPickSlice: (ab: UiArtboard, node: UiNode, index: number) => void;
}

/**
 * Recursive renderer of the vector AST. Everything inside an artboard is the user's game UI: its colours come
 * from the document's design tokens (with the user-content fallbacks below), never from the app's chrome tokens.
 */
export default function VectorNode({ node, env, absolute = false }: { node: UiNode; env: VectorNodeEnv; absolute?: boolean }) {
  const { ab, tokens, icons } = env;
  const isSel = env.selectedNodeId === node.id;
  const cls = `uiv-node${isSel ? " is-selected" : ""}`;
  const onSelectNode = (e: ReactMouseEvent) => {
    e.stopPropagation();
    env.onSelect(ab, node);
  };
  const onCtxNode = (e: ReactMouseEvent) => env.onMenu(e, node, ab);

  const commonStyle: CSSProperties = {
    ...(absolute ? { position: "absolute", top: node.y ?? 0, left: node.x ?? 0 } : {}),
    opacity: node.opacity !== undefined ? node.opacity : undefined,
    flex: node.flex ? `${node.flex} 1 0%` : undefined,
    width: typeof node.width === "number" ? `${node.width}px` : typeof node.width === "string" ? node.width : undefined,
    height: typeof node.height === "number" ? `${node.height}px` : typeof node.height === "string" ? node.height : undefined,
  };

  if (node.type === "frame") {
    const fill = resolveTok(node.fill, tokens, "transparent");
    const stroke = resolveTok(node.stroke, tokens, "none");
    const sw = node.strokeWidth ?? 0;
    const rad = resolveTok(node.radius, tokens, "0px");
    const isRow = node.layout === "horizontal";
    const isAbs = node.layout === "absolute";
    return (
      <div
        className={cls}
        style={{
          ...commonStyle,
          display: isAbs ? "block" : "flex",
          position: absolute ? "absolute" : isAbs ? "relative" : undefined,
          flexDirection: isRow ? "row" : "column",
          alignItems: flexAlign(node.align),
          justifyContent: flexJustify(node.justify),
          gap: node.gap !== undefined ? `${node.gap}px` : undefined,
          padding: padToCss(node.padding),
          background: fill === "none" ? "transparent" : fill,
          border: stroke && stroke !== "none" && sw > 0 ? `${sw}px solid ${stroke}` : undefined,
          borderRadius: rad,
          backdropFilter: node.blur ? `blur(${node.blur}px)` : undefined,
          WebkitBackdropFilter: node.blur ? `blur(${node.blur}px)` : undefined,
          minWidth: 0,
          minHeight: 0,
        }}
        onClick={onSelectNode}
        onContextMenu={onCtxNode}
        data-node-id={node.id}
      >
        {(node.children ?? []).map((ch) => <VectorNode key={ch.id} node={ch} env={env} absolute={isAbs} />)}
      </div>
    );
  }

  if (node.type === "text") {
    const color = resolveTok(node.color, tokens, "#ECF1F8");
    const ff = resolveTok(node.mono ? "$monoFont" : "$fontFamily", tokens, "sans-serif");
    return (
      <div
        className={cls}
        onClick={onSelectNode}
        onContextMenu={onCtxNode}
        style={{
          ...commonStyle,
          color,
          fontFamily: ff,
          fontSize: `${node.fontSize ?? 12}px`,
          fontWeight: node.fontWeight ?? 500,
          lineHeight: 1.35,
          whiteSpace: "nowrap",
          fontVariantNumeric: node.mono ? "tabular-nums" : undefined,
        }}
      >
        {node.text ?? ""}
      </div>
    );
  }

  if (node.type === "path") {
    const sz = node.size ?? 20;
    const d = node.d || icons[node.icon ?? ""] || icons.diamond || "";
    const fill = resolveTok(node.fill, tokens, "#E8DFC8");
    return (
      <svg className={cls} onClick={onSelectNode} onContextMenu={onCtxNode} width={sz} height={sz} viewBox="0 0 24 24"
        style={{ ...commonStyle, flexShrink: 0, display: "block" }}>
        <path d={d} fill={fill} />
      </svg>
    );
  }

  if (node.type === "progress") {
    const val = node.value ?? 75;
    const mx = Math.max(1, node.max ?? 100);
    const pct = Math.max(0, Math.min(100, (val / mx) * 100));
    const barH = node.height && typeof node.height === "number" ? node.height : 10;
    const fill = resolveTok(node.fill, tokens, "#58C88A");
    const track = resolveTok(node.trackFill, tokens, "rgba(255,255,255,0.09)");
    const textCol = resolveTok("$text", tokens, "#ECF1F8");
    const muted = resolveTok("$textMuted", tokens, "#8B98AB");
    return (
      <div className={cls} onClick={onSelectNode} onContextMenu={onCtxNode}
        style={{ ...commonStyle, height: "auto", display: "flex", flexDirection: "column", gap: 4, minWidth: 72 }}>
        {(node.label || node.showText) && (
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, lineHeight: 1.1 }}>
            <span style={{ color: muted, fontWeight: 600 }}>{node.label}</span>
            {node.showText && (
              <span style={{ color: textCol, fontWeight: 700, fontFamily: "ui-monospace, monospace" }}>
                {Math.round(val)}/{Math.round(mx)}
              </span>
            )}
          </div>
        )}
        <div style={{ width: "100%", height: barH, borderRadius: barH / 2, background: track, overflow: "hidden" }}>
          <div style={{ width: `${pct}%`, height: "100%", borderRadius: barH / 2, background: fill }} />
        </div>
      </div>
    );
  }

  if (node.type === "radial") {
    const sz = node.size ?? 280;
    const cx = sz / 2;
    const cy = sz / 2;
    const rIn = node.innerRadius ?? sz * 0.2;
    const rOut = node.outerRadius ?? sz * 0.46;
    const slices = node.slices ?? [];
    const n = Math.max(1, slices.length);
    const activeIdx = node.activeIndex ?? 0;
    const gapRad = 0.04;
    const surf = resolveTok("$surfaceAlt", tokens, "#1A2230");
    const accent = resolveTok("$accent", tokens, "#E8DFC8");
    const accentSoft = resolveTok("$accentSoft", tokens, "rgba(232,223,200,0.18)");
    const border = resolveTok("$borderStrong", tokens, "rgba(218,228,242,0.34)");
    const textCol = resolveTok("$text", tokens, "#ECF1F8");
    const muted = resolveTok("$textMuted", tokens, "#8B98AB");
    return (
      <svg className={cls} onClick={onSelectNode} onContextMenu={onCtxNode} width={sz} height={sz} viewBox={`0 0 ${sz} ${sz}`}
        style={{ ...commonStyle, flexShrink: 0, display: "block" }}>
        {slices.map((sl, idx) => {
          const a0 = -Math.PI / 2 + (2 * Math.PI * idx) / n - Math.PI / n + gapRad / 2;
          const a1 = -Math.PI / 2 + (2 * Math.PI * (idx + 1)) / n - Math.PI / n - gapRad / 2;
          const isAct = idx === activeIdx;
          const mid = (a0 + a1) / 2;
          const mr = (rIn + rOut) / 2;
          const ix = cx + mr * Math.cos(mid);
          const iy = cy + mr * Math.sin(mid);
          const icoD = icons[sl.icon ?? ""] || icons.diamond || "";
          return (
            <g key={`${node.id}_sl_${idx}`} style={{ cursor: "pointer" }}
              onClick={(e) => {
                e.stopPropagation();
                env.onPickSlice(ab, node, idx);
              }}>
              <path d={radialSectorPath(cx, cy, rIn, rOut, a0, a1)} fill={isAct ? accentSoft : surf} stroke={isAct ? accent : border} strokeWidth={isAct ? 2 : 1} />
              <g transform={`translate(${(ix - 10).toFixed(1)},${(iy - 14).toFixed(1)}) scale(0.84)`}>
                <path d={icoD} fill={isAct ? accent : textCol} />
              </g>
              <text x={ix} y={iy + 16} textAnchor="middle" fill={isAct ? accent : muted} fontSize={10} fontWeight={isAct ? 700 : 600}>
                {sl.label}
              </text>
            </g>
          );
        })}
        <circle cx={cx} cy={cy} r={rIn - 4} fill={surf} stroke={border} strokeWidth={1} />
        <text x={cx} y={cy - 2} textAnchor="middle" fill={textCol} fontSize={14} fontWeight={800}>{node.centerTitle ?? ""}</text>
        <text x={cx} y={cy + 14} textAnchor="middle" fill={accent} fontSize={10} fontWeight={600}>{node.centerSubtitle ?? ""}</text>
      </svg>
    );
  }

  if (node.type === "slot_grid") {
    const cols = Math.max(1, node.columns ?? 4);
    const rows = Math.max(1, node.rows ?? 1);
    const ss = node.slotSize ?? 60;
    const gap = node.gap ?? 6;
    const cellMap = new Map((node.cells ?? []).map((c) => [c.index, c]));
    const surf = resolveTok("$surfaceAlt", tokens, "#1A2230");
    const accent = resolveTok("$accent", tokens, "#E8DFC8");
    const accentSoft = resolveTok("$accentSoft", tokens, "rgba(232,223,200,0.16)");
    const border = resolveTok("$border", tokens, "rgba(186,204,228,0.16)");
    const textCol = resolveTok("$text", tokens, "#ECF1F8");
    const muted = resolveTok("$textMuted", tokens, "#8B98AB");
    return (
      <div className={cls} onClick={onSelectNode} onContextMenu={onCtxNode}
        style={{
          ...commonStyle,
          display: "grid",
          gridTemplateColumns: `repeat(${cols}, ${ss}px)`,
          gridTemplateRows: `repeat(${rows}, ${ss}px)`,
          gap: `${gap}px`,
          flexShrink: 0,
        }}>
        {Array.from({ length: cols * rows }).map((_, idx) => {
          const cell = cellMap.get(idx);
          const isAct = Boolean(cell?.active);
          const icoD = cell?.icon ? icons[cell.icon] : undefined;
          const strokeCol = isAct ? accent : rarityStroke(cell?.rarity, border);
          return (
            <div key={idx} style={{
              position: "relative",
              borderRadius: 5,
              background: isAct ? accentSoft : surf,
              border: `${isAct ? 1.5 : 1}px solid ${strokeCol}`,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              gap: 3,
              overflow: "hidden",
            }}>
              {icoD && (
                <svg width={22} height={22} viewBox="0 0 24 24">
                  <path d={icoD} fill={isAct ? accent : textCol} />
                </svg>
              )}
              {cell?.label && <span style={{ fontSize: 10.5, color: isAct ? accent : muted, fontWeight: 600 }}>{cell.label}</span>}
              {cell?.qty !== undefined && (
                <span style={{ position: "absolute", top: 3, right: 4, fontSize: 10.5, fontWeight: 700, fontFamily: "ui-monospace, monospace", color: accent }}>
                  ×{cell.qty}
                </span>
              )}
            </div>
          );
        })}
      </div>
    );
  }

  const fill = resolveTok(node.fill, tokens, "$surfaceAlt");
  const stroke = resolveTok(node.stroke, tokens, "$border");
  return (
    <div className={cls} onClick={onSelectNode} onContextMenu={onCtxNode}
      style={{
        ...commonStyle,
        background: fill,
        border: node.strokeWidth ? `${node.strokeWidth}px solid ${stroke}` : undefined,
        borderRadius: node.type === "ellipse" ? "999px" : resolveTok(node.radius, tokens, "4px"),
      }} />
  );
}

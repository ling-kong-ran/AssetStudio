import { useId, useLayoutEffect, useRef, type CSSProperties, type ReactNode } from "react";
import type { UiAmount, UiArtboard, UiDocument, UiIcons, UiNode, UiPaint, UiPart, UiPatch, UiShadow, UiStroke } from "./model";

/**
 * The one renderer of interface documents, with real CSS: the canvas, the pictures of the daemon and its measurements all
 * use it. It takes an expanded tree (`expand` in tree.ts). Everything it draws is the person's own work: no color, font
 * or size of the app's own interface goes in.
 */
export interface NodeEnv {
  document: UiDocument;
  icons: UiIcons;
  /** Address of a picture of the document; undefined when it is not there. */
  picture: (id: string) => string | undefined;
  /** Font families for a font of the document, the default font when none is named. */
  family: (font?: string) => string;
  locale?: string;
  /** States some controls are shown in, by id, besides those they have on their own (on, disabled). */
  states?: Record<string, string[]>;
  /** Leaves out turning, scaling and moving, which change no layout, and says them in data attributes. */
  flat?: boolean;
  /** Stands where a picture is missing. */
  missing?: (node: UiNode) => ReactNode;
}

/** Several states at once apply in this order. */
const ORDER = ["selected", "hover", "focused", "pressed", "disabled"];
const FLEX: Record<string, string> = { start: "flex-start", center: "center", end: "flex-end", between: "space-between" };
const LINE_HEIGHT = 1.25;

export const colorOf = (document: UiDocument, value: string) => (value.startsWith("$") ? document.colors[value.slice(1)] : value);
export const numberOf = (document: UiDocument, value: UiAmount) => (typeof value === "string" ? document.numbers[value.slice(1)] : value);
export const textOf = (document: UiDocument, locale: string | undefined, text: string, key?: string) =>
  (locale && key ? document.texts[locale]?.[key] : undefined) ?? text;

export function paintCss(document: UiDocument, paint: UiPaint): string {
  if (typeof paint === "string") return colorOf(document, paint);
  const stops = paint.stops.map(([at, color]) => `${colorOf(document, color)} ${at * 100}%`).join(", ");
  return paint.type === "linear" ? `linear-gradient(${paint.angle! + 90}deg, ${stops})` : `radial-gradient(ellipse closest-side, ${stops})`;
}

/** What lies behind an artboard, over its whole size; undefined when nothing does. */
export function backdropCss(env: Pick<NodeEnv, "document" | "picture">, { backdrop }: UiArtboard): CSSProperties | undefined {
  if (backdrop === undefined) return undefined;
  const isPicture = typeof backdrop === "object" && backdrop.type === "picture";
  const url = isPicture && env.picture(backdrop.asset);
  if (isPicture && !url) return undefined;
  return { background: isPicture ? `url("${url}")` : paintCss(env.document, backdrop as UiPaint), backgroundSize: "cover", backgroundPosition: "center" };
}

/** What a control looks like in the states it is in: its own changes, and those of the nodes inside. */
function looks(node: UiNode, env: NodeEnv): { own: UiPatch; parts: Record<string, UiPatch> } {
  const shown = new Set([...(env.states?.[node.id] ?? []), ...(node.on ? ["selected"] : []), ...(node.disabled ? ["disabled"] : [])]);
  const own: UiPatch = {}, parts: Record<string, UiPatch> = {};
  for (const state of ORDER) {
    const look = shown.has(state) && node.states?.[state];
    if (!look) continue;
    const { parts: inside, ...rest } = look;
    Object.assign(own, rest);
    for (const [id, patch] of Object.entries(inside ?? {})) parts[id] = { ...parts[id], ...patch };
  }
  return { own, parts };
}

export default function NodeView({ node, env, parent, ink, patches = {} }: {
  node: UiNode; env: NodeEnv; parent?: UiNode; ink?: string; patches?: Record<string, UiPatch>;
}) {
  if (node.hidden) return null;
  const patched = node.id in patches ? change(node, patches[node.id]) : node;
  const { own, parts } = node.type === "control" ? looks(node, env) : { own: {}, parts: {} };
  const shown = change(patched, own);
  const props = {
    "data-node": node.id,
    "data-scroll": node.scroll,
    ...(env.flat ? left(shown) : {}),
  };
  const style = { ...extent(shown, parent, env), ...effect(shown, env) };
  if (node.type === "text") return <TextView node={shown} env={env} ink={ink} props={props} style={style} />;
  if (node.type === "image") return <ImageView node={shown} env={env} props={props} style={style} />;
  if (node.type === "vector") return <VectorView node={shown} env={env} ink={ink} props={props} style={style} />;
  const inside = shown.ink ?? ink;
  return (
    <div {...props} style={{ ...style, ...arranged(shown, env), ...painted(shown, env) }}>
      {shown.stroke && <Line stroke={shown.stroke} env={env} />}
      {(node.role === "slider" || node.role === "progress") && <Bar node={shown} env={env} />}
      {node.role === "input" && <Placeholder node={shown} env={env} ink={inside} />}
      {(node.children ?? []).map((child) => (
        <NodeView key={child.id} node={child} env={env} parent={shown} ink={inside} patches={{ ...patches, ...parts }} />
      ))}
    </div>
  );
}

const change = (node: UiNode, patch: UiPatch): UiNode => ({ ...node, ...patch, ...(node.type === "text" && patch.ink ? { color: patch.ink } : {}) });

// ---------------------------------------------------------------------------------------------------- layout
const px = (env: NodeEnv, value: UiAmount) => `${numberOf(env.document, value)}px`;
/** Four values as CSS orders them. `order`: where CSS looks for each of ours. */
function four(env: NodeEnv, value: UiAmount | UiAmount[], order: number[]): string {
  return Array.isArray(value) ? order.map((i) => px(env, value[i])).join(" ") : px(env, value);
}
const SIDES = [1, 2, 3, 0]; // ours begin on the left, those of CSS at the top
const CORNERS = [0, 1, 2, 3];

function extent(node: UiNode, parent: UiNode | undefined, env: NodeEnv): CSSProperties {
  const limit = (value: UiAmount | null | undefined) => (value === null || value === undefined ? undefined : px(env, value));
  const style: CSSProperties = {
    position: "relative", boxSizing: "border-box", margin: 0, flex: "none",
    minWidth: limit(node.min?.[0]) ?? 0, minHeight: limit(node.min?.[1]) ?? 0, maxWidth: limit(node.max?.[0]), maxHeight: limit(node.max?.[1]),
  };
  const layout = parent?.layout;
  const cells = layout === "grid" || layout === "stack";
  for (const side of ["width", "height"] as const) {
    const value = node[side]!;
    if (value === "hug") style[side] = side === "width" ? "max-content" : "auto";
    else if (value !== "fill") style[side] = px(env, value);
    else if (!parent) style[side] = "100%";
    else if (layout === (side === "width" ? "row" : "column")) style.flex = `${node.share ?? 1} 1 0px`;
    else if (!cells) style.alignSelf = "stretch";
    else if (side === "width") style.justifySelf = "stretch";
    else style.alignSelf = "stretch";
  }
  if (layout === "stack") {
    style.gridArea = "1 / 1";
    if (node.width !== "fill") style.justifySelf = node.place?.x ?? "start";
    if (node.height !== "fill") style.alignSelf = node.place?.y ?? "start";
  }
  if (layout === "grid" && node.place) {
    if (node.place.x && node.width !== "fill") style.justifySelf = node.place.x;
    if (node.place.y && node.height !== "fill") style.alignSelf = node.place.y;
  }
  if (layout === "stack") {
    if (node.place?.dx !== undefined) style.left = px(env, node.place.dx);
    if (node.place?.dy !== undefined) style.top = px(env, node.place.dy);
  }
  return style;
}

function arranged(node: UiNode, env: NodeEnv): CSSProperties {
  const padding = node.padding !== undefined ? four(env, node.padding, SIDES) : undefined;
  const gap = Array.isArray(node.gap) ? `${px(env, node.gap[1])} ${px(env, node.gap[0])}` : node.gap !== undefined ? px(env, node.gap) : undefined;
  if (node.role === "input") return { display: "flex", alignItems: "center", padding };
  if (node.layout === "stack") return { display: "grid", gridTemplate: "minmax(0, 1fr) / minmax(0, 1fr)", padding };
  if (node.layout === "grid") {
    const cells = (node.children ?? []).filter((child) => !child.hidden);
    const lines = Math.ceil(cells.length / node.columns!);
    const track = (some: UiNode[], side: "width" | "height") => (some.some((child) => child[side] === "fill") ? "minmax(0, 1fr)" : "max-content");
    return {
      display: "grid", padding, gap, alignContent: "start", justifyContent: "start", justifyItems: node.justify ?? "start", alignItems: node.align ?? "start",
      gridTemplateColumns: Array.from({ length: node.columns! }, (_, c) => track(cells.filter((_x, i) => i % node.columns! === c), "width")).join(" "),
      gridTemplateRows: Array.from({ length: lines }, (_, r) => track(cells.slice(r * node.columns!, (r + 1) * node.columns!), "height")).join(" "),
    };
  }
  if (!node.layout) return { padding };
  return {
    display: "flex", flexDirection: node.layout, flexWrap: node.wrap ? "wrap" : "nowrap", alignContent: "flex-start", padding, gap,
    alignItems: FLEX[node.align ?? "start"], justifyContent: FLEX[node.justify ?? "start"],
  };
}

// ---------------------------------------------------------------------------------------------------- paint
function effect(node: UiNode, env: NodeEnv): CSSProperties {
  const { scale, move } = node as UiPatch;
  return {
    opacity: node.opacity,
    ...(env.flat ? {} : { rotate: node.turn ? `${node.turn}deg` : undefined, scale, translate: move && `${move[0]}px ${move[1]}px` }),
  };
}

/** What a flat picture leaves out of a node. */
function left(node: UiNode): Record<string, unknown> {
  const { scale, move } = node as UiPatch;
  return { "data-turn": node.turn || undefined, "data-scale": scale, "data-move": move?.join(" ") };
}

const shadowCss = (env: NodeEnv, shadow: UiShadow) =>
  `${shadow.x}px ${shadow.y}px ${shadow.blur ?? 0}px ${shadow.spread ?? 0}px ${colorOf(env.document, shadow.color)}`;

function painted(node: UiNode | UiPart, env: NodeEnv): CSSProperties {
  const { blur, clip, scroll } = node as UiNode;
  return {
    background: node.fill && paintCss(env.document, node.fill),
    borderRadius: node.radius !== undefined ? four(env, node.radius, CORNERS) : undefined,
    boxShadow: node.shadow && shadowCss(env, node.shadow),
    backdropFilter: blur ? `blur(${blur}px)` : undefined,
    overflow: clip || scroll ? "clip" : undefined,
  };
}

/** The line inside the edge of a box. It takes no part in the layout. */
function Line({ stroke, env }: { stroke: UiStroke; env: NodeEnv }) {
  return (
    <span data-own style={{
      position: "absolute", inset: 0, boxSizing: "border-box", borderStyle: "solid", borderColor: colorOf(env.document, stroke.color!),
      borderWidth: four(env, stroke.width, SIDES), borderRadius: "inherit", pointerEvents: "none",
    }} />
  );
}

/** Track, bar up to the value, and thumb of a slider or progress. */
function Bar({ node, env }: { node: UiNode; env: NodeEnv }) {
  const [low, high] = node.range!;
  const part = (node.value! - low) / (high - low);
  const across = node.toward === "up" || node.toward === "down";
  const from = { right: "left", left: "right", up: "bottom", down: "top" }[node.toward ?? "right"];
  const [long, thick] = across ? (["height", "width"] as const) : (["width", "height"] as const);
  const middle: CSSProperties = across ? { left: "50%", translate: "-50% 0" } : { top: "50%", translate: "0 -50%" };
  const size = node.track?.size !== undefined ? px(env, node.track.size) : "100%";
  const grip = node.thumb ? px(env, node.thumb[long]!) : "0px";
  const piece = (look: UiPart, style: CSSProperties) => (
    <span data-own style={{ position: "absolute", boxSizing: "border-box", ...middle, ...style, ...painted(look, env) }}>
      {look.stroke && <Line stroke={look.stroke} env={env} />}
    </span>
  );
  const padding = node.padding ?? 0;
  const [left, top, right, bottom] = Array.isArray(padding) ? padding : [padding, padding, padding, padding];
  return (
    <span style={{ position: "absolute", left: px(env, left), top: px(env, top), right: px(env, right), bottom: px(env, bottom), pointerEvents: "none" }}>
      {node.track && piece(node.track, { [from]: 0, [long]: "100%", [thick]: size })}
      {node.bar && part > 0 && piece(node.bar, { [from]: 0, [long]: `calc(${grip} / 2 + (100% - ${grip}) * ${part})`, [thick]: size })}
      {node.thumb && piece(node.thumb, { [from]: `calc((100% - ${grip}) * ${part})`, [long]: grip, [thick]: px(env, node.thumb[thick]!) })}
    </span>
  );
}

// ---------------------------------------------------------------------------------------------------- text
type Props = Record<string, unknown>;

function lettering(name: string, env: NodeEnv): CSSProperties {
  const style = env.document.textStyles[name];
  return {
    fontFamily: env.family(style.font), fontSize: style.size, fontWeight: style.weight, fontStyle: "normal", fontSynthesis: "none", fontVariant: "normal",
    lineHeight: `${style.size * (style.lineHeight ?? LINE_HEIGHT)}px`, letterSpacing: `${style.spacing ?? 0}px`, wordSpacing: 0, textIndent: 0,
    textTransform: style.upper ? "uppercase" : "none", textDecoration: "none",
  };
}

function TextView({ node, env, ink, props, style }: { node: UiNode; env: NodeEnv; ink?: string; props: Props; style: CSSProperties }) {
  const ref = useRef<HTMLDivElement>(null);
  const text = textOf(env.document, env.locale, node.text!, node.key);
  const font = lettering(node.style!, env);
  const { size, lineHeight = LINE_HEIGHT } = env.document.textStyles[node.style!];
  const shrink = node.overflow === "shrink";
  useLayoutEffect(() => {
    const at = ref.current;
    if (!at || !shrink) return;
    const words = at.firstElementChild as HTMLElement; // as high as its lines, however far the letters reach out of them
    const fits = (scale: number) => {
      at.style.fontSize = `${size * scale}px`;
      at.style.lineHeight = `${size * lineHeight * scale}px`;
      const most = node.lines ? Math.min(at.clientHeight, node.lines * size * lineHeight * scale) : at.clientHeight;
      return at.scrollWidth <= at.clientWidth && words.offsetHeight <= Math.ceil(most);
    };
    let scale = 1;
    while (!fits(scale) && scale > 0.5) scale -= 0.02;
  });
  const more: CSSProperties = {
    color: colorOf(env.document, node.color ?? ink!), textAlign: node.align as "start", whiteSpace: node.wrap ? "pre-wrap" : "pre", overflowWrap: shrink ? "normal" : "break-word",
    WebkitTextStroke: node.outline ? `${node.outline.width * 2}px ${colorOf(env.document, node.outline.color)}` : undefined,
    paintOrder: node.outline ? "stroke fill" : undefined,
    textShadow: node.shadow ? `${node.shadow.x}px ${node.shadow.y}px 0 ${colorOf(env.document, node.shadow.color)}` : "none",
  };
  // Letters hang a little out of a tight line; they are not what is cut off.
  if (node.overflow) Object.assign(more, node.overflow === "clip" ? { overflow: "hidden" } : { overflow: "clip", overflowClipMargin: "0.1em" });
  if (node.overflow === "ellipsis") {
    Object.assign(more, node.wrap ? { display: "-webkit-box", WebkitBoxOrient: "vertical", WebkitLineClamp: node.lines } : { textOverflow: "ellipsis" });
  } else if (node.lines) more.maxHeight = `${node.lines * size * lineHeight}px`;
  return <div ref={ref} {...props} data-text={node.overflow ?? ""} lang={env.locale} style={{ ...style, ...font, ...more }}>{shrink ? <span data-own style={{ display: "block" }}>{text}</span> : text}</div>;
}

function Placeholder({ node, env, ink }: { node: UiNode; env: NodeEnv; ink?: string }) {
  const text = textOf(env.document, env.locale, node.placeholder ?? "", node.key);
  const font = lettering(node.style!, env);
  return (
    <div data-own data-placeholder lang={env.locale} style={{
      ...font, flex: "1 1 0px", minWidth: 0, minHeight: font.lineHeight, color: colorOf(env.document, node.placeholderColor ?? ink!), whiteSpace: "pre",
      overflow: "hidden", textOverflow: "ellipsis", textAlign: "start",
    }}>{text}</div>
  );
}

// ---------------------------------------------------------------------------------------------------- pictures
function ImageView({ node, env, props, style }: { node: UiNode; env: NodeEnv; props: Props; style: CSSProperties }) {
  const filter = useId().replace(/[^A-Za-z0-9]/g, "");
  const source = node.asset ? env.picture(node.asset) : undefined;
  if (!source) return <div {...props} data-missing style={style}>{env.missing?.(node)}</div>;
  const tint = node.tint ? channels(colorOf(env.document, node.tint)) : null;
  const look: CSSProperties = { filter: tint ? `url(#${filter})` : undefined, pointerEvents: "none" };
  return (
    <div {...props} style={style}>
      {tint && (
        <svg width="0" height="0" style={{ position: "absolute" }} aria-hidden="true">
          <filter id={filter} colorInterpolationFilters="sRGB"><feColorMatrix values={tint.map((v, i) => [0, 1, 2, 3].map((c) => (c === i ? v : 0)).join(" ") + " 0").join(" ")} /></filter>
        </svg>
      )}
      {node.fit === "slice" ? (
        <span data-own style={{
          ...look, position: "absolute", inset: 0, boxSizing: "border-box", borderStyle: "solid", borderColor: "transparent", borderWidth: four(env, node.slice!, SIDES),
          borderImageSource: `url("${source}")`, borderImageSlice: `${sliced(env, node.slice!)} fill`, borderImageWidth: 1, borderImageRepeat: "stretch",
        }} />
      ) : (
        <img data-own alt="" draggable={false} src={source} style={{
          ...look, display: "block", width: node.width === "hug" ? "auto" : "100%", height: node.height === "hug" ? "auto" : "100%", maxWidth: "none",
          objectFit: node.fit === "stretch" ? "fill" : (node.fit as "cover" | "contain"),
        }} />
      )}
    </div>
  );
}

const sliced = (env: NodeEnv, slice: UiAmount | UiAmount[]) =>
  SIDES.map((i) => numberOf(env.document, Array.isArray(slice) ? slice[i] : slice)).join(" ");
/** Red, green, blue and alpha of a color from 0 to 1. */
export const channels = (color: string) => [1, 3, 5, 7].map((i) => (color.length > i ? parseInt(color.slice(i, i + 2), 16) / 255 : 1));

function VectorView({ node, env, ink, props, style }: { node: UiNode; env: NodeEnv; ink?: string; props: Props; style: CSSProperties }) {
  const { view, paths } = node.icon ? env.icons[node.icon] : { view: node.view!, paths: node.paths! };
  const own = node.ink ?? ink;
  const color = (value?: string) => colorOf(env.document, value ?? own!);
  return (
    <div {...props} style={{ ...style, ...(node.width === "hug" ? { width: view[0] } : {}), ...(node.height === "hug" ? { height: view[1] } : {}) }}>
      <svg data-own viewBox={`0 0 ${view[0]} ${view[1]}`} preserveAspectRatio="xMidYMid meet"
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", overflow: "visible", display: "block", pointerEvents: "none" }}>
        {paths.map((path, i) => (
          <path key={i} d={path.d} fill={path.fill || !path.stroke ? color(path.fill) : "none"} fillRule={path.evenodd ? "evenodd" : "nonzero"}
            stroke={path.stroke ? color(path.stroke.color) : "none"} strokeWidth={path.stroke?.width} strokeLinecap={path.stroke?.cap} strokeLinejoin={path.stroke?.join} />
        ))}
      </svg>
    </div>
  );
}

/**
 * Writes what the renderer has laid out as SVG with real shapes and texts. It reads the finished page, so it has the
 * same places and lines; turning, scaling and moving stand in data attributes, because the page is shown without them.
 */
type Box = { x: number; y: number; w: number; h: number };
type Corners = [number, number][]; // [horizontal, vertical] radius, from the top left on

const escape = (text: string) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
const n = (value: number) => String(Math.round(value * 100) / 100);
const boxOf = (element: Element): Box => {
  const at = element.getBoundingClientRect();
  return { x: at.x, y: at.y, w: at.width, h: at.height };
};
/** A computed color as SVG has it. */
function color(value: string, name = "fill"): string {
  const parts = (value.match(/[\d.]+/g) ?? ["0", "0", "0", "0"]).map(Number);
  const hex = "#" + parts.slice(0, 3).map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");
  return `${name}="${hex}"` + (parts.length > 3 && parts[3] < 1 ? ` ${name}-opacity="${n(parts[3])}"` : "");
}
const clear = (value: string) => /rgba\([^)]*,\s*0\)$/.test(value) || value === "transparent";

function cornersOf(style: CSSStyleDeclaration, box: Box): Corners {
  const all = [style.borderTopLeftRadius, style.borderTopRightRadius, style.borderBottomRightRadius, style.borderBottomLeftRadius]
    .map((value) => value.split(" ").map(parseFloat)).map(([a, b = a]) => [a, b] as [number, number]);
  const [tl, tr, br, bl] = all;
  const fit = Math.min(1, box.w / (tl[0] + tr[0] || 1e-9), box.w / (bl[0] + br[0] || 1e-9), box.h / (tl[1] + bl[1] || 1e-9), box.h / (tr[1] + br[1] || 1e-9));
  return all.map(([a, b]) => [a * fit, b * fit]);
}
function outline({ x, y, w, h }: Box, [tl, tr, br, bl]: Corners): string {
  const arc = ([a, b]: [number, number], dx: number, dy: number) => (a && b ? `a${n(a)} ${n(b)} 0 0 1 ${n(dx)} ${n(dy)}` : "");
  return `M${n(x + tl[0])} ${n(y)}H${n(x + w - tr[0])}${arc(tr, tr[0], tr[1])}V${n(y + h - br[1])}${arc(br, -br[0], br[1])}H${n(x + bl[0])}${arc(bl, -bl[0], -bl[1])}V${n(y + tl[1])}${arc(tl, tl[0], -tl[1])}Z`;
}

/** The parts of a CSS list, split at its outer commas. */
const listed = (value: string) => value.split(/,(?![^(]*\))/).map((part) => part.trim());

export interface Drawing {
  svg: string;
  /** What SVG has no counterpart for. */
  notes: string[];
  /** Families and weights the texts use. */
  faces: [string, string][];
}

export async function drawing(stage: HTMLElement, width: number, height: number): Promise<Drawing> {
  const defs: string[] = [], notes = new Set<string>(), faces = new Map<string, [string, string]>();
  let count = 0;
  const define = (make: (id: string) => string) => {
    const id = `d${(count += 1)}`;
    defs.push(make(id));
    return id;
  };
  const data = async (address: string) => {
    const blob = await (await fetch(address)).blob();
    const reader = new FileReader();
    await new Promise((done, failed) => { reader.onload = done; reader.onerror = failed; reader.readAsDataURL(blob); });
    return reader.result as string;
  };

  function gradient(value: string, box: Box): string {
    // The browser leaves out the angle when it is 180 degrees.
    const parts = listed(value.slice(value.indexOf("(") + 1, -1)), angle = (/^-?[\d.]+deg$/.test(parts[0]) ? parseFloat(parts[0]) : 180) * (Math.PI / 180);
    const stops = parts.filter((part) => part.endsWith("%")).map((stop) => {
      const [, tint, at] = /^(.*\)|#\w+)\s+([\d.]+)%$/.exec(stop)!;
      return `<stop offset="${n(Number(at) / 100)}" ${color(tint, "stop-color").replace("stop-color-opacity", "stop-opacity")}/>`;
    }).join("");
    const cx = box.x + box.w / 2, cy = box.y + box.h / 2;
    if (value.startsWith("radial")) {
      return define((id) => `<radialGradient id="${id}" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" gradientTransform="translate(${n(cx)} ${n(cy)}) scale(${n(box.w / 2)} ${n(box.h / 2)})">${stops}</radialGradient>`);
    }
    const dx = Math.sin(angle), dy = -Math.cos(angle);
    const half = (Math.abs(box.w * dx) + Math.abs(box.h * dy)) / 2;
    return define((id) => `<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${n(cx - dx * half)}" y1="${n(cy - dy * half)}" x2="${n(cx + dx * half)}" y2="${n(cy + dy * half)}">${stops}</linearGradient>`);
  }

  function shape(element: Element): string {
    const style = getComputedStyle(element), box = boxOf(element), corners = cornersOf(style, box);
    let out = "";
    if (style.boxShadow !== "none") {
      const [dx, dy, blur, spread] = style.boxShadow.replace(/rgba?\([^)]*\)/, "").match(/-?[\d.]+(?=px)/g)!.map(Number);
      const grown = { x: box.x + dx - spread, y: box.y + dy - spread, w: box.w + 2 * spread, h: box.h + 2 * spread };
      const far = blur * 2 + Math.abs(dx) + Math.abs(dy) + Math.abs(spread) + 4;
      const cut = define((id) => `<clipPath id="${id}"><path clip-rule="evenodd" d="M${n(box.x - far)} ${n(box.y - far)}h${n(box.w + 2 * far)}v${n(box.h + 2 * far)}h${n(-box.w - 2 * far)}Z${outline(box, corners)}"/></clipPath>`);
      const soft = blur ? define((id) => `<filter id="${id}" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="${n(blur / 2)}"/></filter>`) : "";
      out += `<g clip-path="url(#${cut})"><path d="${outline(grown, corners.map(([a, b]) => [a && Math.max(0, a + spread), b && Math.max(0, b + spread)]))}" ${color(style.boxShadow.match(/rgba?\([^)]*\)/)![0])}${soft && ` filter="url(#${soft})"`}/></g>`;
    }
    if (style.backdropFilter && style.backdropFilter !== "none") notes.add("blur");
    if (style.backgroundImage.includes("gradient(")) out += `<path d="${outline(box, corners)}" fill="url(#${gradient(style.backgroundImage, box)})"/>`;
    else if (!clear(style.backgroundColor)) out += `<path d="${outline(box, corners)}" ${color(style.backgroundColor)}/>`;
    const [t, r, b, l] = [style.borderTopWidth, style.borderRightWidth, style.borderBottomWidth, style.borderLeftWidth].map(parseFloat);
    if (t + r + b + l && style.borderImageSource === "none" && !clear(style.borderTopColor)) {
      const inner = { x: box.x + l, y: box.y + t, w: Math.max(0, box.w - l - r), h: Math.max(0, box.h - t - b) };
      const less = corners.map(([a, c], i) => [Math.max(0, a - [l, r, r, l][i]), Math.max(0, c - [t, t, b, b][i])] as [number, number]);
      out += `<path fill-rule="evenodd" d="${outline(box, corners)}${outline(inner, less)}" ${color(style.borderTopColor)}/>`;
    }
    return out;
  }

  /** The lines of a text: where each begins, its bottom line, and its letters. */
  function lettering(element: HTMLElement): string {
    const node = (element.firstElementChild ?? element).firstChild as Text | null;
    if (!node) return "";
    const style = getComputedStyle(element), box = boxOf(element), text = node.data;
    for (const family of listed(style.fontFamily)) faces.set(`${family} ${style.fontWeight}`, [family.replace(/"/g, ""), style.fontWeight]);
    const pen = document.createElement("canvas").getContext("2d")!;
    pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    pen.letterSpacing = style.letterSpacing;
    const { fontBoundingBoxAscent: up, fontBoundingBoxDescent: down } = pen.measureText("x");
    const lines: { x: number; middle: number; right: number; text: string }[] = [];
    const range = document.createRange();
    let at = 0;
    for (const letter of text) {
      range.setStart(node, at);
      range.setEnd(node, (at += letter.length));
      const place = range.getClientRects()[0];
      if (!place || letter === "\n") continue;
      const middle = place.y + place.height / 2, last = lines.at(-1);
      if (last && Math.abs(last.middle - middle) < place.height / 2 && place.x >= last.x) {
        last.text += letter;
        last.right = place.right;
      } else lines.push({ x: place.x, middle, right: place.right, text: letter });
    }
    const upper = style.textTransform === "uppercase";
    let shown = lines.filter((line) => element.dataset.text === "" || line.middle < box.y + box.h);
    if (element.dataset.text === "ellipsis") {
      const dots = pen.measureText("…").width;
      shown = shown.map((line, i) => {
        if (line.right <= box.x + box.w + 0.5 && !(i === shown.length - 1 && lines.length > shown.length)) return line;
        const letters = [...line.text];
        while (letters.length && line.x + pen.measureText(upper ? letters.join("").toUpperCase() : letters.join("")).width + dots > box.x + box.w) letters.pop();
        return { ...line, text: letters.join("") + "…" };
      });
    }
    const common = `font-family="${escape(style.fontFamily)}" font-size="${n(parseFloat(style.fontSize))}" font-weight="${style.fontWeight}"`
      + (parseFloat(style.letterSpacing) ? ` letter-spacing="${n(parseFloat(style.letterSpacing))}"` : "");
    const edge = parseFloat(style.webkitTextStrokeWidth);
    const write = (dx: number, dy: number, look: string) => shown.map((line) =>
      `<text xml:space="preserve" x="${n(line.x + dx)}" y="${n(line.middle + (up - down) / 2 + dy)}" ${common} ${look}>${escape(upper ? line.text.toUpperCase() : line.text)}</text>`).join("");
    let out = "";
    if (style.textShadow !== "none") {
      const [dx, dy] = style.textShadow.replace(/rgba?\([^)]*\)/, "").match(/-?[\d.]+(?=px)/g)!.map(Number);
      out += write(dx, dy, color(style.textShadow.match(/rgba?\([^)]*\)/)![0]));
    }
    out += write(0, 0, color(style.color) + (edge ? ` ${color(style.webkitTextStrokeColor, "stroke")} stroke-width="${n(edge)}" paint-order="stroke"` : ""));
    return element.dataset.text === "clip" ? clipped(out, box, cornersOf(style, box)) : out;
  }

  const clipped = (inside: string, box: Box, corners: Corners) =>
    `<g clip-path="url(#${define((id) => `<clipPath id="${id}"><path d="${outline(box, corners)}"/></clipPath>`)})">${inside}</g>`;

  function tinted(element: Element, inside: string): string {
    const name = /url\("#(\w+)"\)/.exec(getComputedStyle(element).filter)?.[1];
    if (!name) return inside;
    const filter = document.getElementById(name)!;
    return `<g filter="url(#${define((id) => `<filter id="${id}" color-interpolation-filters="sRGB" x="0" y="0" width="100%" height="100%">${filter.innerHTML.replace("></fecolormatrix>", "/>").replace("></feColorMatrix>", "/>")}</filter>`)})">${inside}</g>`;
  }

  async function picture(element: HTMLImageElement): Promise<string> {
    const box = boxOf(element), fit = getComputedStyle(element).objectFit;
    const keep = fit === "fill" ? "none" : `xMidYMid ${fit === "cover" ? "slice" : "meet"}`;
    return tinted(element, `<image x="${n(box.x)}" y="${n(box.y)}" width="${n(box.w)}" height="${n(box.h)}" preserveAspectRatio="${keep}" href="${await data(element.src)}"/>`);
  }

  /** A picture whose edges keep their size, as nine pieces. */
  async function frame(element: Element): Promise<string> {
    const style = getComputedStyle(element), box = boxOf(element), address = /url\("(.*)"\)/.exec(style.borderImageSource)![1];
    const image = Object.assign(new Image(), { src: address });
    await image.decode();
    const [t, r, b, l] = [style.borderTopWidth, style.borderRightWidth, style.borderBottomWidth, style.borderLeftWidth].map(parseFloat);
    const id = define((name) => `<image id="${name}" width="${image.naturalWidth}" height="${image.naturalHeight}" href="@"/>`);
    defs[defs.length - 1] = defs[defs.length - 1].replace("@", await data(address));
    const xs = [[0, l, box.x, l], [l, image.naturalWidth - l - r, box.x + l, box.w - l - r], [image.naturalWidth - r, r, box.x + box.w - r, r]];
    const ys = [[0, t, box.y, t], [t, image.naturalHeight - t - b, box.y + t, box.h - t - b], [image.naturalHeight - b, b, box.y + box.h - b, b]];
    return tinted(element, ys.flatMap(([v, vh, y, h]) => xs.map(([u, uw, x, w]) => (uw > 0 && vh > 0 && w > 0 && h > 0
      ? `<svg x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" viewBox="${n(u)} ${n(v)} ${n(uw)} ${n(vh)}" preserveAspectRatio="none"><use href="#${id}"/></svg>` : ""))).join(""));
  }

  async function draw(element: Element): Promise<string> {
    if (element instanceof SVGElement) {
      if (!element.hasAttribute("viewBox")) return "";
      const box = boxOf(element);
      const copy = element.cloneNode(true) as SVGElement;
      for (const name of ["style", "data-own"]) copy.removeAttribute(name);
      for (const [name, value] of [["x", box.x], ["y", box.y], ["width", box.w], ["height", box.h]] as const) copy.setAttribute(name, n(value));
      copy.setAttribute("overflow", "visible");
      return new XMLSerializer().serializeToString(copy).replace(/ xmlns="[^"]*"/, "").replace(/ (fill|stroke)="#(\w{6})(\w\w)"/g, (_, name, hex, alpha) => ` ${name}="#${hex}" ${name}-opacity="${n(parseInt(alpha, 16) / 255)}"`);
    }
    if (element instanceof HTMLImageElement) return picture(element);
    const at = element as HTMLElement, style = getComputedStyle(at), box = boxOf(at);
    if (at.dataset.text !== undefined || at.dataset.placeholder !== undefined) return grouped(at, style, box, lettering(at));
    let inside = "";
    for (const child of at.children) inside += await draw(child);
    if (style.overflowX === "clip" && inside) inside = clipped(inside, box, cornersOf(style, box));
    return grouped(at, style, box, (style.borderImageSource !== "none" ? await frame(at) : shape(at)) + inside);
  }

  function grouped(element: HTMLElement, style: CSSStyleDeclaration, box: Box, inside: string): string {
    const x = box.x + box.w / 2, y = box.y + box.h / 2, moves = [];
    const { move, turn, scale } = element.dataset;
    if (move) moves.push(`translate(${move})`);
    if (turn) moves.push(`rotate(${turn} ${n(x)} ${n(y)})`);
    if (scale) moves.push(`translate(${n(x)} ${n(y)}) scale(${scale}) translate(${n(-x)} ${n(-y)})`);
    const look = (style.opacity !== "1" ? ` opacity="${n(Number(style.opacity))}"` : "") + (moves.length ? ` transform="${moves.join(" ")}"` : "");
    return look && inside ? `<g${look}>${inside}</g>` : inside;
  }

  let body = "";
  for (const child of stage.children) {
    const style = getComputedStyle(child), address = child.id === "backdrop" ? /url\("(.*)"\)/.exec(style.backgroundImage)?.[1] : undefined;
    body += address ? `<image width="${width}" height="${height}" preserveAspectRatio="xMidYMid slice" href="${await data(address)}"/>` : await draw(child);
  }
  return {
    svg: `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><defs>${defs.join("")}</defs>`
      + `<g clip-path="url(#whole)">${body}</g><defs><clipPath id="whole"><path d="M0 0h${width}v${height}h${-width}Z"/></clipPath></defs></svg>\n`,
    notes: [...notes], faces: [...faces.values()],
  };
}

// Port of vfx_flipbook.shade, the reference runtime shader: premultiplied
// RGBA in 0..1 for one cell, atlases read as byte / 255.
import type { Atlases } from "./pack";

type V3 = [number, number, number];
export type Look = { toward: V3; color?: V3; ambient?: V3; albedo?: V3; emissive?: number; ramp?: [number, number]; motion?: boolean };

const LAMBDA = [0.61, 0.55, 0.465];

export function blackbody(e: number, cold = 900, hot = 3200): V3 {
  const t = cold + (hot - cold) * Math.min(Math.max(e, 0), 1);
  const rgb = LAMBDA.map((l) => 1 / (l ** 5 * Math.expm1(14388 / (l * t))));
  const top = Math.max(...rgb);
  return rgb.map((c) => (e * c) / top) as V3;
}

function sample(atlas: Uint8Array, book: Atlases, frame: number, u: number, v: number, out: Float64Array) {
  const [cw, ch] = book.meta.cell;
  const columns = book.meta.columns;
  const y0 = Math.floor(frame / columns) * ch, x0 = (frame % columns) * cw;
  const col = x0 + Math.min(Math.max(u * cw - 0.5, 0), cw - 1);
  const row = y0 + Math.min(Math.max((1 - v) * ch - 0.5, 0), ch - 1);
  const W = book.width, H = book.height;
  const r0 = Math.floor(row), c0 = Math.floor(col);
  const r1 = Math.min(r0 + 1, H - 1), c1 = Math.min(c0 + 1, W - 1);
  const fr = row - r0, fc = col - c0;
  for (let c = 0; c < 4; c++) {
    const at = (r: number, k: number) => atlas[(r * W + k) * 4 + c] / 255;
    out[c] = (at(r0, c0) * (1 - fc) + at(r0, c1) * fc) * (1 - fr) + (at(r1, c0) * (1 - fc) + at(r1, c1) * fc) * fr;
  }
}

export function shade(book: Atlases, time: number, look: Look) {
  const meta = book.meta;
  const [cw, ch] = meta.cell;
  const n = meta.frames;
  const color = look.color ?? [1, 1, 1], ambient = look.ambient ?? [0, 0, 0], albedo = look.albedo ?? [1, 1, 1];
  const emissive = look.emissive ?? 1, ramp = look.ramp ?? [900, 3200], motion = look.motion ?? true;
  const len = Math.hypot(...look.toward);
  const d = look.toward.map((x) => x / len);
  let f = time * meta.fps, i: number, j: number;
  if (meta.loop) {
    f = ((f % n) + n) % n;
    i = Math.floor(f) % n;
    j = (i + 1) % n;
  } else {
    f = Math.min(Math.max(f, 0), n - 1);
    i = Math.min(Math.floor(f), n - 1);
    j = Math.min(i + 1, n - 1);
  }
  const t = f - i;
  const out = new Float32Array(cw * ch * 4);
  const mi = new Float64Array(4), mj = new Float64Array(4);
  const ai = new Float64Array(4), aj = new Float64Array(4), bi = new Float64Array(4), bj = new Float64Array(4);
  const scale = 2 * meta.mvScale;
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) {
      const u = (x + 0.5) / cw, v = 1 - (y + 0.5) / ch;
      let ui = u, vi = v, uj = u, vj = v;
      if (motion) {
        sample(book.m, book, i, u, v, mi);
        sample(book.m, book, j, u, v, mj);
        ui = u - (mi[0] - 0.5) * scale * t;
        vi = v - (mi[1] - 0.5) * scale * t;
        uj = u + (mj[0] - 0.5) * scale * (1 - t);
        vj = v + (mj[1] - 0.5) * scale * (1 - t);
      }
      sample(book.a, book, i, ui, vi, ai);
      sample(book.a, book, j, uj, vj, aj);
      sample(book.b, book, i, ui, vi, bi);
      sample(book.b, book, j, uj, vj, bj);
      const A = [0, 1, 2, 3].map((c) => (1 - t) * ai[c] + t * aj[c]);
      const B = [0, 1, 2, 3].map((c) => (1 - t) * bi[c] + t * bj[c]);
      const side = [d[0] > 0 ? A[0] : B[0], d[1] > 0 ? A[1] : B[1], d[2] < 0 ? A[2] : B[2]];
      const direct = side[0] * d[0] * d[0] + side[1] * d[1] * d[1] + side[2] * d[2] * d[2];
      const fill = (A[0] + A[1] + A[2] + B[0] + B[1] + B[2]) / 6;
      const glow = blackbody(B[3], ramp[0], ramp[1]);
      const o = (y * cw + x) * 4;
      for (let c = 0; c < 3; c++)
        out[o + c] = A[3] * albedo[c] * (direct * color[c] + fill * ambient[c]) + emissive * glow[c];
      out[o + 3] = A[3];
    }
  return out;
}

// Six frames spread over the sequence, warm key light from the upper right
// plus emission, over a dark background, gamma 2.2 for viewing. RGBA8.
export function shadeStrip(book: Atlases, count = 6) {
  const [cw, ch] = book.meta.cell;
  const n = book.meta.frames;
  const width = cw * count;
  const rgba = new Uint8Array(width * ch * 4);
  const bg = [0.035, 0.035, 0.045];
  for (let k = 0; k < count; k++) {
    const frame = Math.min(n - 1, Math.round((k * (n - 1)) / Math.max(count - 1, 1)));
    const img = shade(book, frame / book.meta.fps, {
      toward: [0.6, 0.6, 0.5], color: [1.0, 0.86, 0.7], ambient: [0.16, 0.18, 0.22], emissive: 1.2,
    });
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) {
        const s = (y * cw + x) * 4, o = (y * width + k * cw + x) * 4;
        for (let c = 0; c < 3; c++) {
          const value = img[s + c] + (1 - img[s + 3]) * bg[c];
          rgba[o + c] = Math.round(Math.min(Math.max(value, 0), 1) ** (1 / 2.2) * 255);
        }
        rgba[o + 3] = 255;
      }
  }
  return { width, height: ch, rgba };
}

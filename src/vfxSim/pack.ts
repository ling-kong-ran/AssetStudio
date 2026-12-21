// CPU half of the bake, a port of vfx_flipbook.pack: emissive scale, the
// next-frame motion check, padding of empty texels, 8-bit atlases and the
// sidecar. It needs every frame at once (percentiles, scales), so it runs
// after readback.
import type { RawFrame } from "./bake";
import { SIGMA, LIFT } from "./params";

export const VERSION = 1;
const VISIBLE = 0.5 / 255;
export const CHANNELS = {
  a: ["right", "top", "back", "opacity"],
  b: ["left", "bottom", "front", "emissive"],
  m: ["motionU", "motionV", "depth", "one"],
};

export type Bounds = { min: number[]; max: number[]; unit: string };
export type Sidecar = Record<string, unknown> & {
  columns: number; rows: number; frames: number; fps: number; loop: boolean; cell: [number, number];
  mvScale: number; emissiveScale: number;
};
export type Atlases = { width: number; height: number; a: Uint8Array; b: Uint8Array; m: Uint8Array; meta: Sidecar };

export function layout(count: number) {
  const columns = count > 1 ? 2 ** Math.ceil(Math.log2(Math.sqrt(count))) : 1;
  return [columns, Math.ceil(count / columns)];
}

export function roundUp(x: number, digits = 3) {
  if (!(x > 0)) return 1;
  const e = 10 ** (Math.floor(Math.log10(x)) - digits + 1);
  return Math.ceil(x / e) * e;
}

function percentile(values: Float32Array, q: number) {
  const sorted = values.slice().sort();
  const at = ((sorted.length - 1) * q) / 100;
  const lo = Math.floor(at), hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
}

// scipy.ndimage.gaussian_filter, mode "reflect", truncate 4.
export function gaussian(src: Float32Array, w: number, h: number, sigma: number) {
  const r = Math.floor(4 * sigma + 0.5);
  const k = new Float64Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) sum += k[i + r] = Math.exp((-0.5 * i * i) / (sigma * sigma));
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const reflect = (i: number, n: number) => {
    const period = 2 * n;
    i = ((i % period) + period) % period;
    return i < n ? i : period - 1 - i;
  };
  const tmp = new Float64Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += k[i + r] * src[reflect(y + i, h) * w + x];
      tmp[y * w + x] = s;
    }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += k[i + r] * tmp[y * w + reflect(x + i, w)];
      out[y * w + x] = s;
    }
  return out;
}

// Bilinear sample with coordinates clamped to the image (map_coordinates
// order 1, mode "nearest").
function bilinear(src: Float32Array, w: number, h: number, row: number, col: number) {
  row = Math.min(Math.max(row, 0), h - 1);
  col = Math.min(Math.max(col, 0), w - 1);
  const r0 = Math.floor(row), c0 = Math.floor(col);
  const r1 = Math.min(r0 + 1, h - 1), c1 = Math.min(c0 + 1, w - 1);
  const fr = row - r0, fc = col - c0;
  return (src[r0 * w + c0] * (1 - fc) + src[r0 * w + c1] * fc) * (1 - fr) + (src[r1 * w + c0] * (1 - fc) + src[r1 * w + c1] * fc) * fr;
}

type Motion = { u: Float32Array; v: Float32Array };

function channel(frame: RawFrame, key: "a" | "b" | "m", c: number) {
  const src = frame[key];
  const out = new Float32Array(frame.width * frame.height);
  for (let i = 0; i < out.length; i++) out[i] = src[i * 4 + c];
  return out;
}

// vfx_flipbook.verify: scale each motion vector by the share of it that the
// next frame confirms.
export function verify(frames: RawFrame[], loop: boolean, emissiveScale: number, steps = 5): Motion[] {
  const w = frames[0].width, h = frames[0].height;
  const seen = (f: RawFrame) => {
    const e = channel(f, "b", 3);
    for (let i = 0; i < e.length; i++) e[i] /= emissiveScale;
    return [channel(f, "a", 3), e];
  };
  const ks = Array.from({ length: steps }, (_, i) => 1 - i / (steps - 1));
  return frames.map((f, i) => {
    const u = channel(f, "m", 0), v = channel(f, "m", 1);
    if (i + 1 === frames.length && !loop) return { u, v };
    const here = seen(f), there = seen(frames[(i + 1) % frames.length]);
    const best = new Float32Array(w * h).fill(Infinity);
    const share = new Float32Array(w * h);
    for (const k of ks) {
      const diff = new Float32Array(w * h);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const p = y * w + x;
          const row = y - k * v[p] * h, col = x + k * u[p] * w;
          let d = 0;
          for (let c = 0; c < 2; c++) d += Math.abs(here[c][p] - bilinear(there[c], w, h, row, col));
          diff[p] = d;
        }
      const r = gaussian(diff, w, h, 2);
      for (let p = 0; p < r.length; p++) {
        const value = r[p] + 1e-3 * (1 - k);
        if (value < best[p]) { best[p] = value; share[p] = k; }
      }
    }
    const s = gaussian(share, w, h, 1.5);
    for (let p = 0; p < s.length; p++) { u[p] *= s[p]; v[p] *= s[p]; }
    return { u, v };
  });
}

// Index of the nearest visible pixel for every pixel (exact Euclidean
// distance transform, Felzenszwalb and Huttenlocher, carrying indices).
export function nearestVisible(visible: Uint8Array, w: number, h: number) {
  const INF = 1e20;
  const colIdx = new Int32Array(w * h);
  const colDist = new Float64Array(w * h);
  const run = (f: Float64Array, n: number, d: Float64Array, arg: Int32Array) => {
    const v = new Int32Array(n), z = new Float64Array(n + 1);
    let k = 0;
    let first = -1;
    for (let q = 0; q < n; q++) if (f[q] < INF) { first = q; break; }
    if (first < 0) { d.fill(INF); arg.fill(-1); return; }
    v[0] = first; z[0] = -Infinity; z[1] = Infinity;
    for (let q = first + 1; q < n; q++) {
      if (!(f[q] < INF)) continue;
      let s: number;
      for (;;) {
        const p = v[k];
        s = (f[q] + q * q - (f[p] + p * p)) / (2 * q - 2 * p);
        if (s <= z[k] && k > 0) k--;
        else break;
      }
      if (s <= z[k]) { v[k] = q; z[k + 1] = Infinity; continue; }
      k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      d[q] = (q - v[k]) ** 2 + f[v[k]];
      arg[q] = v[k];
    }
  };
  const f = new Float64Array(Math.max(w, h)), d = new Float64Array(Math.max(w, h)), arg = new Int32Array(Math.max(w, h));
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = visible[y * w + x] ? 0 : INF;
    run(f.subarray(0, h), h, d.subarray(0, h), arg.subarray(0, h));
    for (let y = 0; y < h; y++) { colDist[y * w + x] = d[y]; colIdx[y * w + x] = arg[y]; }
  }
  const out = new Int32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) f[x] = colDist[y * w + x];
    run(f.subarray(0, w), w, d.subarray(0, w), arg.subarray(0, w));
    for (let x = 0; x < w; x++) {
      const sx = arg[x];
      out[y * w + x] = sx < 0 ? y * w + x : colIdx[y * w + sx] * w + sx;
    }
  }
  return out;
}

const byte = (x: number) => Math.floor(Math.min(Math.max(x, 0), 1) * 255 + 0.5);

export function pack(frames: RawFrame[], opts: { fps: number; loop: boolean; bounds?: Bounds; confirm?: boolean }): Atlases {
  const { fps, loop } = opts;
  const confirm = opts.confirm ?? true;
  const n = frames.length;
  const cw = frames[0].width, ch = frames[0].height, px = cw * ch;
  const [columns, rows] = layout(n);
  const visible = frames.map((f) => {
    const v = new Uint8Array(px);
    for (let i = 0; i < px; i++) v[i] = f.a[i * 4 + 3] > VISIBLE ? 1 : 0;
    return v;
  });
  const glow: number[] = [];
  for (const f of frames) for (let i = 0; i < px; i++) if (f.b[i * 4 + 3] > 1e-6) glow.push(f.b[i * 4 + 3]);
  const emissiveScale = glow.length ? roundUp(percentile(Float32Array.from(glow), 99.9)) : 1;
  const motions = confirm && n > 1 ? verify(frames, loop, emissiveScale) : frames.map((f) => ({ u: channel(f, "m", 0), v: channel(f, "m", 1) }));
  let speed = 0;
  motions.forEach((m, i) => {
    for (let p = 0; p < px; p++) if (visible[i][p]) speed = Math.max(speed, Math.abs(m.u[p]), Math.abs(m.v[p]));
  });
  const mvScale = Math.max(roundUp(speed, 2), 1e-3);
  const W = columns * cw, H = rows * ch;
  const atlas = [new Uint8Array(W * H * 4), new Uint8Array(W * H * 4), new Uint8Array(W * H * 4)];
  frames.forEach((f, i) => {
    const vis = visible[i];
    let any = false, all = true;
    for (let p = 0; p < px; p++) { if (vis[p]) any = true; else all = false; }
    const near = any && !all ? nearestVisible(vis, cw, ch) : null;
    const m = motions[i];
    const x0 = (i % columns) * cw, y0 = Math.floor(i / columns) * ch;
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) {
        const p = y * cw + x;
        const q = near ? near[p] : p;
        const o = ((y0 + y) * W + x0 + x) * 4;
        for (let c = 0; c < 3; c++) {
          atlas[0][o + c] = byte(f.a[q * 4 + c]);
          atlas[1][o + c] = byte(f.b[q * 4 + c]);
        }
        atlas[0][o + 3] = byte(f.a[p * 4 + 3]);
        atlas[1][o + 3] = byte(f.b[p * 4 + 3] / emissiveScale);
        atlas[2][o] = byte(m.u[q] / (2 * mvScale) + 0.5);
        atlas[2][o + 1] = byte(m.v[q] / (2 * mvScale) + 0.5);
        atlas[2][o + 2] = byte(f.m[q * 4 + 2]);
        atlas[2][o + 3] = 255;
      }
  });
  const meta: Sidecar = {
    format: "assetstudio.lit-flipbook",
    version: VERSION,
    columns, rows, frames: n, fps, loop,
    cell: [cw, ch],
    mvScale, emissiveScale,
    colorSpace: "linear",
    channels: CHANNELS,
    order: "row-major from the top-left cell",
    uv: "per cell, origin bottom-left, u right, v up",
    camera: { projection: "orthographic", right: [1, 0, 0], up: [0, 1, 0], toward: [0, 0, 1], bounds: opts.bounds ?? null },
    lighting: { extinctionPerCell: SIGMA, lift: LIFT, directions: "toward the light, camera space; back = -z, front = +z" },
    motionConfirmed: confirm && n > 1,
  };
  return { width: W, height: H, a: atlas[0], b: atlas[1], m: atlas[2], meta };
}

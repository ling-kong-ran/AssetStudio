// How a design layer is drawn so that it has depth from every side (see
// core_daemon/data/vfx_layer_forms.json for the table and its order). Every generator
// here is plain arithmetic on the layer pose and an integer hash, so that the engine
// export (core_daemon/vfx_design.py) can reproduce it exactly.
import * as T from "three";
import table from "../core_daemon/data/vfx_layer_forms.json" with { type: "json" };
import type { VfxLayer } from "./vfx";
import { FACE_TURN } from "./vfxFlow";

export type Form =
  | { kind: "ground" }
  | { kind: "upright" }
  | { kind: "particle" }
  | { kind: "sprite" }
  | { kind: "ribbon"; path: "straight" | "trail" | "bolt" | "slash" };

const lines = new Set(table.lineShapes),
  surfaces = new Set(table.surfaceShapes),
  grounds = new Set(table.groundMotions),
  surfaceMotions = new Set(table.surfaceMotions),
  sheets = new Set(table.sheetMotions),
  jagged = new Set(table.jaggedShapes),
  travel = new Set(table.travelMotions),
  slash = new Set(table.slashMotions),
  spriteMotions = new Set(table.spriteMotions);

/** Upright faces made of separate pieces turn as a whole toward the camera. */
export const faceMotions = new Set(table.faceMotions);

/** The single form table. Layers without a motion keep the old world-fixed quad. */
export function layerForm(layer: Pick<VfxLayer, "shape" | "motion">): Form {
  const shape = layer.shape ?? "",
    motion = layer.motion ?? "";
  if (!motion) return { kind: "ground" };
  if (motion === "advect") return { kind: "particle" };
  if (grounds.has(motion)) return { kind: "ground" };
  if (surfaceMotions.has(motion) && surfaces.has(shape)) return { kind: "upright" };
  if (sheets.has(motion) && (lines.has(shape) || surfaces.has(shape))) return { kind: "upright" };
  if (spriteMotions.has(motion)) return { kind: "sprite" };
  if (lines.has(shape)) {
    if (jagged.has(shape)) return { kind: "ribbon", path: "bolt" };
    if (slash.has(motion)) return { kind: "ribbon", path: "slash" };
    if (travel.has(motion)) return { kind: "ribbon", path: "trail" };
    return { kind: "ribbon", path: "straight" };
  }
  return { kind: "sprite" };
}

/** Procedural strip picture for line shapes whose mask is not a strip. */
export function stripKind(shape: string): "core" | "edge" | null {
  const kinds = table.proceduralStrips as Record<string, "core" | "edge">;
  return kinds[shape] ?? null;
}

// 32-bit integer hash (lowbias32). Python: the same operations masked to 32 bits.
export function hash(a: number, b = 0, c = 0, d = 0) {
  let h = (a * 0x9e3779b1) ^ (b * 0x85ebca77) ^ (c * 0xc2b2ae3d) ^ (d * 0x27d4eb2f);
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d);
  h = Math.imul(h ^ (h >>> 15), 0x846ca68b);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

export type Point = [number, number, number];
export type Polyline = { points: Point[]; width: number[] };

/** Unit vector of the quad's long axis ("texture top"); upright quads tilt in XY. */
export function axisOf(angle: number, upright: boolean): Point {
  return upright ? [-Math.sin(angle), Math.cos(angle), 0] : [-Math.sin(angle), 0, -Math.cos(angle)];
}

/** Optional structure of a bolt layer (layer.bolt; core_daemon/vfx_design.py BOLT). */
export type BoltStructure = { branches?: number; reach?: number; top?: number; width?: number };

/**
 * Lightning: one main channel from the top of the quad's axis to the bottom, with a slow
 * hashed drift plus small jags in both directions across the axis (so it has depth and
 * reads from above), tapering toward the ground. Two or three thinner branches leave it
 * at 35-55 degrees, taper and end in the air. `key` re-rolls the whole strike.
 * `structure` sets the number of branches, their length (`reach`, a fraction of the
 * channel), how far above the quad's top the channel starts (`top`, design radii; the
 * bottom stays put) and a width factor.
 */
export function bolt(
  center: Point,
  axis: Point,
  length: number,
  width: number,
  seed: number,
  instance: number,
  key: number,
  structure: BoltStructure = {},
): Polyline[] {
  const [ax, ay, az] = axis;
  const top = structure.top ?? 0;
  if (top > 0) {
    center = [center[0] + (ax * top) / 2, center[1] + (ay * top) / 2, center[2] + (az * top) / 2];
    length += top;
  }
  width *= structure.width ?? 1;
  // Two directions across the axis: u = axis x X (or axis x Y when the axis is near X),
  // v = axis x u. For an upright bolt both are horizontal.
  const near = Math.abs(ax) > 0.9;
  let u: Point = near ? [-az, 0, ax] : [0, az, -ay];
  const un = Math.hypot(...u) || 1;
  u = [u[0] / un, u[1] / un, u[2] / un];
  const v: Point = [ay * u[2] - az * u[1], az * u[0] - ax * u[2], ax * u[1] - ay * u[0]];
  const r = (j: number, k: number) => hash(seed, instance * 97 + j, key, k);
  const sr = (j: number, k: number) => 2 * r(j, k) - 1;
  const off = (p: number, q: number): Point => [u[0] * p + v[0] * q, u[1] * p + v[1] * q, u[2] * p + v[2] * q];
  // Slow drift: one hashed half-wave per direction; jags: small per-point offsets.
  const fu = 0.07 * length * sr(0, 1),
    fv = 0.07 * length * sr(0, 2),
    pu = r(0, 3) * 6.283,
    pv = r(0, 4) * 6.283;
  const steps = 16,
    main: Point[] = [],
    mw: number[] = [];
  for (let j = 0; j <= steps; j++) {
    const s = j / steps,
      along = (0.5 - s) * length,
      env = Math.sin(Math.PI * s);
    const jag = j === 0 || j === steps ? 0 : 0.035 * length;
    const o = off(
      fu * env * Math.sin(Math.PI * s + pu) + jag * sr(j, 5),
      fv * env * Math.sin(Math.PI * s + pv) + jag * sr(j, 6),
    );
    main.push([center[0] + ax * along + o[0], center[1] + ay * along + o[1], center[2] + az * along + o[2]]);
    mw.push(width * (1 - 0.4 * s) * Math.min(1, s * 12 + 0.25));
  }
  const out: Polyline[] = [{ points: main, width: mw }];
  const branches = structure.branches ?? 2 + Math.floor(r(1, 7) * 2);
  for (let b = 0; b < branches; b++) {
    const from = 4 + Math.floor(r(2 + b, 8) * 9),
      start = main[from];
    // Down the axis and out to a hashed side, 35-55 degrees off the channel.
    const tilt = (35 + 20 * r(2 + b, 9)) * (Math.PI / 180),
      turn = r(2 + b, 10) * 6.283;
    const side = off(Math.cos(turn), Math.sin(turn));
    const dir: Point = [
      -ax * Math.cos(tilt) + side[0] * Math.sin(tilt),
      -ay * Math.cos(tilt) + side[1] * Math.sin(tilt),
      -az * Math.cos(tilt) + side[2] * Math.sin(tilt),
    ];
    const span = (structure.reach === undefined ? 0.16 + 0.14 * r(2 + b, 11) : structure.reach * (0.75 + 0.5 * r(2 + b, 11))) * length,
      // Longer branches get more jags; their hashes use their own range.
      n = structure.reach === undefined ? 6 : Math.max(6, Math.round(structure.reach * 24)),
      at = structure.reach === undefined ? 20 + b * 8 : 20 + b * 40,
      points: Point[] = [],
      w: number[] = [];
    for (let j = 0; j <= n; j++) {
      const s = j / n,
        o = j ? off(0.02 * length * sr(at + j, 12), 0.02 * length * sr(at + j, 13)) : ([0, 0, 0] as Point);
      points.push([
        start[0] + dir[0] * span * s + o[0],
        start[1] + dir[1] * span * s + o[1],
        start[2] + dir[2] * span * s + o[2],
      ]);
      w.push(mw[from] * 0.45 * (1 - s));
    }
    out.push({ points, width: w });
  }
  return out;
}

/**
 * Slash: a thin crescent arc whose chord is the quad's axis and whose bulge leans out of
 * the quad's plane (toward +Z or -Z by instance), so the sweep has depth from the side and
 * from above. Blade width: zero at both ends, widest just past the middle.
 */
export function slashArc(center: Point, axis: Point, length: number, width: number, instance: number): Polyline {
  const [ax, ay, az] = axis;
  // In-plane perpendicular of the axis, then lean it 60 degrees out of the plane.
  const px = ay,
    py = -ax,
    lean = instance % 2 ? -1 : 1;
  const b: Point = [px * 0.5, py * 0.5, 0.866 * lean];
  const radius = 0.62 * length,
    span = 1.9; // radians of the arc
  const sag = Math.cos(span / 2);
  const points: Point[] = [],
    w: number[] = [];
  const n = 19;
  for (let j = 0; j <= n; j++) {
    const s = j / n,
      th = (s - 0.5) * span;
    const along = radius * Math.sin(th),
      out = radius * (Math.cos(th) - sag);
    points.push([
      center[0] + ax * along + b[0] * out,
      center[1] + ay * along + b[1] * out,
      center[2] + az * along + b[2] * out,
    ]);
    w.push(width * Math.sin(Math.PI * s) ** 1.3 * (0.75 + 0.25 * s));
  }
  return { points, width: w };
}

/**
 * Trail: the instance's own recent path, sampled backwards in time (newest first) until
 * it is `length` long. Samples further apart than `gap` (a wrap or a respawn) end it.
 * Width falls off from the head to a fifth at the tail.
 */
export function trail(history: Point[], length: number, width: number, gap: number): Polyline {
  const points: Point[] = [history[0]],
    along: number[] = [0];
  let total = 0;
  for (let k = 1; k < history.length && total < length; k++) {
    const a = points[points.length - 1],
      b = history[k];
    const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    if (d > gap) break;
    let p = b;
    if (total + d > length) {
      const s = (length - total) / d;
      p = [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
    }
    total += Math.min(d, length - total);
    points.push(p);
    along.push(total);
  }
  const w = along.map((d) => width * (1 - 0.8 * (total > 0 ? d / total : 0)));
  return { points, width: w };
}

// Strip pictures: u across, v along (v = 1 at the head). Alpha carries the shape;
// colour is white so the layer tint and the hot core stay in the material.
//   core   lightning: narrow bright core, softer glow across the width
//   edge   slash: sharp leading edge at one side, soft trailing side
//   streak trail: core and glow, fading from the head (v = 1) to the tail
export type StripKind = "core" | "edge" | "streak";
const strips = new Map<string, T.Texture>();
export function stripTexture(kind: StripKind) {
  let texture = strips.get(kind);
  if (texture) return texture;
  const w = 64,
    h = kind === "streak" ? 32 : 4;
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const along = (y + 0.5) / h;
    for (let x = 0; x < w; x++) {
      const u = (x + 0.5) / w,
        d = Math.abs(u - 0.5) * 2;
      let a: number;
      if (kind === "core") a = (Math.exp(-((d / 0.056) ** 2)) + 0.38 * Math.exp(-((d / 0.24) ** 2)) + 0.04 * Math.exp(-((d / 0.47) ** 2))) * (1-d*d)**2;
      else if (kind === "edge")
        a = u < 0.1 ? Math.exp(-(((u - 0.1) / 0.03) ** 2)) : Math.exp(-(((u - 0.1) / 0.035) ** 2)) + 0.5 * (1 - u) ** 1.6;
      else a = (Math.exp(-((d / 0.14) ** 2)) + 0.4 * Math.exp(-((d / 0.6) ** 2))) * along ** 1.4;
      const o = (y * w + x) * 4;
      data[o] = data[o + 1] = data[o + 2] = 255;
      data[o + 3] = Math.round(255 * Math.min(1, a));
    }
  }
  texture = new T.DataTexture(data, w, h);
  texture.colorSpace = T.SRGBColorSpace;
  texture.magFilter = texture.minFilter = T.LinearFilter;
  texture.wrapT = T.ClampToEdgeWrapping;
  texture.needsUpdate = true;
  strips.set(kind, texture);
  return texture;
}

/**
 * A layer's ribbons in one dynamic mesh. Each polyline becomes a strip of two vertices
 * per point plus a cap at each end; the vertex shader widens it across the view
 * direction, side = normalize(cross(tangent, toCamera)), and extends the caps along the
 * tangent so a ribbon seen end-on still covers its width.
 */
export function createRibbons(capacity: number) {
  const vertices = capacity * 2;
  const geometry = new T.BufferGeometry();
  const position = new Float32Array(vertices * 3),
    tangent = new Float32Array(vertices * 3),
    side = new Float32Array(vertices),
    cap = new Float32Array(vertices),
    width = new Float32Array(vertices),
    uv = new Float32Array(vertices * 2);
  const index = new Uint32Array(capacity * 6);
  geometry.setAttribute("position", new T.BufferAttribute(position, 3).setUsage(T.DynamicDrawUsage));
  geometry.setAttribute("ribbonTangent", new T.BufferAttribute(tangent, 3).setUsage(T.DynamicDrawUsage));
  geometry.setAttribute("ribbonSide", new T.BufferAttribute(side, 1).setUsage(T.DynamicDrawUsage));
  geometry.setAttribute("ribbonCap", new T.BufferAttribute(cap, 1).setUsage(T.DynamicDrawUsage));
  geometry.setAttribute("ribbonWidth", new T.BufferAttribute(width, 1).setUsage(T.DynamicDrawUsage));
  geometry.setAttribute("uv", new T.BufferAttribute(uv, 2).setUsage(T.DynamicDrawUsage));
  geometry.setIndex(new T.BufferAttribute(index, 1).setUsage(T.DynamicDrawUsage));
  let v = 0,
    i = 0;
  const put = (p: Point, t: Point, s: number, c: number, wd: number, along: number) => {
    position.set(p, v * 3);
    tangent.set(t, v * 3);
    side[v] = s;
    cap[v] = c;
    width[v] = wd;
    uv[v * 2] = s > 0 ? 1 : 0;
    uv[v * 2 + 1] = along;
    v++;
  };
  return {
    geometry,
    begin() {
      v = i = 0;
    },
    /** Points run from head (v = 1) to tail (v = 0). */
    add(line: Polyline) {
      const { points, width: w } = line;
      const n = points.length;
      if (n < 1 || v + (n + 2) * 2 > vertices) return;
      const tangentAt = (k: number): Point => {
        const a = points[Math.max(0, k - 1)],
          b = points[Math.min(n - 1, k + 1)];
        const d: Point = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        const l = Math.hypot(...d);
        return l > 1e-9 ? [d[0] / l, d[1] / l, d[2] / l] : [0, 1, 0];
      };
      const first = v;
      // Head cap, the points, tail cap.
      for (let k = -1; k <= n; k++) {
        const j = Math.max(0, Math.min(n - 1, k)),
          t = tangentAt(j);
        const c = k < 0 ? 1 : k >= n ? -1 : 0;
        const along = n === 1 ? 0.5 : 1 - j / (n - 1);
        // Caps sample the middle of the strip picture (its section), not its edges.
        const a = k < 0 || k >= n ? 0.5 : along;
        put(points[j], t, -1, c, w[j] / 2, a);
        put(points[j], t, 1, c, w[j] / 2, a);
      }
      for (let k = 0; k < n + 1; k++) {
        const a = first + 2 * k;
        index.set([a, a + 1, a + 2, a + 1, a + 3, a + 2], i);
        i += 6;
      }
    },
    end() {
      geometry.setDrawRange(0, i);
      for (const name of ["position", "ribbonTangent", "ribbonSide", "ribbonCap", "ribbonWidth", "uv"])
        (geometry.getAttribute(name) as T.BufferAttribute).needsUpdate = true;
      geometry.index!.needsUpdate = true;
      geometry.boundingSphere = null;
      return { vertices: v };
    },
  };
}

/** Widen ribbons in the vertex shader; keep Three's colour, fog and opacity handling. */
export function ribbonMaterial(material: T.MeshBasicMaterial, whiteCore: number, face: { value: number }) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.ribbonWhite = { value: whiteCore };
    shader.uniforms.ribbonFace = face;
    shader.vertexShader =
      "attribute vec3 ribbonTangent;\nattribute float ribbonSide;\nattribute float ribbonCap;\nattribute float ribbonWidth;\nuniform float ribbonFace;\n" +
      FACE_TURN +
      shader.vertexShader.replace(
        "#include <project_vertex>",
        `mat4 turn = ribbonFace > 0.5 ? faceTurn() : mat4(1.0);
        vec4 mvPosition = modelViewMatrix * turn * vec4(position, 1.0);
        vec3 dir = (modelViewMatrix * turn * vec4(ribbonTangent, 0.0)).xyz;
        float scale = length(modelViewMatrix[0].xyz);
        float dl = length(dir);
        dir = dl > 1e-7 ? dir / dl : vec3(0.0, 1.0, 0.0);
        vec3 toCamera = normalize(-mvPosition.xyz);
        vec3 across = cross(dir, toCamera);
        float al = length(across);
        across = al > 1e-4 ? across / al : vec3(1.0, 0.0, 0.0);
        float halfWidth = ribbonWidth * scale;
        // Seen end-on a ribbon would vanish. Its caps then grow along the on-screen
        // tangent to a square of its width; seen from the side they stay at the ends.
        vec3 screenDir = dir - toCamera * dot(dir, toCamera);
        float sl = length(screenDir);
        screenDir = sl > 1e-4 ? screenDir / sl : cross(across, toCamera);
        float endOn = 1.0 - smoothstep(0.15, 0.6, sl);
        mvPosition.xyz += across * ribbonSide * halfWidth + screenDir * ribbonCap * halfWidth * endOn;
        gl_Position = projectionMatrix * mvPosition;`,
      );
    shader.fragmentShader =
      "uniform float ribbonWhite;\n" +
      shader.fragmentShader.replace(
        "#include <map_fragment>",
        `#include <map_fragment>
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(1.0), ribbonWhite * smoothstep(0.55, 1.0, diffuseColor.a));`,
      );
  };
  material.needsUpdate = true;
}

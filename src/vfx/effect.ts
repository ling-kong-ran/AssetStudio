import * as THREE from "three";

// The compiled effect as the daemon sends it (core_daemon/vfx/compile.py): a header, one block of numbers, pictures.

export type Look = {
  blend: "add" | "mix" | "lit" | "refract";
  colorBy: "life" | "value" | "along" | "across" | "grazing";
  rgba?: boolean; // linear premultiplied colour and coverage, instead of the scalar pattern channels
  lut: number;
  mask: string;
  metalRough?: string;
  metalRoughU?: [number, number, number, number];
  metalRoughV?: [number, number, number, number];
  detailNormal?: string;
  detailNormalU?: [number, number, number, number];
  detailNormalV?: [number, number, number, number];
  occlusion?: string;
  occlusionU?: [number, number, number, number];
  occlusionV?: [number, number, number, number];
  edge: number;
  rim: number;
  roughness: number;
  metallic: number;
  clear: number;
  bump: number;
  response?: number;
  noise: [number, number, number, number];
  scale: [number, number];
  flow: [number, number];
  amount: number;
  warp: number;
  sheet: [number, number, number];
  mapping?: number; // 0 or absent in earlier files: original coordinates, 1: repeat, 2: clip
};
type Table = {
  layer: string;
  order: number;
  first: number;
  frames: number;
  count: number;
  // First texel of the rows, -1 when the lines carry everything themselves.
  rows: number;
  length: number;
  attached: boolean;
  body: boolean;
};
export type InstancesDraw = Table & {
  type: "instances";
  look: Look;
  geometry: number;
  facing: "camera" | "axis" | "none";
  // A body whose own surface bends the picture behind it, unlike a flat picture.
  curved: boolean;
  relief?: boolean;
  // Only of particles that leave the surface of a body: its number in the header's list, the metres between them at the start, the first
  // texel of where and when each of the `born` particles starts (rows of 8), and how much longer a streak is for each metre a second. Their
  // rows have 4 texels (table in core_daemon/vfx/particles.py).
  on?: number;
  offset?: number;
  births?: number;
  born?: number;
  smear?: number;
};
/** A layer on the surface of a body: the number of that in the header's list, and the metres between them. Its rows are counted from
 * the place of the body, along the axes of the effect. */
export type SkinDraw = Table & { type: "skin"; look: Look; on: number; offset: number };
export type StripsDraw = Table & {
  type: "strips";
  look: Look;
  lines: number;
  sets: number;
  strips: number;
  points: number;
  // 2, or 3 when each point carries its own width direction.
  texels: number;
  hold: number;
  facing: "camera" | "flat";
  normal: [number, number, number];
  // Outside places that hold the line, as numbers in the header's list, -1 for none.
  held: [number, number];
  // A line held at both ends: how far apart they were in the design. Its points are told across, up and along.
  chord: number;
  // Length of the line in the design, 0 for a trail, and the length one picture covers, 0 when it is stretched.
  metres: number;
  tile: number;
};
export type VolumeDraw = Table & {
  type: "volume";
  gas: string | null;
  gasFrames: number;
  field: "recorded" | "ellipsoid" | "column" | "slab" | "torus";
  param: number;
  skin: number;
  detail: number;
  detailScale: number;
  drift: [number, number, number];
  ramp: number;
};
export type LightDraw = Table & { type: "light"; shadows: boolean };
export type ShakeDraw = Table & { type: "shake" };
export type Draw = InstancesDraw | SkinDraw | StripsDraw | VolumeDraw | LightDraw | ShakeDraw;
export type Phase = {
  id: string;
  frames: number;
  loop: boolean;
  repeats: number;
  fade: number;
  travel: [number, number, number];
  // Frames that go on after the phase is left, until the last particle is gone.
  tail: number;
  draws: Draw[];
};
export type Shape = {
  vertices: number;
  poseBase?: number;
  poseCount?: number;
  positions: number;
  normals: number;
  uvs: number;
  indices: number;
  count: number;
};
export type EffectHeader = {
  version: 3;
  fps: number;
  total: number;
  // Seconds for which a player has to remember where the effect was.
  memory: number;
  radius: number;
  // Half width and height of the whole effect in metres.
  extent: [number, number];
  markers: Record<string, { phase: string; frame: number }>;
  // Places outside the effect that a game moves. One texel for each preview frame: place, and the way come so far.
  points: { name: string; memory: number; rows: number; frames: number }[];
  // Models outside the effect that a game gives: the shape that stands in for each in the preview, and two texels for each preview frame,
  // where that stands and how it is turned.
  bodies?: { name: string; geometry: number; rows: number; frames: number }[];
  phases: Phase[];
  geometries: Shape[];
  gases: string[];
  notes: string[];
  pictures: Record<string, [number, number]>;
};
export type CompiledEffect = {
  header: EffectHeader;
  floats: Float32Array;
  indices: Uint32Array;
  picture(name: string): Uint8Array<ArrayBuffer>;
};

export function readEffect(bytes: ArrayBuffer): CompiledEffect {
  const view = new DataView(bytes);
  if (bytes.byteLength < 8 || view.getUint32(0, false) !== 0x41565832)
    throw new Error("Not a compiled effect");
  const length = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, length))) as EffectHeader;
  const base = 8 + length;
  for (const phase of header.phases) for (const draw of phase.draws) {
    if (!("look" in draw)) continue;
    for (const key of ["metalRough", "detailNormal", "occlusion"] as const) {
      const image = draw.look[key], u = draw.look[`${key}U`], v = draw.look[`${key}V`];
      if (image === undefined && u === undefined && v === undefined) continue;
      const span = typeof image === "string" && image && Object.hasOwn(header.pictures, image) && header.pictures[image];
      if (!Array.isArray(span) || span.length !== 2 || !span.every(Number.isSafeInteger)
          || span[0] < 0 || span[1] <= 0 || base + span[0] + span[1] > bytes.byteLength)
        throw new Error(`Invalid ${key} texture for ${draw.layer}`);
      if (!u || !v || ![u, v].every(r => Array.isArray(r) && r.length === 4 && r.every(x => Number.isFinite(x) && Number.isFinite(Math.fround(x))))
          || ![0, 1].includes(v[3]) || Math.fround(u[3]) === 0
          || (key === "metalRough" && u[3] !== 1) || (key === "occlusion" && (u[3] < 0 || u[3] > 1)))
        throw new Error(`Invalid ${key} UV transform for ${draw.layer}`);
    }
  }
  // Pictures follow the numbers; the first of them marks where the numbers end.
  const end = Math.min(bytes.byteLength - base, ...Object.values(header.pictures).map(([at]) => at));
  const numbers = bytes.slice(base, base + end);
  return {
    header,
    floats: new Float32Array(numbers),
    indices: new Uint32Array(numbers),
    picture(name) {
      const span = header.pictures[name];
      if (!span) throw new Error(`Effect picture missing: ${name}`);
      return new Uint8Array(bytes.slice(base + span[0], base + span[0] + span[1]));
    },
  };
}

/** One phase as it is at a moment of the preview. */
export type PhaseState = {
  index: number;
  // Frame inside the phase, running past its end while the last particles die out.
  frame: number;
  // Frames since the phase began, and since it was left (-1 while it is running).
  entered: number;
  left: number;
};

/** Which phases are visible at a frame of the preview, where every loop runs its `repeats`. */
export function phasesAt(header: EffectHeader, frame: number): PhaseState[] {
  const out: PhaseState[] = [];
  let start = 0;
  header.phases.forEach((phase, index) => {
    const lasts = phase.frames * phase.repeats;
    const at = frame - start;
    start += lasts;
    if (at < 0) return;
    const last = index === header.phases.length - 1;
    if (at < lasts || (last && phase.loop))
      out.push({ index, frame: phase.loop ? at % phase.frames : at, entered: at, left: -1 });
    else if (at - lasts <= phase.tail)
      out.push({ index, frame: phase.loop ? at % phase.frames : at, entered: at, left: at - lasts });
  });
  return out;
}

export type Vec4 = [number, number, number, number];
/**
 * Between b and c on a smooth line through four places, with the time that passes from one to the next. Where the
 * movement stops or jumps the line never swings past the places. The engines' players do the same.
 */
export function smoothly(a: Vec4, b: Vec4, c: Vec4, d: Vec4, ab: number, bc: number, cd: number, f: number, out: Vec4) {
  const pace = (p: Vec4, q: Vec4, t: number) => (t > 0 ? Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) / t : 0);
  const p0 = pace(a, b, ab), p1 = pace(b, c, bc), p2 = pace(c, d, cd);
  // Slope at a place in units of the stretch b to c, no steeper than three times the slower side.
  const bend = (p: Vec4, q: Vec4, t: number, u: number, v: number) => {
    const full = pace(p, q, t);
    return full > 0 ? (Math.min(1, (3 * Math.min(u, v)) / full) * bc) / t : 0;
  };
  const m = bend(a, c, ab + bc, p0, p1), n = bend(b, d, bc + cd, p1, p2);
  const f2 = f * f, f3 = f2 * f;
  for (let k = 0; k < 3; k++)
    out[k] = (2 * f3 - 3 * f2 + 1) * b[k] + (f3 - 2 * f2 + f) * m * (c[k] - a[k]) + (3 * f2 - 2 * f3) * c[k] + (f3 - f2) * n * (d[k] - b[k]);
  out[3] = b[3] + (c[3] - b[3]) * f;
}

/** The way of an outside place, one row per frame since the effect began: where it is, and how far it has come. */
export type Way = (frame: number) => Vec4;

/** The row of a table with one for each preview frame, and how many turns of the last phase came after them: a loop at the end goes on
 * after the preview, anything else stays where it was. */
function previewRow(header: EffectHeader, last: number, i: number): [row: number, turns: number] {
  const phase = header.phases[header.phases.length - 1], turns = phase.loop && i > last ? Math.ceil((i - last) / phase.frames) : 0;
  return [Math.min(last, Math.max(0, i - turns * phase.frames)), turns];
}

/** Where what stands in for a body is at a frame of the preview, in the effect's own metres. */
export function standInAt({ header, floats }: CompiledEffect, index: number, frame: number, place: THREE.Vector3, turn: THREE.Quaternion) {
  const { rows, frames } = header.bodies![index], i = Math.floor(frame);
  const [a, b] = [i, i + 1].map((n) => (rows + previewRow(header, frames - 1, n)[0] * 2) * 4);
  place.fromArray(floats, a).lerp(new THREE.Vector3().fromArray(floats, b), frame - i);
  turn.fromArray(floats, a + 4).slerp(new THREE.Quaternion().fromArray(floats, b + 4), frame - i);
}

/** The way of an outside place in the preview, in the effect's own metres. */
export function previewed({ header, floats }: CompiledEffect, index: number): Way {
  const point = header.points[index], last = point.frames - 1;
  const phase = header.phases[header.phases.length - 1];
  return (i) => {
    const [row, turns] = previewRow(header, last, i), at = (point.rows + row) * 4;
    const turn = turns ? floats[(point.rows + last) * 4 + 3] - floats[(point.rows + last - phase.frames) * 4 + 3] : 0;
    return [floats[at], floats[at + 1], floats[at + 2], floats[at + 3] + turns * turn];
  };
}

/** The way of something else, such as a bone. It is asked for its place once a frame, and before the effect began it stood still. */
export function wayOf(place: (frame: number) => [number, number, number]): Way {
  const rows: Vec4[] = [];
  return (i) => {
    for (let n = rows.length; n <= Math.max(0, i); n++) {
      const [x, y, z] = place(n), last = rows[n - 1];
      rows.push([x, y, z, last ? last[3] + Math.hypot(x - last[0], y - last[1], z - last[2]) : 0]);
    }
    return rows[Math.max(0, i)];
  };
}

/** A place `offset` metres along the axes of something, however large that is drawn. */
export function offsetFrom(matrix: THREE.Matrix4, offset: readonly [number, number, number]): [number, number, number] {
  const at = new THREE.Vector3(), turn = new THREE.Quaternion();
  matrix.decompose(at, turn, new THREE.Vector3());
  return at.add(new THREE.Vector3(...offset).applyQuaternion(turn)).toArray();
}

/** Where an outside place is between two frames. */
export function pointAt(way: Way, frame: number, out: Vec4) {
  const i = Math.floor(frame);
  smoothly(way(i - 1), way(i), way(i + 1), way(i + 2), 1, 1, 1, frame - i, out);
}

/** Where the effect is at a frame: phases that travel arrive at the origin when the last phase begins. */
export function travelAt(header: EffectHeader, frame: number, out: { set(x: number, y: number, z: number): unknown }) {
  let start = 0, x = 0, y = 0, z = 0;
  for (const phase of header.phases) {
    const lasts = phase.frames * phase.repeats;
    const left = Math.min(lasts, Math.max(0, start + lasts - frame)) / header.fps;
    x -= phase.travel[0] * left;
    y -= phase.travel[1] * left;
    z -= phase.travel[2] * left;
    start += lasts;
  }
  out.set(x, y, z);
}

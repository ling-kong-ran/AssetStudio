// The compiled effect as the daemon sends it (core_daemon/vfx/compile.py): a header, one block of numbers, pictures.

export type Look = {
  blend: "add" | "mix" | "lit" | "refract";
  colorBy: "life" | "value" | "along";
  lut: number;
  mask: string;
  edge: number;
  rim: number;
  roughness: number;
  metallic: number;
  noise: [number, number, number, number];
  scale: [number, number];
  flow: [number, number];
  amount: number;
  warp: number;
  sheet: [number, number, number];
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
};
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
};
export type VolumeDraw = Table & {
  type: "volume";
  gas: string | null;
  gasFrames: number;
  field: "recorded" | "ellipsoid" | "column" | "slab" | "torus";
  param: number;
  detail: number;
  detailScale: number;
  drift: [number, number, number];
  ramp: number;
};
export type LightDraw = Table & { type: "light"; shadows: boolean };
export type ShakeDraw = Table & { type: "shake" };
export type Draw = InstancesDraw | StripsDraw | VolumeDraw | LightDraw | ShakeDraw;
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
  positions: number;
  normals: number;
  uvs: number;
  indices: number;
  count: number;
};
export type EffectHeader = {
  version: 2;
  fps: number;
  total: number;
  // Seconds for which a player has to remember where the effect was.
  memory: number;
  radius: number;
  // Half width and height of the whole effect in metres.
  extent: [number, number];
  markers: Record<string, { phase: string; frame: number }>;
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

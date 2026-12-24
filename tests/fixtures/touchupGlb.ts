import { deflateSync } from "node:zlib";

const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
const crc = (b: Buffer) => {
  let c = 0xffffffff;
  for (const x of b) c = crcTable[(c ^ x) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const chunk = (type: string, data: Buffer) => {
  const t = Buffer.from(type);
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const sum = Buffer.alloc(4);
  sum.writeUInt32BE(crc(Buffer.concat([t, data])));
  return Buffer.concat([len, t, data, sum]);
};

/** An RGBA PNG, square unless a height is given: a grey base with a faint coarse checker, so edits show and an untouched pixel is easy to tell. */
export function png(size: number, pixel: (x: number, y: number) => [number, number, number] = (x, y) => (((x >> 5) + (y >> 5)) & 1 ? [150, 150, 150] : [120, 120, 120]), height = size): Buffer {
  const row = size * 4 + 1;
  const raw = Buffer.alloc(row * height);
  for (let y = 0; y < height; y++) {
    raw[y * row] = 0;
    for (let x = 0; x < size; x++) {
      const [r, g, b] = pixel(x, y);
      raw.set([r, g, b, 255], y * row + 1 + x * 4);
    }
  }
  const head = Buffer.alloc(13);
  head.writeUInt32BE(size, 0);
  head.writeUInt32BE(height, 4);
  head.set([8, 6, 0, 0, 0], 8);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", head), chunk("IDAT", deflateSync(raw, { level: 1 })), chunk("IEND", Buffer.alloc(0))]);
}

export interface Box { name: string; size: [number, number, number]; at: [number, number, number]; region?: [number, number, number, number] }

/** A box whose six faces are six separate blocks of the colour map (4 x 3 cells with a margin), like a real seam layout. */
function box(b: Box) {
  const [w, h, d] = b.size.map((v) => v / 2);
  const faces: Array<{ n: [number, number, number]; c: Array<[number, number, number]>; cell: [number, number] }> = [
    { n: [1, 0, 0], c: [[w, -h, d], [w, -h, -d], [w, h, -d], [w, h, d]], cell: [2, 1] },
    { n: [-1, 0, 0], c: [[-w, -h, -d], [-w, -h, d], [-w, h, d], [-w, h, -d]], cell: [0, 1] },
    { n: [0, 1, 0], c: [[-w, h, d], [w, h, d], [w, h, -d], [-w, h, -d]], cell: [1, 0] },
    { n: [0, -1, 0], c: [[-w, -h, -d], [w, -h, -d], [w, -h, d], [-w, -h, d]], cell: [1, 2] },
    { n: [0, 0, 1], c: [[-w, -h, d], [w, -h, d], [w, h, d], [-w, h, d]], cell: [1, 1] },
    { n: [0, 0, -1], c: [[w, -h, -d], [-w, -h, -d], [-w, h, -d], [w, h, -d]], cell: [3, 1] },
  ];
  const pos: number[] = [], nor: number[] = [], uv: number[] = [], idx: number[] = [];
  const [x0, y0, x1, y1] = b.region ?? [0, 0, 1, 1];
  faces.forEach((f, i) => {
    const cw = (x1 - x0) / 4, ch = (y1 - y0) / 3, m = 0.12;
    const u0 = x0 + f.cell[0] * cw + cw * m, v0 = y0 + f.cell[1] * ch + ch * m, u1 = x0 + (f.cell[0] + 1) * cw - cw * m, v1 = y0 + (f.cell[1] + 1) * ch - ch * m;
    const corners: Array<[number, number]> = [[u0, v1], [u1, v1], [u1, v0], [u0, v0]];
    f.c.forEach((p, k) => { pos.push(p[0] + b.at[0], p[1] + b.at[1], p[2] + b.at[2]); nor.push(...f.n); uv.push(...corners[k]); });
    idx.push(i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3);
  });
  return { pos, nor, uv, idx };
}

export const PARTS: Box[] = [
  { name: "base", size: [2, 0.4, 2], at: [0, 0.2, 0], region: [0, 0, 0.5, 1] },
  // Floats 0.9 above the base.
  { name: "lid", size: [0.8, 0.2, 0.8], at: [0, 1.4, 0], region: [0.5, 0, 1, 0.5] },
  // Sinks 0.3 into the base.
  { name: "pin", size: [0.2, 1, 0.2], at: [0.6, 0.6, 0.6], region: [0.5, 0.5, 1, 1] },
];

/** A textured GLB with the three parts above, all sharing one material and one colour map of `texture` pixels. */
export const touchupGlb = (texture = 256): Buffer => boxesGlb(PARTS, texture);

/** A textured GLB with one flat, named node per box, all sharing one material and one colour map. */
export function boxesGlb(boxes: Box[], texture = 256): Buffer {
  // Geometry is centred on each node, which carries the position, the way assembled parts are.
  const parts = boxes.map((p) => box({ ...p, at: [0, 0, 0] }));
  const image = png(texture);
  const chunks: Buffer[] = [];
  const views: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const accessors: unknown[] = [];
  const add = (b: Buffer) => {
    const at = chunks.reduce((n, c) => n + c.length, 0);
    views.push({ buffer: 0, byteOffset: at, byteLength: b.length });
    chunks.push(b, Buffer.alloc((4 - (b.length % 4)) % 4));
    return views.length - 1;
  };
  const meshes: unknown[] = [];
  parts.forEach((p) => {
    const pos = new Float32Array(p.pos), nor = new Float32Array(p.nor), uv = new Float32Array(p.uv), idx = new Uint16Array(p.idx);
    const xs = [0, 1, 2].map((k) => p.pos.filter((_, i) => i % 3 === k));
    const base = accessors.length;
    accessors.push(
      { bufferView: add(Buffer.from(pos.buffer)), componentType: 5126, count: 24, type: "VEC3", min: xs.map((a) => Math.min(...a)), max: xs.map((a) => Math.max(...a)) },
      { bufferView: add(Buffer.from(nor.buffer)), componentType: 5126, count: 24, type: "VEC3" },
      { bufferView: add(Buffer.from(uv.buffer)), componentType: 5126, count: 24, type: "VEC2" },
      { bufferView: add(Buffer.from(idx.buffer)), componentType: 5123, count: 36, type: "SCALAR" },
    );
    meshes.push({ primitives: [{ attributes: { POSITION: base, NORMAL: base + 1, TEXCOORD_0: base + 2 }, indices: base + 3, material: 0 }] });
  });
  const imageView = add(image);
  const bin = Buffer.concat(chunks);
  const json = {
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: boxes.map((_, i) => i) }],
    nodes: boxes.map((p, i) => ({ name: p.name, mesh: i, translation: p.at })),
    meshes, materials: [{ name: "skin", pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: 0.8 } }],
    textures: [{ source: 0 }], images: [{ bufferView: imageView, mimeType: "image/png" }],
    buffers: [{ byteLength: bin.length }], bufferViews: views, accessors,
  };
  const text = JSON.stringify(json);
  const jb = Buffer.from(text.padEnd(Math.ceil(text.length / 4) * 4, " "));
  const header = Buffer.alloc(12);
  header.writeUInt32LE(0x46546c67, 0); header.writeUInt32LE(2, 4); header.writeUInt32LE(12 + 8 + jb.length + 8 + bin.length, 8);
  const j = Buffer.alloc(8); j.writeUInt32LE(jb.length, 0); j.writeUInt32LE(0x4e4f534a, 4);
  const b = Buffer.alloc(8); b.writeUInt32LE(bin.length, 0); b.writeUInt32LE(0x004e4942, 4);
  return Buffer.concat([header, j, jb, b, bin]);
}

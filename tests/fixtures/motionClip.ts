/** Three joints with a colon in their names and no rig map: a clip as it comes out of another program. The library keeps
 *  one asset per content, so the name is part of the file. */
export function unmappedClip(name: string): Buffer {
  const values = Buffer.from(new Float32Array([0, 0.5, 1, 0, 0, 0, 1, 0, 0.1, 0, 0.995, 0, 0, 0, 1]).buffer);
  const json = {
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: [{ name: "rig:Root", children: [1] }, { name: "rig:Pelvis", translation: [0, 1, 0], children: [2] }, { name: "rig:Chest", translation: [0, 0.4, 0] }],
    buffers: [{ byteLength: values.length }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 12 }, { buffer: 0, byteOffset: 12, byteLength: 48 }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: "SCALAR", min: [0], max: [1] },
      { bufferView: 1, componentType: 5126, count: 3, type: "VEC4" },
    ],
    animations: [{ name, samplers: [{ input: 0, output: 1 }], channels: [{ sampler: 0, target: { node: 2, path: "rotation" } }] }],
  };
  let text = Buffer.from(JSON.stringify(json));
  text = Buffer.concat([text, Buffer.alloc((4 - (text.length % 4)) % 4, 0x20)]);
  const head = Buffer.alloc(12), a = Buffer.alloc(8), b = Buffer.alloc(8);
  head.write("glTF"); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + text.length + values.length, 8);
  a.writeUInt32LE(text.length, 0); a.write("JSON", 4);
  b.writeUInt32LE(values.length, 0); b.write("BIN\0", 4);
  return Buffer.concat([head, a, text, b, values]);
}

/** The same clip as another file. A joint map stays with the content of a file after the asset is deleted, so what an earlier
 *  run has saved would still be there for the same bytes. */
export function anotherFile(glb: Buffer, change?: (doc: {
  nodes: Array<{ name?: string; skin?: number }>;
  skins: Array<{ joints: number[] }>;
  scenes: Array<{ nodes: number[] }>;
  scene: number;
}) => void): Buffer {
  const end = 20 + glb.readUInt32LE(12), json = JSON.parse(glb.toString("utf8", 20, end));
  change?.(json);
  json.asset.extras = { ...json.asset.extras, file: crypto.randomUUID() };
  let text = Buffer.from(JSON.stringify(json));
  text = Buffer.concat([text, Buffer.alloc((4 - (text.length % 4)) % 4, 0x20)]);
  const head = Buffer.from(glb.subarray(0, 20));
  head.writeUInt32LE(20 + text.length + glb.length - end, 8);
  head.writeUInt32LE(text.length, 12);
  return Buffer.concat([head, text, glb.subarray(end)]);
}

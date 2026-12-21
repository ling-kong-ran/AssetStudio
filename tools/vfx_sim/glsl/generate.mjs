#!/usr/bin/env node
// Translates the gas solver's WGSL kernels (src/vfxSim/kernels) to GLSL for
// the Blender host (tools/vfx_sim/blender/run.py). See docs/VFX_SIM.md.
//
// naga-wasm is not a project dependency. Install it into any folder first:
//
//   npm install --prefix /tmp/naga --no-save --no-package-lock naga-wasm@31.1.0
//   node tools/vfx_sim/glsl/generate.mjs --naga /tmp/naga/node_modules/naga-wasm
//   node tools/vfx_sim/glsl/generate.mjs --naga /tmp/naga/node_modules/naga-wasm --check
//   node tools/vfx_sim/glsl/generate.mjs --check      (hashes only, no naga needed)
//
// For every kernel K it writes K.glsl (the compute source for
// GPUShaderCreateInfo.compute_source) and K.json (the interface Blender's
// create-info API declares through Python calls: uniform block with std140
// offsets, samplers, images with format and access, shared variables and
// structs for typedef_source, work-group size), plus manifest.json with the
// SHA-256 of every WGSL input. Each kernel is common.wgsl + "\n" + K.wgsl,
// exactly as src/vfxSim/gpu.ts compiles it.
//
// Rewrites of naga's GLSL 450 output, all mechanical:
//   - #version, #extension and the local_size layout line are dropped
//     (Blender adds its own header; the size goes to K.json).
//   - struct definitions and `shared` variables move to K.json "typedef":
//     Blender's source preprocessor drops `shared` lines from compute_source.
//   - resource declarations are dropped and renamed: the uniform block
//     instance becomes P (as in WGSL), each texture or image binding becomes
//     g_<WGSL name>. Blender declares them from K.json.
//   - the only storage buffer (peak.wgsl, array<atomic<u32>, 4>) becomes an
//     r32ui image of 4 x 1 texels, because Blender's Python API has no storage
//     buffers; atomicMax(buf[i], v) becomes imageAtomicMax(img, ivec2(i, 0), v).
//     Same values, same atomic max.
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "../../..");
const KERNELS = join(ROOT, "src/vfxSim/kernels");
const NAGA_VERSION = "31.1.0";
const OPTIONS = { version: "450", stage: "compute", entryPoint: "main" };

const FORMATS = { r32float: "R32F", rgba16float: "RGBA16F", rgba32float: "RGBA32F" };
const GLSL_FORMATS = { r32f: "R32F", rgba16f: "RGBA16F", rgba32f: "RGBA32F" };
const DIMS = { "3d": "3D", "2d": "2D" };

function args() {
  const o = { check: false, naga: process.env.NAGA_WASM ?? null };
  const a = process.argv.slice(2);
  for (let i = 0; i < a.length; i++) {
    if (a[i] === "--check") o.check = true;
    else if (a[i] === "--naga") o.naga = a[++i];
    else {
      console.error(`unknown argument ${a[i]}`);
      process.exit(2);
    }
  }
  return o;
}

const sha256 = (text) => createHash("sha256").update(text, "utf8").digest("hex");

function kernelNames() {
  return readdirSync(KERNELS)
    .filter((f) => f.endsWith(".wgsl") && f !== "common.wgsl")
    .map((f) => f.slice(0, -5))
    .sort();
}

function sources(name) {
  const common = readFileSync(join(KERNELS, "common.wgsl"), "utf8");
  const body = readFileSync(join(KERNELS, name + ".wgsl"), "utf8");
  return { common, body, full: common + "\n" + body };
}

// @group(0) @binding(N) var<space> name: type;  from the WGSL source.
function wgslBindings(source) {
  const out = new Map();
  const re = /@group\(0\)\s*@binding\((\d+)\)\s*var(<[^>]*>)?\s+(\w+)\s*:\s*([^;]+);/g;
  for (const m of source.matchAll(re)) out.set(Number(m[1]), { name: m[3], space: m[2] ?? "", type: m[4].trim() });
  return out;
}

const STD140 = { float: [4, 4], int: [4, 4], uint: [4, 4], vec2: [8, 8], vec3: [16, 12], vec4: [16, 16], ivec4: [16, 16], uvec4: [16, 16] };

function structFields(text) {
  const fields = [];
  let offset = 0;
  for (const m of text.matchAll(/^\s*(\w+)\s+(\w+)\s*;/gm)) {
    const [align, size] = STD140[m[1]] ?? [];
    if (!align) throw new Error(`no std140 rule for ${m[1]}`);
    offset = Math.ceil(offset / align) * align;
    fields.push({ name: m[2], type: m[1], offset });
    offset += size;
  }
  return { fields, size: Math.ceil(offset / 16) * 16 };
}

function translateKernel(naga, name) {
  const src = sources(name);
  const { code } = naga.translate({ from: "wgsl", to: "glsl", source: src.full, writeOptions: OPTIONS });
  const wgsl = wgslBindings(src.body);
  wgsl.set(0, { name: "P", space: "<uniform>", type: "Params" });
  let text = code.replace(/\r\n/g, "\n");
  const typedef = [];
  const structs = {};
  const iface = { uniformBuffers: [], samplers: [], images: [] };
  const renames = new Map();
  let workGroup = null;
  let storage = null;

  text = text.replace(/^#version.*\n/m, "").replace(/^#extension.*\n/gm, "");
  text = text.replace(/^layout\(local_size_x = (\d+), local_size_y = (\d+), local_size_z = (\d+)\) in;\n/m, (_, x, y, z) => {
    workGroup = [Number(x), Number(y), Number(z)];
    return "";
  });
  if (!workGroup) throw new Error(`${name}: no work-group size`);
  text = text.replace(/^struct (\w+) \{\n[\s\S]*?\n\};\n/gm, (block, type) => {
    typedef.push(block);
    structs[type] = block;
    return "";
  });
  text = text.replace(/^shared .*;\n/gm, (line) => {
    typedef.push(line);
    return "";
  });
  const binding = (ident) => {
    const m = /^_group_0_binding_(\d+)_cs$/.exec(ident);
    if (!m) throw new Error(`${name}: unexpected resource name ${ident}`);
    const b = Number(m[1]);
    const w = wgsl.get(b);
    if (!w) throw new Error(`${name}: binding ${b} not in the WGSL source`);
    return { b, w };
  };
  text = text.replace(/^layout\(std140\) uniform \w+ \{ (\w+) (\w+); \};\n/gm, (_, type, ident) => {
    const { b } = binding(ident);
    const { fields, size } = structFields(structs[type]);
    iface.uniformBuffers.push({ binding: b, slot: iface.uniformBuffers.length, type, name: "P", size, fields });
    renames.set(ident, "P");
    return "";
  });
  text = text.replace(/^uniform (sampler\w+) (\w+);\n/gm, (_, kind, ident) => {
    const { b, w } = binding(ident);
    const dim = /^texture_(\w+)</.exec(w.type)?.[1];
    if (kind !== `sampler${DIMS[dim]}`) throw new Error(`${name}: ${ident} is ${kind}, WGSL says ${w.type}`);
    const glsl = "g_" + w.name;
    iface.samplers.push({ binding: b, slot: iface.samplers.length, type: `FLOAT_${DIMS[dim]}`, name: glsl, wgsl: `${w.name}: ${w.type}` });
    renames.set(ident, glsl);
    return "";
  });
  text = text.replace(/^layout\((\w+)\) (\w+) uniform image(\w+) (\w+);\n/gm, (_, format, access, dim, ident) => {
    const { b, w } = binding(ident);
    const m = /^texture_storage_(\w+)<(\w+),\s*(\w+)>/.exec(w.type);
    if (!m || FORMATS[m[2]] !== GLSL_FORMATS[format] || DIMS[m[1]] !== dim) throw new Error(`${name}: ${ident} does not match ${w.type}`);
    if (access !== "writeonly" || m[3] !== "write") throw new Error(`${name}: ${ident} access ${access}`);
    const glsl = "g_" + w.name;
    iface.images.push({ binding: b, slot: iface.images.length, format: GLSL_FORMATS[format], type: `FLOAT_${dim}`, access: ["WRITE"], name: glsl, wgsl: `${w.name}: ${w.type}` });
    renames.set(ident, glsl);
    return "";
  });
  text = text.replace(/^layout\(std430\) buffer \w+ \{ uint (\w+)\[(\d+)\]; \};\n/gm, (_, ident, count) => {
    const { b, w } = binding(ident);
    if (!/^array<atomic<u32>,\s*\d+>$/.test(w.type)) throw new Error(`${name}: storage buffer ${w.type} is not an atomic u32 array`);
    const glsl = "g_" + w.name;
    storage = { ident, glsl };
    iface.images.push({
      binding: b, slot: iface.images.length, format: "R32UI", type: "UINT_2D", access: ["READ", "WRITE"], name: glsl, size: [Number(count), 1],
      wgsl: `${w.name}: var<storage, read_write> ${w.type}`, note: "storage buffer of u32 atomics as an r32ui image, element i at texel (i, 0)",
    });
    return "";
  });
  if (storage) {
    const re = new RegExp(`\\batomic(\\w+)\\(${storage.ident}\\[(\\w+)\\], `, "g");
    text = text.replace(re, (_, op, index) => `imageAtomic${op}(${storage.glsl}, ivec2(${index}, 0), `);
    if (new RegExp(`\\b${storage.ident}\\b`).test(text)) throw new Error(`${name}: storage buffer used outside an atomic`);
  }
  for (const [from, to] of renames) {
    if (new RegExp(`\\b${to}\\b`).test(text)) throw new Error(`${name}: ${to} already names something in the GLSL`);
    text = text.replace(new RegExp(`\\b${from}\\b`, "g"), to);
  }
  const leftover = /^(uniform|layout|buffer|in |out |#).*$/m.exec(text);
  if (leftover) throw new Error(`${name}: unhandled declaration ${leftover[0]}`);
  if (/_group_\d+_binding_/.test(text)) throw new Error(`${name}: unrenamed resource`);
  text = text.replace(/^\n+/, "").replace(/\n{3,}/g, "\n\n").replace(/\n*$/, "\n");

  const header =
    `// Generated by tools/vfx_sim/glsl/generate.mjs from src/vfxSim/kernels/common.wgsl + ${name}.wgsl\n` +
    `// with naga-wasm ${NAGA_VERSION} (GLSL 450). Do not edit; regenerate. Interface: ${name}.json\n\n`;
  const json = {
    kernel: name,
    source: { files: ["src/vfxSim/kernels/common.wgsl", `src/vfxSim/kernels/${name}.wgsl`], joined: "common + \"\\n\" + kernel", sha256: sha256(src.full) },
    naga: { package: "naga-wasm", version: NAGA_VERSION, options: OPTIONS },
    localGroupSize: workGroup,
    typedef: typedef.join("\n"),
    uniformBuffers: iface.uniformBuffers,
    samplers: iface.samplers,
    images: iface.images,
    bindings: [...wgsl.keys()].sort((a, b) => a - b).filter((b) => b > 0).map((b) => {
      const s = iface.samplers.find((x) => x.binding === b);
      const i = iface.images.find((x) => x.binding === b);
      return { binding: b, wgsl: wgsl.get(b).name, kind: s ? "sampler" : i ? "image" : "unused", name: (s ?? i)?.name ?? null };
    }),
  };
  return { glsl: header + text, json: JSON.stringify(json, null, 1) + "\n", hash: json.source.sha256 };
}

async function loadNaga(path) {
  if (!path) return null;
  const dir = resolve(path);
  const pkg = JSON.parse(readFileSync(join(dir, "package.json"), "utf8"));
  if (pkg.name !== "naga-wasm" || pkg.version !== NAGA_VERSION)
    throw new Error(`${dir} is ${pkg.name}@${pkg.version}, the committed GLSL was made with naga-wasm@${NAGA_VERSION}`);
  return import(pathToFileURL(join(dir, "dist/node.js")).href);
}

async function main() {
  const o = args();
  const naga = await loadNaga(o.naga);
  const names = kernelNames();
  const manifest = {
    about: "GLSL of the gas solver kernels for the Blender host; generated, do not edit. See docs/VFX_SIM.md.",
    generator: "tools/vfx_sim/glsl/generate.mjs",
    naga: `naga-wasm@${NAGA_VERSION}`,
    kernels: Object.fromEntries(names.map((n) => [n, sha256(sources(n).full)])),
  };
  const manifestText = JSON.stringify(manifest, null, 1) + "\n";
  if (o.check) {
    const problems = [];
    const read = (f) => (existsSync(join(HERE, f)) ? readFileSync(join(HERE, f), "utf8") : null);
    if (read("manifest.json") !== manifestText) problems.push("manifest.json: WGSL sources changed since the GLSL was generated (hash mismatch) or kernel list differs");
    if (naga)
      for (const n of names) {
        const out = translateKernel(naga, n);
        if (read(`${n}.glsl`) !== out.glsl) problems.push(`${n}.glsl differs from a fresh translation`);
        if (read(`${n}.json`) !== out.json) problems.push(`${n}.json differs from a fresh translation`);
      }
    if (problems.length) {
      console.error("vfx glsl: OUT OF DATE\n  " + problems.join("\n  ") + "\nRegenerate with node tools/vfx_sim/glsl/generate.mjs --naga <naga-wasm folder>");
      process.exit(1);
    }
    console.log(`vfx glsl: ${names.length} kernels up to date (${naga ? "full retranslation" : "source hashes only; pass --naga for a full comparison"})`);
    return;
  }
  if (!naga) {
    console.error("generate.mjs needs naga-wasm: --naga <folder of naga-wasm> or NAGA_WASM=<folder>; see the header of this file.");
    process.exit(2);
  }
  for (const n of names) {
    const out = translateKernel(naga, n);
    writeFileSync(join(HERE, `${n}.glsl`), out.glsl);
    writeFileSync(join(HERE, `${n}.json`), out.json);
  }
  writeFileSync(join(HERE, "manifest.json"), manifestText);
  console.log(`vfx glsl: wrote ${names.length} kernels to ${HERE}`);
}

main().catch((e) => {
  console.error(e?.formatted ?? e?.stack ?? String(e));
  process.exit(1);
});

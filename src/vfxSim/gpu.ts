import common from "./kernels/common.wgsl?raw";
import source from "./kernels/source.wgsl?raw";
import curl from "./kernels/curl.wgsl?raw";
import cellforce from "./kernels/cellforce.wgsl?raw";
import apply from "./kernels/apply.wgsl?raw";
import divergence from "./kernels/divergence.wgsl?raw";
import jacobi from "./kernels/jacobi.wgsl?raw";
import project from "./kernels/project.wgsl?raw";
import advectBack from "./kernels/advect_back.wgsl?raw";
import advectFwd from "./kernels/advect_fwd.wgsl?raw";
import maccormack from "./kernels/maccormack.wgsl?raw";
import advectVel from "./kernels/advect_vel.wgsl?raw";
import peak from "./kernels/peak.wgsl?raw";
import restrict from "./kernels/restrict.wgsl?raw";
import prolong from "./kernels/prolong.wgsl?raw";
import exportFields from "./kernels/export.wgsl?raw";
import flow from "./kernels/flow.wgsl?raw";
import gather from "./kernels/gather.wgsl?raw";
import faces from "./kernels/faces.wgsl?raw";
import near from "./kernels/near.wgsl?raw";
import cling from "./kernels/cling.wgsl?raw";
import share from "./kernels/share.wgsl?raw";
import hold from "./kernels/hold.wgsl?raw";
import bounds from "./kernels/bounds.wgsl?raw";
import relax from "./kernels/relax.wgsl?raw";
import move from "./kernels/move.wgsl?raw";
import portion from "./kernels/portion.wgsl?raw";
import show from "./kernels/show.wgsl?raw";
import { PARAMS } from "./params";

export const KERNELS = {
  source, curl, cellforce, apply, divergence, jacobi, restrict, prolong, project,
  advect_back: advectBack, advect_fwd: advectFwd, maccormack, advect_vel: advectVel,
  peak, export: exportFields, flow,
  gather, faces, near, cling, share, hold, bounds, relax, move, portion, show,
};
export type KernelName = keyof typeof KERNELS;

// Every format here also exists as a Vulkan storage image format.
export type FieldFormat = "r32float" | "rgba32float";

export class SimError extends Error {}
/** This browser has nothing to compute on, as opposed to a run that went wrong. */
export class NoCardError extends SimError {}

// Validation errors raised by any device; the solver checks this each frame.
export const errors: string[] = [];

export async function openDevice(minDim = 0) {
  if (typeof navigator === "undefined" || !navigator.gpu)
    throw new NoCardError("WebGPU is not available in this browser (navigator.gpu is missing). Chromium needs --enable-unsafe-webgpu on Linux.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new NoCardError("No WebGPU adapter. On a machine without a GPU, start Chromium with --use-webgpu-adapter=swiftshader and an X display.");
  const need = {
    maxTextureDimension3D: minDim,
    maxStorageTexturesPerShaderStage: 4,
    maxSampledTexturesPerShaderStage: 4,
    maxComputeInvocationsPerWorkgroup: 64,
  };
  for (const [key, value] of Object.entries(need)) {
    const have = adapter.limits[key as keyof GPUSupportedLimits] as number;
    if (have < value) throw new NoCardError(`WebGPU adapter limit ${key} is ${have}, the simulation needs ${value}.`);
  }
  const limits: Record<string, number> = {};
  for (const key of ["maxBufferSize", "maxStorageBufferBindingSize", "maxTextureDimension3D", "maxTextureDimension2D"])
    limits[key] = adapter.limits[key as keyof GPUSupportedLimits] as number;
  const device = await adapter.requestDevice({ requiredLimits: limits });
  const info = adapter.info ?? ({} as GPUAdapterInfo);
  device.addEventListener("uncapturederror", (e) => {
    const message = (e as GPUUncapturedErrorEvent).error.message;
    errors.push(message);
    console.error("WebGPU error: " + message);
  });
  void device.lost.then((l) => {
    if (l.reason === "destroyed") return;
    const message = `WebGPU device lost: ${l.message}`;
    errors.push(message);
    console.error(message);
  });
  return {
    device,
    adapter: {
      vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description,
      features: [...adapter.features].sort(), limits,
    },
  };
}

type Binding = { binding: number; layout: Omit<GPUBindGroupLayoutEntry, "binding"> };

// Bindings are read from the kernel source so the .wgsl files stay the only
// description of each kernel's interface.
function parseBindings(source: string): Binding[] {
  const out: Binding[] = [];
  const re = /@binding\((\d+)\)\s*var(<[^>]*>)?\s+\w+\s*:\s*([^;]+);/g;
  for (const m of source.matchAll(re)) {
    const binding = Number(m[1]);
    const space = m[2] ?? "";
    const type = m[3].trim();
    let layout: Binding["layout"];
    if (space.includes("uniform")) layout = { visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } };
    else if (space.includes("storage")) layout = { visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } };
    else if (type.startsWith("texture_storage_")) {
      const [, dim, format] = type.match(/texture_storage_(\w+)<(\w+)/)!;
      layout = { visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: format as GPUTextureFormat, viewDimension: dim as GPUTextureViewDimension } };
    } else if (type.startsWith("texture_")) {
      const [, dim] = type.match(/texture_(\w+)</)!;
      layout = { visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float", viewDimension: dim as GPUTextureViewDimension } };
    } else throw new Error(`Unknown binding type ${type}`);
    out.push({ binding, layout });
  }
  return out.sort((a, b) => a.binding - b.binding);
}

export type Resource = GPUTexture | GPUBuffer;

export class Kernels {
  readonly uniform: GPUBuffer;
  private pipes = new Map<KernelName, { pipeline: GPUComputePipeline; layout: GPUBindGroupLayout; size: number[] }>();
  private groups = new Map<string, GPUBindGroup>();
  private ids = new WeakMap<object, number>();
  private next = 1;

  constructor(readonly device: GPUDevice) {
    this.uniform = device.createBuffer({ size: PARAMS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  async compile(names: readonly KernelName[]) {
    const device = this.device;
    device.pushErrorScope("validation");
    for (const name of names) {
      const body = KERNELS[name];
      const code = common + "\n" + body;
      const module = device.createShaderModule({ code, label: name });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === "error");
      if (errors.length)
        throw new SimError(`${name}.wgsl: ${errors.map((e) => `${e.lineNum - common.split("\n").length}:${e.linePos} ${e.message}`).join("; ")}`);
      const entries = [{ binding: 0, layout: { visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" as const } } }, ...parseBindings(body)];
      const layout = device.createBindGroupLayout({ label: name, entries: entries.map((e) => ({ binding: e.binding, ...e.layout })) });
      const pipeline = await device.createComputePipelineAsync({
        label: name,
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module, entryPoint: "main" },
      });
      const size = body.match(/@workgroup_size\(([^)]*)\)/)![1].split(",").map((s) => Number(s.trim()));
      this.pipes.set(name, { pipeline, layout, size });
    }
    const error = await device.popErrorScope();
    if (error) throw new SimError(`Pipeline creation failed: ${error.message}`);
  }

  private id(o: object) {
    let v = this.ids.get(o);
    if (!v) this.ids.set(o, (v = this.next++));
    return v;
  }

  // Dispatches over `extent` threads; resources fill bindings 1, 2, ...
  run(pass: GPUComputePassEncoder, name: KernelName, extent: number[], resources: Resource[]) {
    const pipe = this.pipes.get(name);
    if (!pipe) throw new Error(`Kernel ${name} not compiled`);
    const key = name + ":" + resources.map((r) => this.id(r)).join(",");
    let group = this.groups.get(key);
    if (!group) {
      const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: this.uniform } }];
      resources.forEach((r, i) =>
        entries.push({ binding: i + 1, resource: r instanceof GPUBuffer ? { buffer: r } : r.createView() }),
      );
      group = this.device.createBindGroup({ layout: pipe.layout, entries });
      this.groups.set(key, group);
    }
    pass.setPipeline(pipe.pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(
      Math.ceil(extent[0] / pipe.size[0]),
      Math.ceil((extent[1] ?? 1) / (pipe.size[1] ?? 1)),
      Math.ceil((extent[2] ?? 1) / (pipe.size[2] ?? 1)),
    );
  }
}

export function field(device: GPUDevice, size: number[], format: FieldFormat, label: string) {
  return device.createTexture({
    label, format, dimension: size.length === 3 ? "3d" : "2d",
    size: size as [number, number, number],
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
  });
}

// Reads a whole rgba32float or r32float texture into a tightly packed array,
// x fastest, then y, then z (row 0 of a 2D texture is its first row).
export async function readTexture(device: GPUDevice, texture: GPUTexture) {
  const channels = texture.format === "r32float" ? 1 : 4;
  if (texture.format !== "r32float" && texture.format !== "rgba32float") throw new Error("readTexture needs a 32-bit float texture");
  const w = texture.width, h = texture.height, d = texture.depthOrArrayLayers;
  const row = w * channels * 4;
  const stride = Math.ceil(row / 256) * 256;
  const buffer = device.createBuffer({ size: stride * h * d, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride, rowsPerImage: h }, [w, h, d]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buffer.getMappedRange());
  const out = new Float32Array(w * h * d * channels);
  const bytes = new Uint8Array(out.buffer);
  if (stride === row) bytes.set(src.subarray(0, row * h * d));
  else for (let r = 0; r < h * d; r++) bytes.set(src.subarray(r * stride, r * stride + row), r * row);
  buffer.unmap();
  buffer.destroy();
  return out;
}

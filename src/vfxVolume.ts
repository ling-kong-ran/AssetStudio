import * as T from "three";
import { toneColor } from "./vfxTone";
import { apiBytes, apiJson, errorCode } from "./coreApi";
import { t } from "./i18n";
import {
  evaluateParam,
  integratedRate,
  type VfxGraph,
  type VfxLayer,
} from "./vfx";

// One entry of a volume: a line of public/vfx/volume/manifest.json, or the meta of a delivered preset.
// size is X, Y, Z in voxels.
export type VolumeEntry = {
  file: string;
  size: [number, number, number];
  frames: number;
  fps: number;
  burst: boolean;
  fire?: boolean;
  // Smoke colour multipliers. What the gas is (soot, dust, steam) belongs to the data.
  smoke: [number, number, number];
};
// Whether this account can load a volume right now (core_daemon/vfx_volume.py library()).
export type VolumeState = "available" | "login" | "offline" | "licence" | "locked";
export type VolumeInfo = {
  name: string;
  // The two basic volumes are static files; every other one is a cloud preset served by the daemon.
  bundled: boolean;
  state: VolumeState;
  entry: VolumeEntry;
  i18n?: Record<string, { name?: string; description?: string }>;
};
// Why the volume a design names is not the one drawn. "failed" is a download or decode that went wrong.
export type MissingReason = Exclude<VolumeState, "available"> | "unknown" | "failed";
type Missing = { name: string; reason: MissingReason; basic: string; checked: number };
type Field = {
  kind: string;
  smoke?: [number, number, number];
  image: HTMLImageElement;
  users: Set<() => void>;
  frames?: T.Data3DTexture[];
  error?: string;
  // Set when the basic volume is drawn in place of the named one.
  missing?: Missing;
  url?: string;
};

const fields = new Map<string, Field>();
const LIBRARY_AGE = 5000;
let library: Promise<Map<string, VolumeInfo>> | undefined;
let bundled: Promise<Map<string, VolumeInfo>> | undefined;
let libraryAt = 0;
const tau = 2 * Math.PI;
const fract = (x: number) => x - Math.floor(x);
const clamp = (x: number) => Math.min(1, Math.max(0, x));

// Width, height and the emitter count represented by a unit-density field.
// Each smoke volume replaces an entire sheet cluster. Burn clusters use one
// smaller box for each spatially separated source (up to six).
const presets = {
  single: [1.02, 1.28, 1],
  cluster: [0.76, 1.1, 1],
  updraft: [1.48, 1.95, 6],
  plume: [3.3, 0.8, 10],
  drift: [6.1, 1.15, 9],
  burst: [2.6 / 0.85, 2 / 0.85, 7],
  cloud: [2.6 / 1.15, 2 / 1.15, 6],
} as const;

function profile(layer: VfxLayer, count: number) {
  switch (layer.motion) {
    case "burn":
      return count > 1 ? presets.cluster : presets.single;
    case "billow":
      return layer.shape === "flame" ? presets.burst : presets.cloud;
    case "drift":
      return presets.drift;
    case "plume":
      return presets.plume;
    default:
      return presets.updraft;
  }
}

export function volumeLayer(layer: VfxLayer): boolean {
  if (!layer.volume || layer.texture) return false;
  if (layer.shape === "flame")
    return (
      layer.motion === "billow" ||
      (layer.motion === "burn" &&
        (layer.layout === "center" ||
          layer.layout === "radial" ||
          layer.layout === "grid"))
    );
  return (
    layer.shape === "mist" &&
    (layer.motion === "billow" ||
      layer.motion === "updraft" ||
      layer.motion === "plume" ||
      layer.motion === "drift")
  );
}

export function volumeKind(layer: VfxLayer) {
  return layer.volume!;
}

function bundledVolumes() {
  if (!bundled) {
    const pending = fetch("./vfx/volume/manifest.json")
      .then((r) => {
        if (!r.ok) throw new Error(String(r.status));
        return r.json() as Promise<{ volumes: Record<string, VolumeEntry> }>;
      })
      .then((manifest) => {
        const all = new Map<string, VolumeInfo>();
        for (const [name, entry] of Object.entries(manifest.volumes))
          all.set(name, { name, bundled: true, state: "available", entry });
        return all;
      });
    bundled = pending;
    pending.catch(() => {
      if (bundled === pending) bundled = undefined;
    });
  }
  return bundled;
}

// The merged list: the bundled volumes plus the delivered ones, which come from the daemon with their state.
// Without a daemon only the bundled ones exist.
function volumes() {
  if (!library || Date.now() - libraryAt > LIBRARY_AGE) {
    libraryAt = Date.now();
    const pending = Promise.all([
      bundledVolumes(),
      apiJson<{ volumes: VolumeInfo[] }>("/production/vfx/volumes").then(
        (r) => r.volumes,
        () => [] as VolumeInfo[],
      ),
    ]).then(([base, listed]) => {
      const all = new Map(base);
      for (const info of listed) if (!info.bundled) all.set(info.name, info);
      return all;
    });
    library = pending;
    pending.catch(() => {
      if (library === pending) library = undefined;
    });
  }
  return library;
}

// The volume list as the workshop sees it now, for a picker or a check. Pass true to ask the daemon again.
export function volumeLibrary(refresh = false) {
  if (refresh) library = undefined;
  return volumes();
}

// The basic volume drawn in place of one that cannot be loaded: blast for a one-shot, rise for a loop.
const basicFor = (burst: boolean) => (burst ? "blast" : "rise");

function missingNotice(name: string, reason: MissingReason, basic: string) {
  switch (reason) {
    case "login":
      return t("体积数据「{name}」需要登录账号，当前改用基础体积「{basic}」绘制", { name, basic });
    case "offline":
      return t("体积数据「{name}」还没有下载到本机，当前离线，改用基础体积「{basic}」绘制", { name, basic });
    case "licence":
      return t("体积数据「{name}」无法使用：账号授权已失效，请联网登录。当前改用基础体积「{basic}」绘制", { name, basic });
    case "locked":
      return t("体积数据「{name}」需要先解锁，当前改用基础体积「{basic}」绘制", { name, basic });
    case "unknown":
      return t("找不到体积数据「{name}」，当前改用基础体积「{basic}」绘制", { name, basic });
    default:
      return t("无法载入体积数据「{name}」，当前改用基础体积「{basic}」绘制", { name, basic });
  }
}

// What the design shows now for each volume it names that this account cannot load, one line per volume.
export async function volumeNotices(graph: VfxGraph): Promise<string[]> {
  const all = await volumes().catch(() => undefined);
  const lines = new Map<string, string>();
  for (const layer of graph.layers) {
    if (!layer.visible || !volumeLayer(layer)) continue;
    const name = volumeKind(layer),
      info = all?.get(name);
    if (!all || info?.state === "available" || lines.has(name)) continue;
    lines.set(
      name,
      missingNotice(
        name,
        info?.state ?? "unknown",
        basicFor(info ? info.entry.burst : layer.motion === "billow"),
      ),
    );
  }
  return [...lines.values()];
}

// Told once per volume and reason when a volume turns out to be missing, so the shell can show it as a notice.
const listeners = new Set<(text: string) => void>();
const announced = new Set<string>();
export function onVolumeNotice(listener: (text: string) => void) {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}
function announce(m: Missing) {
  const key = m.name + ":" + m.reason;
  if (announced.has(key)) return;
  announced.add(key);
  const text = missingNotice(m.name, m.reason, m.basic);
  for (const listener of listeners) listener(text);
}

function reasonOf(error: unknown): MissingReason {
  switch (errorCode(error)) {
    case "AUTH_REQUIRED":
      return "login";
    case "ONLINE_REQUIRED":
    case "OFFLINE_NOT_CACHED":
      return "offline";
    case "LICENCE_EXPIRED":
      return "licence";
    case "NOT_ENTITLED":
      return "locked";
    default:
      return "failed";
  }
}

// The PNG scanline holds X within Z. Thus a frame is already a contiguous
// 3D texture with dimensions (X,Z,Y). No CPU shuffling or atlas seams.
function decode(image: HTMLImageElement, entry: VolumeEntry) {
  const [x, height, z] = entry.size,
    frameCount = entry.frames,
    width = x * z;
  if (
    image.naturalWidth !== width ||
    image.naturalHeight !== frameCount * height
  )
    throw new Error("Invalid volume dimensions");
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  return Array.from({ length: frameCount }, (_, i) => {
    ctx.drawImage(image, 0, i * height, width, height, 0, 0, width, height);
    const data = new Uint8Array(
      ctx.getImageData(0, 0, width, height).data.buffer,
    );
    // Each context uploads a frame on first use. Retain it while the field
    // is in use, so playing a loop requires no further texture transfers.
    return texture(data, x, z, height);
  });
}

// The field of a volume name. `burst` only matters when the name is not in the list: it picks the basic volume that
// stands in for it. A volume that cannot be loaded (not signed in, offline and not downloaded, a failed download)
// is replaced by the basic volume of the same kind, and the field says so in `missing`.
function load(kind: string, burst: boolean) {
  const image = new Image();
  const field: Field = { kind, image, users: new Set() };
  let file = kind + ".png";
  function finish() {
    image.onload = image.onerror = null;
    if (field.url) URL.revokeObjectURL(field.url);
    field.url = undefined;
    if (!field.frames)
      field.error = t("无法载入三维烟火数据 {file}，已保留原图层", { file });
    image.removeAttribute("src");
    for (const notify of [...field.users]) notify();
  }
  const stillCurrent = () => fields.get(kind) === field;
  function show(info: VolumeInfo, url: string) {
    file = info.entry.file;
    field.smoke = info.entry.smoke;
    image.onload = () => {
      try {
        field.frames = decode(image, info.entry);
      } catch {
        // Corrupt or unreadable data must never hide the normal material.
      }
      if (!field.frames && !info.bundled) return fallBack("failed");
      finish();
    };
    image.onerror = () => (info.bundled ? finish() : fallBack("failed"));
    image.decoding = "async";
    image.src = url;
  }
  let all: Map<string, VolumeInfo> | undefined;
  function fallBack(reason: MissingReason) {
    if (!stillCurrent()) return;
    const known = all?.get(kind);
    const basic = basicFor(known ? known.entry.burst : burst),
      info = all?.get(basic);
    if (field.url) URL.revokeObjectURL(field.url);
    field.url = undefined;
    field.missing = { name: kind, reason, basic, checked: Date.now() };
    announce(field.missing);
    if (!info) return finish();
    show(info, "./vfx/volume/" + info.entry.file);
  }
  // A basic volume never waits for the daemon: it is drawn as soon as the bundled manifest is read.
  bundledVolumes()
    .then((base) => {
      const info = base.get(kind);
      if (!info) return volumes();
      if (stillCurrent()) {
        all = base;
        show(info, "./vfx/volume/" + info.entry.file);
      }
    })
    .then(
      async (list) => {
        if (!list || !stillCurrent()) return;
        all = list;
        const info = list.get(kind);
        if (!info) return fallBack("unknown");
        if (info.state !== "available") return fallBack(info.state);
        if (info.bundled) return show(info, "./vfx/volume/" + info.entry.file);
        // The daemon downloads and decrypts it in memory; the bytes only ever live in this page.
        let png: ArrayBuffer;
        try {
          png = await apiBytes("/production/vfx/volumes/" + encodeURIComponent(kind) + "/png?preview=1");
        } catch (error) {
          return fallBack(reasonOf(error));
        }
        if (!stillCurrent()) return;
        field.url = URL.createObjectURL(new Blob([png], { type: "image/png" }));
        show(info, field.url);
      },
      () => stillCurrent() && finish(),
    );
  fields.set(kind, field);
  return field;
}

// A field that stands in for a missing volume looks again now and then: after signing in, or back online, the
// real volume replaces the basic one without reopening the design.
function retry(field: Field) {
  if (!field.missing || Date.now() - field.missing.checked < LIBRARY_AGE) return;
  field.missing.checked = Date.now();
  const { name, reason } = field.missing;
  volumes().then((list) => {
    const info = list.get(name);
    if (!info || info.state !== "available" || fields.get(name) !== field) return;
    announced.delete(name + ":" + reason);
    fields.delete(name);
    for (const notify of [...field.users]) notify();
  });
}

function release(field: Field, notify: () => void) {
  field.users.delete(notify);
  if (field.users.size) return;
  field.image.onload = field.image.onerror = null;
  field.image.removeAttribute("src");
  if (field.url) URL.revokeObjectURL(field.url);
  field.frames?.forEach((frame) => frame.dispose());
  if (fields.get(field.kind) === field) fields.delete(field.kind);
}

function texture(data: Uint8Array, width: number, height: number, depth: number) {
  const t = new T.Data3DTexture(data, width, height, depth);
  t.minFilter = t.magFilter = T.LinearFilter;
  t.needsUpdate = true;
  return t;
}

// Small, tileable displacement lattice for detail below the solver spacing.
function fineScale() {
  let state = 7197;
  const data = new Uint8Array(32 ** 3 * 4);
  for (let i = 0; i < data.length; i++) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    data[i] = state >>> 24;
  }
  const t = texture(data, 32, 32, 32);
  t.wrapS = t.wrapT = t.wrapR = T.RepeatWrapping;
  return t;
}

// The engine ports in bridges/vfx (volume.gdshader, VolumeMarch.hlsl) follow
// this shader line by line. Change them together.
const vertexShader = /* glsl */ `
uniform vec3 keyDirection;
varying vec3 entry;
varying vec3 ray;
varying vec3 key;
varying float variation;
varying float viewDepth;
varying float rayDepth;
void main() {
  entry = position + 0.5;
  mat4 localView = modelViewMatrix * instanceMatrix;
  mat4 viewToBox = inverse(localView);
  ray = isOrthographic ? -viewToBox[2].xyz : position - viewToBox[3].xyz;
  key = normalize(mat3(inverse(modelMatrix * instanceMatrix))*keyDirection);
  variation = fract(float(gl_InstanceID)*.618034);
  // Both are affine in the box, so interpolation stays exact.
  viewDepth = (localView * vec4(position, 1.)).z;
  rayDepth = (localView * vec4(ray, 0.)).z;
  gl_Position = projectionMatrix * localView * vec4(position, 1.);
}`;

const fragmentShader = /* glsl */ `
#include <packing>
precision highp sampler3D;
varying vec3 entry;
varying vec3 ray;
varying vec3 key;
varying float variation;
varying float viewDepth;
varying float rayDepth;
uniform sampler3D first, second, noiseGrid;
uniform sampler2D sceneDepth;
uniform float fraction, time, strength, steps, ignition, smokeCover, amount;
uniform float cameraNear, cameraFar;
uniform bool fire, burst, fogBank, band, depthClip;
uniform vec2 depthSize;
uniform vec3 tint, keyColor, smokeShade;

vec3 gasAt(vec3 p) {
  return mix(texture(first,p.xzy).rgb, texture(second,p.xzy).rgb, fraction);
}

void main() {
  vec3 rd = normalize(ray);
  vec3 distanceToExit = mix((mix(vec3(0.), vec3(1.), step(0., rd)) - entry)
                        / rd, vec3(2.), lessThan(abs(rd), vec3(1e-6)));
  float chord = min(distanceToExit.x, min(distanceToExit.y, distanceToExit.z));
  if (depthClip) {
    // Stop at opaque geometry, so the gas meets floors and walls softly.
    float depth = texture(sceneDepth, gl_FragCoord.xy / depthSize).r;
    float sceneZ = isOrthographic
      ? orthographicDepthToViewZ(depth, cameraNear, cameraFar)
      : perspectiveDepthToViewZ(depth, cameraNear, cameraFar);
    float rate = rayDepth / length(ray);
    if (rate < -1e-6) chord = min(chord, (sceneZ - viewDepth) / rate);
  }
  if (chord < 0.001) discard;
  // Interleaved gradient noise avoids banding. Static in screen space so
  // scrubbing back to any frame is exact and playback has no random flicker.
  float jitter = .42 + .16 * fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))));
  float ds = chord / ceil(chord * steps);
  float opacity = 0.;
  vec3 radiance = vec3(0.);
  vec3 edge = tint * tint;
  vec3 coal = edge * edge;
  vec3 hot = vec3(.98,.81,.23) + max(0.,tint.b-tint.r)*vec3(.1,1.2,.45);
  vec3 base = mix(vec3(.23,.285,.41), tint, .54) * smokeShade;
  float transmission = 1.;
  float rim = pow(max(0., dot(rd, key)), 3.);
  for (int i=0; i<192; i++) {
    if (float(i)*ds >= chord || transmission < .006) break;
    vec3 p = entry + rd * ((float(i)+jitter)*ds);
    // Band boxes cover the burning core only. The empty margins of the
    // simulation are cropped before rasterization and never marched.
    if (band) p.xz = (p.xz-.5)*.68+.5;
    // Carry detail out with the pressure wave, then up with the plume.
    // On the looping field all octaves cross whole periods in Y.
    vec3 w = p * vec3(.75,.44,.75) - vec3(0.,time,0.);
    if (burst) {
      vec3 radial = p - vec3(.5,.18+.33*time,.5);
      w = radial * (.54 + .48*exp(-5.*time));
    }
    w.x += variation;
    if (fogBank) w = p * vec3(.22,.6,.31)-vec3(time,0.,0.);
    vec4 fine = texture(noiseGrid, w) - .5;
    vec4 micro = texture(noiseGrid, w*2. + .058*fine.xyz) - .5;
    vec4 grain = texture(noiseGrid, w*4. + .076*micro.xyz + .11*fine.xyz) - .5;
    vec3 warp = fine.xyz + .51*micro.xyz + .25*grain.xyz;
    // Fade displacement at the open boundaries so a vortex cannot bring
    // interior voxels all the way to the face of the proxy box.
    vec3 margin = min(p,1.-p);
    vec3 q = p + warp * (burst ? .11 : .06)
                   * smoothstep(vec3(0.),vec3(.075),margin);
    if (fogBank) {
      q.y = p.y + .084*sin(16.*p.x + 6.283*time + 2.*fine.w);
      q.xz += fine.xy*.12;
    } else if (fire && !burst) {
      // The incandescent front contracts toward the tip as fuel is consumed.
      q.xz = (q.xz-.5)*(.93 + .69*p.y) + .5;
    }
    vec3 gas = gasAt(q);
    if (max(gas.r,gas.g) < .006) continue;
    float turbulence = fine.w + .58*micro.w + .34*grain.w;
    float heat = gas.r * max(0.,1. + turbulence*.94);
    float soot = gas.g * max(0.,1. + .74*turbulence);
    vec3 source;
    float density;
    float cover = 0.;
    if (fire) {
      float h = max(0., heat - (burst ? .08 : .036));
      float front = smoothstep(.04,.17,h)*(1.-smoothstep(.17,.32,h));
      density = 11. * h + 9. * smoothstep(.08,.38,h) + 5. * front;
      float core = smoothstep(.44,1.,h);
      source = mix(coal*.6, edge*5.8, smoothstep(.065,.5,h));
      source += core*core * (tint*5. + hot*2.35) + edge * front * 1.55;
      if (!burst) source *= .43 + .57 * smoothstep(.006,.085,p.y);
      // Cool soot absorbs light in front of the hot gas. Leave its own
      // colour to the editable smoke layer behind this one.
      if (burst) cover = smokeCover * max(0.,soot-1.08*heat) * 98.;
    } else {
      density = (fogBank ? 7.5 : 36.) * soot;
      // Combine baked deep shadows with two live probes toward a world-space
      // key. The lit edges move across eddies when the emitter rotates.
      vec3 nearLight = gasAt(q + key*.021);
      float through = nearLight.g + gasAt(q + key*.081).g;
      float shadow = .35*gas.b + .65*exp(-3.4*through);
      source = base * (.014 + keyColor * (shadow*shadow * (1.48 + .59*rim)));
      if (fogBank) source = tint * (.5 + keyColor * (.48*shadow));
      vec3 bounce = tint / max(.01,max(max(tint.r,tint.g),tint.b));
      source += ignition * bounce * bounce * (.17*heat*heat + .06*nearLight.r + .002) * (1.-shadow*.75);
    }
    // Beer-Lambert integration of co-located emitters and absorbers.
    float extinction = density * amount + cover;
    float absorption = 1. - exp(-extinction * ds);
    float visible = transmission * absorption * density * amount / max(.0001,extinction);
    transmission *= 1. - absorption;
    radiance += visible * source;
    opacity += visible;
  }
  if (opacity < .002) discard;
  vec3 outputColor = radiance / opacity;
  if (fire) {
    outputColor = 1. - exp(-outputColor * (.24+.76*opacity));
    // Account for the non-linear display transfer of translucent emission.
    // A linear toe leaves sub-pixel tips soft as their density reaches zero.
    opacity = opacity * inversesqrt(.022 + .978 * opacity);
  }
  gl_FragColor = vec4(outputColor, opacity * strength);
  #include <colorspace_fragment>
}`;

const key = new T.Vector3(-0.54, 1, 0.68);

function material(noiseGrid: T.Data3DTexture) {
  return new T.ShaderMaterial({
    uniforms: {
      first: { value: null },
      second: { value: null },
      noiseGrid: { value: noiseGrid },
      fraction: { value: 0 },
      time: { value: 0 },
      strength: { value: 1 },
      fire: { value: false },
      burst: { value: false },
      steps: { value: 48 },
      tint: { value: new T.Color() },
      smokeShade: { value: new T.Vector3(1, 1, 1) },
      ignition: { value: 0 },
      smokeCover: { value: 0 },
      amount: { value: 1 },
      fogBank: { value: false },
      band: { value: false },
      // World direction toward the key light and its linear colour. Engines
      // take both from the scene's main directional light.
      keyDirection: { value: key },
      keyColor: { value: new T.Color(1, 1, 1) },
      sceneDepth: { value: null },
      depthClip: { value: false },
      depthSize: { value: new T.Vector2(1, 1) },
      cameraNear: { value: 0.1 },
      cameraFar: { value: 100 },
    },
    transparent: true,
    depthWrite: false,
    toneMapped: false,
    vertexShader,
    fragmentShader,
  });
}

export function createVolume(onReady?: () => void) {
  const group = new T.Group();
  group.name = "VfxVolume";
  group.userData.loading = false;
  const box = new T.BoxGeometry(1, 1, 1);
  const meshes: T.InstancedMesh<T.BoxGeometry, T.ShaderMaterial>[] = [];
  const placement = new T.Object3D();
  let noise: T.Data3DTexture | undefined;
  const sources = new Set<Field>();
  const notify = () => {
    group.userData.loading = false;
    delete group.userData.error;
    delete group.userData.notice;
    for (const source of sources) {
      if (source.error) group.userData.error = source.error;
      else if (!source.frames) group.userData.loading = true;
      if (source.missing)
        group.userData.notice = [
          group.userData.notice,
          missingNotice(source.missing.name, source.missing.reason, source.missing.basic),
        ]
          .filter(Boolean)
          .join(" ");
    }
  };
  const ready = () => {
    notify();
    onReady?.();
  };

  // Opaque depth for the current camera, drawn once per frame before the
  // first box. Same idea as the engines' depth textures.
  let depth: T.WebGLRenderTarget | undefined;
  let depthFrame = -1;
  let depthCamera: T.Camera | undefined;
  const depthSize = new T.Vector2();
  const hidden: T.Object3D[] = [];
  function prepass(renderer: T.WebGLRenderer, scene: T.Scene, camera: T.Camera) {
    if (depthFrame === renderer.info.render.frame && depthCamera === camera)
      return depth!;
    const current = renderer.getRenderTarget();
    if (current) depthSize.set(current.width, current.height);
    else renderer.getDrawingBufferSize(depthSize);
    if (!depth)
      depth = new T.WebGLRenderTarget(depthSize.x, depthSize.y, {
        depthTexture: new T.DepthTexture(depthSize.x, depthSize.y),
      });
    else if (depth.width !== depthSize.x || depth.height !== depthSize.y)
      depth.setSize(depthSize.x, depthSize.y);
    scene.traverseVisible((o) => {
      const m = (o as T.Mesh).material;
      if (o === group || (m && [m].flat().some((x) => x.transparent || !x.depthWrite)))
        hidden.push(o);
    });
    for (const o of hidden) o.visible = false;
    const xr = renderer.xr.enabled,
      shadows = renderer.shadowMap.autoUpdate,
      counting = renderer.info.autoReset;
    renderer.xr.enabled = false;
    renderer.shadowMap.autoUpdate = false;
    renderer.info.autoReset = false;
    try {
      renderer.setRenderTarget(depth);
      renderer.state.buffers.depth.setMask(true);
      if (!renderer.autoClear) renderer.clear();
      renderer.render(scene, camera);
    } finally {
      renderer.setRenderTarget(current);
      renderer.xr.enabled = xr;
      renderer.shadowMap.autoUpdate = shadows;
      renderer.info.autoReset = counting;
      for (const o of hidden) o.visible = true;
      hidden.length = 0;
    }
    depthFrame = renderer.info.render.frame;
    depthCamera = camera;
    return depth;
  }
  function clip(
    this: T.InstancedMesh<T.BoxGeometry, T.ShaderMaterial>,
    renderer: T.WebGLRenderer,
    scene: T.Scene,
    camera: T.Camera,
  ) {
    const u = this.material.uniforms;
    u.sceneDepth.value = prepass(renderer, scene, camera).depthTexture;
    u.depthSize.value.copy(depthSize);
    u.depthClip.value = true;
    const lens = camera as T.PerspectiveCamera;
    u.cameraNear.value = lens.near;
    u.cameraFar.value = lens.far;
  }

  function update(
    graph: VfxGraph,
    frame: number,
    color: string,
    power: number,
    focus?: string | null,
  ) {
    const replaced: string[] = [];
    const d = graph.design!;
    const f = d.loop ? frame % d.frames : Math.min(frame, d.frames);
    const event = d.event ?? 0;
    const progress = clamp((f - event) / (d.frames - event));
    const t = f / d.frames;
    const correction = t - Math.sin(tau * t) / tau;
    const used = new Set<Field>();
    let objects = 0;

    graph.layers.forEach((layer, index) => {
      if (!layer.visible || !volumeLayer(layer)) return;
      const node = layer.nodes[0],
        n = evaluateParam(node, "count", f);
      if (!n) return;
      const fire = layer.shape === "flame",
        burst = layer.motion === "billow";
      const kind = volumeKind(layer);
      const field = fields.get(kind) ?? load(kind, burst);
      field.users.add(ready);
      retry(field);
      sources.add(field);
      used.add(field);
      const frames = field.frames;
      if (!frames) return;
      const frameCount = frames.length;
      replaced.push(layer.id);
      let strength = clamp(power * evaluateParam(node, "opacity", f));
      if (focus && focus !== layer.id) strength *= 0.25;
      if (burst)
        strength *=
          T.MathUtils.smoothstep(progress, 0, 0.045) *
          (1 - T.MathUtils.smoothstep(progress, 0.65, 1));
      if (strength <= 0) return;

      const size = evaluateParam(node, "size", f);
      let spin = integratedRate(node, "spin", f);
      let phase = (integratedRate(node, "speed", f) * 30) / d.frames;
      if (d.loop) {
        const end = integratedRate(node, "spin", d.frames);
        spin += (Math.round(end / tau) * tau - end) * correction;
        const turns = (integratedRate(node, "speed", d.frames) * 30) / d.frames;
        phase += (Math.round(turns) - turns) * correction;
      }
      const age = burst
        ? clamp(
            ((integratedRate(node, "speed", f) -
              integratedRate(node, "speed", event)) *
              30) /
              ((d.frames - event) * (fire ? 2 : 1)),
          )
        : 0;
      const band = fire && !burst && layer.layout !== "center";
      const ring = layer.layout === "radial";
      const m = band
        ? Math.min(n, ring ? 16 : 9)
        : fire && !burst
          ? Math.min(n, 6)
          : 1;
      // Each short arc shares a frame pair. Give all arcs the same render
      // order so Three can depth-sort the near and far sides together.
      const groups = band ? Math.min(m, ring ? 6 : 3) : m;
      const order = index;
      const [sx, sy, referenceCount] = profile(layer, n);
      const width = sx * size,
        height = sy * size;
      const illumination = layer.ignition ?? 0;
      const cover = layer.smokeCover ?? 0;
      for (let i = 0; i < groups; i++) {
        let mesh = meshes[objects++];
        if (!mesh) {
          mesh = new T.InstancedMesh(box, material((noise ??= fineScale())), 6);
          mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
          mesh.onBeforeRender = clip;
          meshes.push(mesh);
          group.add(mesh);
        }
        mesh.count = 0;
        mesh.userData.vfxLayerId = layer.id;
        const start = Math.floor((i * m) / groups),
          end = Math.floor(((i + 1) * m) / groups);
        for (let j = start; j < end; j++) {
          if (band) {
            const angle = (tau * j) / m;
            const pulse =
              tau *
              (phase + fract(j * 0.754877 + index * 0.173 + d.seed * 0.137));
            const tall =
              size *
              (1.09 + 0.16 * Math.sin(pulse) + 0.11 * Math.sin(2 * pulse + j));
            placement.position.set(
              ring ? 0.73 * Math.sin(angle) : 1.65 * ((j + 0.5) / m - 0.5),
              tall * 0.5,
              ring ? -0.73 * Math.cos(angle) : 0.12 * Math.sin(3 * angle),
            );
            placement.scale.set(size * (ring ? 0.57 : 0.51), tall, size * 0.38);
            placement.rotation.y =
              spin + (ring ? -angle : 0) + 0.2 * Math.sin(pulse);
          } else {
            placement.scale.set(width, height, width);
            placement.position.set(
              m > 1 ? 0.9 * ((j + 0.5) / m - 0.5) : 0,
              height * 0.5,
              m > 1 ? 0.18 * Math.cos((2 * tau * j) / m) : 0,
            );
            placement.rotation.y =
              spin + d.seed * 2.4 + (burst ? 0 : index * 1.618);
          }
          placement.updateMatrix();
          mesh.setMatrixAt(mesh.count++, placement.matrix);
        }
        mesh.instanceMatrix.needsUpdate = true;
        mesh.boundingSphere = null;
        mesh.renderOrder = 4 + order;
        const frameIndex = burst
          ? age * (frameCount - 1)
          : fract(phase + d.seed * 0.137 + index * 0.173 + i * 0.381966) *
            frameCount;
        const lo = Math.floor(frameIndex);
        const u = mesh.material.uniforms;
        u.first.value = frames[lo];
        u.second.value =
          frames[burst ? Math.min(lo + 1, frameCount - 1) : (lo + 1) % frameCount];
        u.fraction.value = frameIndex - lo;
        u.time.value = frameIndex / frameCount;
        u.fire.value = fire;
        u.burst.value = burst;
        u.fogBank.value = layer.motion === "plume" || layer.motion === "drift";
        u.band.value = band;
        u.amount.value =
          Math.sqrt(n / (referenceCount * m)) * (band ? 0.73 : 1);
        u.steps.value = band ? 44 : m > 1 ? 60 : fire ? 108 : 78;
        u.strength.value = strength;
        u.ignition.value = illumination;
        u.smokeCover.value = cover;
        u.smokeShade.value.fromArray(field.smoke ?? [1, 1, 1]);
        toneColor(u.tint.value.set(color), layer.tone);
      }
    });
    while (meshes.length > objects) {
      const mesh = meshes.pop()!;
      group.remove(mesh);
      mesh.material.dispose();
      mesh.dispose();
    }
    for (const source of sources)
      if (!used.has(source)) {
        release(source, ready);
        sources.delete(source);
      }
    notify();
    return replaced;
  }
  return {
    group,
    update,
    dispose() {
      for (const source of sources) release(source, ready);
      sources.clear();
      for (const mesh of meshes) {
        mesh.material.dispose();
        mesh.dispose();
      }
      meshes.length = 0;
      noise?.dispose();
      depth?.depthTexture?.dispose();
      depth?.dispose();
      depth = undefined;
      box.dispose();
      group.clear();
      notify();
    },
  };
}

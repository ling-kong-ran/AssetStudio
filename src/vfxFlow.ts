import * as T from "three";

// Immutable, uncolored field textures. Selection of the frame and tint belongs
// to each layer, even when several viewports are scrubbing the same atlas.
const supported = new Set([
  "streak",
  "flame",
  "coil",
  "bolt",
  "mist",
  "beam",
  "comet",
  "wave",
  "ice",
  "blade",
  "flare",
  "crack",
]);
interface Atlas {
  texture: T.Texture;
  users: Set<() => void>;
  status: "pending" | "ready" | "failed";
}
const atlases = new Map<string, Atlas>();

function loadAtlas(shape: string): Atlas {
  const image = new Image();
  const texture = new T.Texture(image);
  // Heat values are scalar data. No EOTF or mip levels crossing cell borders.
  texture.colorSpace = T.NoColorSpace;
  texture.minFilter = texture.magFilter = T.LinearFilter;
  texture.generateMipmaps = false;
  const atlas: Atlas = { texture, users: new Set(), status: "pending" };
  const finish = (ok: boolean) => {
    image.onload = image.onerror = null;
    atlas.status = ok ? "ready" : "failed";
    if (ok) texture.needsUpdate = true;
    for (const notify of atlas.users) notify();
  };
  image.onload = () =>
    finish(image.width === image.height && [768, 1024].includes(image.width));
  image.onerror = () => finish(false);
  // Vite serves public/ at the document root. Relative URLs work in file://
  // packaged Electron builds and in hosted subdirectories.
  image.src = "./vfx/flow/" + shape + ".png";
  atlases.set(shape, atlas);
  return atlas;
}

export function createFlowLibrary(onReady?: () => void) {
  const used = new Set<string>();
  const notify = () => onReady?.();
  return {
    resolve(shape: string) {
      if (!supported.has(shape)) return null;
      const entry = atlases.get(shape) ?? loadAtlas(shape);
      used.add(shape);
      entry.users.add(notify);
      if (entry.status === "failed") return null; // caller uses classic mask
      return { texture: entry.texture, ready: entry.status === "ready" };
    },
    dispose() {
      for (const shape of used) {
        const entry = atlases.get(shape)!;
        entry.users.delete(notify);
        if (entry.users.size) continue;
        const image = entry.texture.image as HTMLImageElement;
        image.onload = image.onerror = null;
        entry.texture.dispose();
        atlases.delete(shape);
      }
      used.clear();
    },
  };
}

export function flowFrame(elapsed: number, index: number) {
  const frame = Math.floor((elapsed + index * 0.173) * 16 + 1e-9);
  return ((frame % 16) + 16) % 16;
}

const tiles = new WeakMap<T.MeshBasicMaterial, T.Vector4>();

/**
 * Turn about the layer's vertical axis so that its local +Z faces the camera. Used for
 * upright faces built from separate pieces (front layouts): the arrangement turns with
 * the camera like its sprites do. Straight above, it keeps its authored heading.
 */
export const FACE_TURN = /* glsl */ `
mat4 faceTurn() {
  vec3 eye = (inverse(modelMatrix) * vec4(cameraPosition, 1.0)).xyz;
  if (length(eye.xz) < 1e-4) return mat4(1.0);
  vec2 d = normalize(eye.xz);
  // Rotation about Y taking +Z to (d.x, 0, d.y).
  return mat4(d.y, 0.0, -d.x, 0.0,  0.0, 1.0, 0.0, 0.0,  d.x, 0.0, d.y, 0.0,  0.0, 0.0, 0.0, 1.0);
}
`;

/**
 * Pick the atlas frame (-1 for the plain mask) and how the instanced quads face the
 * camera: 0 world-fixed, 1 along the instance's long axis (a two-point ribbon: advect
 * particles, beams, falling drops), 2 fully toward the camera (a sprite, keeping the
 * instance's in-plane angle).
 */
export function selectFlowFrame(
  material: T.MeshBasicMaterial,
  frame: number,
  facing: 0 | 1 | 2 = 0,
  face = false,
) {
  let tile = tiles.get(material);
  if (!tile) {
    tile = new T.Vector4();
    tiles.set(material, tile);
    // Retain Three's transforms, color management, fog and opacity handling.
    // A layer can switch to a custom/classic texture without changing programs.
    material.onBeforeCompile = (shader) => {
      shader.uniforms.flowTile = { value: tile };
      // Project the full velocity tangent. Only the stretched part of a
      // particle foreshortens; the core remains visible from above or behind.
      // shellFade (per instance, 1 by default) fades the depth shells of standing
      // surfaces; flowEndOn tells the fragment that a two-point ribbon is seen end-on.
      shader.vertexShader =
        "uniform vec4 flowTile;\nattribute float shellFade;\nvarying float vShellFade;\nvarying float flowEndOn;\n" +
        FACE_TURN +
        shader.vertexShader.replace(
          "#include <project_vertex>",
          `#include <project_vertex>
        vShellFade = shellFade;
        flowEndOn = 0.0;
        #ifdef USE_INSTANCING
        mat4 turn = flowTile.w > 0.5 ? faceTurn() : mat4(1.0);
        if (flowTile.z > 1.5) {
          // Sprite: the quad's width and length, turned by the instance's yaw in the
          // view plane. Texture top (-Z) points up the screen at yaw 0.
          mat4 basis = modelViewMatrix * turn * instanceMatrix;
          float width = length(basis[0].xyz), span = length(basis[2].xyz);
          // cos and sin of the yaw straight from the instance's X axis. atan(-c0.z, c0.x)
          // returned pi for c0.z = +0 on some drivers (atan(-0.0, x)) and turned the
          // sprite upside down.
          vec3 c0 = instanceMatrix[0].xyz;
          vec2 cs = normalize(vec2(c0.x, -c0.z) + vec2(1e-12, 0.0));
          vec2 corner = vec2(position.x * width, -position.z * span);
          float cy = cs.x, sy = cs.y;
          mvPosition = basis[3];
          mvPosition.xy += vec2(cy * corner.x - sy * corner.y, sy * corner.x + cy * corner.y);
          gl_Position = projectionMatrix * mvPosition;
        } else if (flowTile.z > 0.5) {
          mat4 basis = modelViewMatrix * turn * instanceMatrix;
          vec3 axis = -basis[2].xyz;
          float width = length(basis[0].xyz);
          float shaft = max(length(axis), 1e-7);
          vec2 dir = length(axis.xy) < 1e-7 ? vec2(0.,1.) : normalize(axis.xy);
          float span = mix(width, shaft, length(axis.xy)/shaft);
          // Seen along its axis the picture would squash into a square: show a round
          // glowing section instead (the fragment draws it from flowEndOn).
          // Only for long quads (beams, streaks); a square card has no "end".
          float elongated = clamp((shaft / max(width, 1e-7) - 1.5) / 1.5, 0.0, 1.0);
          flowEndOn = elongated * (1.0 - smoothstep(0.15, 0.6, length(axis.xy) / shaft));
          mvPosition = basis[3];
          mvPosition.xy += vec2(dir.y,-dir.x)*position.x*width - dir*position.z*span;
          gl_Position = projectionMatrix * mvPosition;
        }
        #endif`,
        );
      shader.fragmentShader =
        "uniform vec4 flowTile;\nvarying float vShellFade;\nvarying float flowEndOn;\n" +
        shader.fragmentShader.replace(
          "#include <map_fragment>",
          `
          if (flowTile.x < 0.0) {
            #include <map_fragment>
          } else {
            vec2 atlasUV = (flowTile.xy + vMapUv) * 0.25;
            vec4 field = texture2D(map, atlasUV);
            float heat = field.r;
            diffuseColor.rgb = mix(diffuseColor.rgb * (0.24 + 0.96 * heat),
              vec3(1.0), 0.85 * smoothstep(0.66, 1.0, heat));
            diffuseColor.a *= field.a;
          }
          #ifdef USE_MAP
          if (flowEndOn > 0.001) {
            vec2 q = vMapUv * 2.0 - 1.0;
            float disc = exp(-3.5 * dot(q, q));
            diffuseColor.rgb = mix(diffuseColor.rgb, mix(diffuse, vec3(1.0), 0.55 * disc * disc), flowEndOn);
            diffuseColor.a = mix(diffuseColor.a, opacity * disc, flowEndOn);
          }
          #endif
          diffuseColor.a *= vShellFade;
        `,
        );
    };
    material.needsUpdate = true;
  }
  // The PNG begins at top left. Three flips the rows on upload.
  tile.set(frame < 0 ? -1 : frame % 4, 3 - Math.floor(frame / 4), facing, Number(face));
}

const painted = new WeakMap<
  T.MeshBasicMaterial,
  {
    key: string;
    stamp: HTMLCanvasElement;
  }
>();

export function flowStamp(material: T.MeshBasicMaterial) {
  const tile = tiles.get(material);
  if (!tile || tile.x < 0 || !material.map) return null;
  const image = material.map.image as HTMLImageElement;
  const side = image.width / 4;
  const key = [
    material.map.uuid,
    tile.x,
    tile.y,
    ...material.color.toArray(),
  ].join("/");
  const old = painted.get(material);
  if (old?.key === key) return old.stamp;
  const stamp = old?.stamp ?? document.createElement("canvas");
  stamp.height = stamp.width = side;
  const ctx = stamp.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(
    image,
    tile.x * side,
    (3 - tile.y) * side,
    side,
    side,
    0,
    0,
    side,
    side,
  );
  const pixels = ctx.getImageData(0, 0, side, side);
  const data = pixels.data;
  const lut = new Uint8ClampedArray(256 * 3);
  const rgb = new T.Color(),
    white = new T.Color(1, 1, 1);
  for (let i = 0; i < 256; i++) {
    const h = i / 255;
    rgb
      .copy(material.color)
      .multiplyScalar(0.24 + 0.96 * h)
      .lerp(white, 0.85 * T.MathUtils.smoothstep(h, 0.66, 1))
      .convertLinearToSRGB()
      .multiplyScalar(255)
      .toArray(lut, i * 3);
  }
  for (let i = 0; i < data.length; i += 4) {
    const j = 3 * data[i];
    data[i] = lut[j];
    data[i + 1] = lut[j + 1];
    data[i + 2] = lut[j + 2];
  }
  ctx.putImageData(pixels, 0, 0);
  painted.set(material, { key, stamp });
  return stamp;
}

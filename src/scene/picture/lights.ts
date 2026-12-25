import * as THREE from "three";
import { RectAreaLightUniformsLib } from "three/addons/lights/RectAreaLightUniformsLib.js";
import { ASIDE } from "../../vfx/behind";
import type { KeyShadow } from "../../vfx/player";
import type { SetLight } from "./set";

/** Maps a sun has, each for a larger ball around what the camera looks at. */
export const CASCADES = 3;
/** Looks that a lamp needs for its shadow. LOOKS in core_daemon/scene_design/schema.py counts them the same and keeps
 * their sum so small that they fit into the uniforms of one material. */
const LOOKS = { sun: CASCADES, point: 6, spot: 1, area: 2 };
const WIDER = 5;
/** Metres around what the camera looks at that the first look of an area lamp takes in, at least. */
const NEAR = 1.5;
/** Shares of a spot's half angle over which its edge fades. */
const SOFT_EDGE = 0.3;
const POINT_VIEW = 2 * Math.atan(1.08);
const AREA_VIEW = (130 * Math.PI) / 180;
/** Where the views of a point lamp look: the largest part of a direction picks one of them. */
const SIDES: [THREE.Vector3, THREE.Vector3][] = [
  [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0)], [new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 1, 0)],
  [new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)], [new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 1)],
  [new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 1, 0)], [new THREE.Vector3(0, 0, -1), new THREE.Vector3(0, 1, 0)],
];

/** What the camera shows, for finding out where shadows have to be sharp. */
export interface Seen {
  eye: THREE.Vector3;
  /** Direction of view, length 1. */
  ahead: THREE.Vector3;
  /** Metres to what the picture is of. */
  focus: number;
  /** Half the height of the picture one metre away, and its width by its height. */
  half: number;
  aspect: number;
}

/** One look from a lamp, drawn into its own part of the shadow picture. */
interface LampView {
  camera: THREE.OrthographicCamera | THREE.PerspectiveCamera;
  /** Left, bottom, width and height in pixels. */
  tile: THREE.Vector4;
}

/** Places for the views of suns, `edge` pixels wide, and for those of the other lamps in what is left beside them. */
export function shadowTiles(suns: number, lamps: number, edge: number) {
  const rows = Math.ceil(suns / 2), most = Math.max(2, rows) * edge, width = 2 * edge;
  const large = Array.from({ length: suns }, (_, i) => new THREE.Vector4((i % 2) * edge, Math.floor(i / 2) * edge, edge, edge));
  for (let side = edge / 2; ; side /= 2) {
    const small: THREE.Vector4[] = [];
    for (let y = Math.floor(suns / 2) * edge; small.length < lamps; y += side)
      for (let x = suns % 2 && y < rows * edge ? edge : 0; x < width && small.length < lamps; x += side) small.push(new THREE.Vector4(x, y, side, side));
    const height = Math.max(rows * edge, small.length ? small[small.length - 1].y + side : 0);
    if (height <= most || side <= 64) return { large, small, width, height };
  }
}

/**
 * The lamps of a set. three.js shades with them; their shadows are its own depth passes, collected in one picture that
 * the patched materials (surface.ts) read: what they need is put into `uniforms`.
 */
export function createLamps(rows: readonly SetLight[], exposure: number, edge: number, uniforms: Record<string, THREE.IUniform>) {
  RectAreaLightUniformsLib.init();
  const group = new THREE.Group();
  const first: Record<SetLight["type"], number[]> = { sun: [], point: [], spot: [], area: [] };
  const suns: { row: SetLight; views: LampView[] }[] = [], lamps: { row: SetLight; views: LampView[] }[] = [];
  const points = new Map<THREE.Object3D, number>();
  const softness: number[] = [];

  const total = (sun: boolean) => rows.reduce((n, { type, shadow }) => n + (shadow && sun === (type === "sun") ? LOOKS[type] : 0), 0);
  const { large, small, width, height } = shadowTiles(total(true), total(false), edge);
  const views: LampView[] = [];
  const sunOf = new Map<THREE.Object3D, number>();

  // Shared by all shadows; three.js draws the depth because it casts one, and it shines on nothing.
  const carrier = new THREE.DirectionalLight(0, 0);
  const { shadow } = carrier;
  Object.assign(shadow, {
    getViewportCount: () => views.length,
    getViewport: (index: number) => views[index].tile,
    updateMatrices(_light: THREE.Light, index: number) {
      const { camera } = views[index];
      Object.assign(shadow, { camera });
      shadow.getFrustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    },
  });
  group.add(carrier);

  for (const row of rows) {
    const strength = row.strength * exposure, color = new THREE.Color().setRGB(...row.color);
    const at = new THREE.Vector3(...row.at), to = row.to && new THREE.Vector3(...row.to);
    let light: THREE.Light;
    if (row.type === "sun") {
      const sun = new THREE.DirectionalLight(color, strength);
      sun.target.position.copy(to!);
      group.add(sun.target);
      light = sun;
    } else if (row.type === "point") light = new THREE.PointLight(color, strength, row.range ?? 0);
    else if (row.type === "spot") {
      const spot = new THREE.SpotLight(color, strength, row.range ?? 0, Math.min(Math.PI / 2, (row.angle! * Math.PI) / 360), SOFT_EDGE);
      spot.target.position.copy(to!);
      group.add(spot.target);
      light = spot;
    } else {
      light = new THREE.RectAreaLight(color, strength / Math.max(1e-8, row.size! ** 2), row.size, row.size);
    }
    light.position.copy(at);
    if (row.type === "area") light.lookAt(to!);
    group.add(light);

    let slot = -1;
    if (row.shadow) {
      slot = views.length;
      const own = Array.from({ length: LOOKS[row.type] }, (_, i): LampView => {
        const camera = row.type === "sun" ? new THREE.OrthographicCamera() : new THREE.PerspectiveCamera();
        camera.position.copy(at);
        if (row.type !== "sun") camera.position.add(ASIDE);
        if (row.type === "point") {
          camera.up.copy(SIDES[i][1]);
          camera.lookAt(at.clone().add(SIDES[i][0]));
        } else {
          if (Math.abs(to!.clone().sub(at).normalize().y) > 0.999) camera.up.set(0, 0, 1);
          camera.lookAt(to!);
        }
        const tile = (row.type === "sun" ? large : small).shift()!;
        camera.userData.pixels = tile.w;
        softness.push((row.size ?? 0) / (row.type === "sun" ? 2 * at.distanceTo(to!) : 2));
        return { camera, tile };
      });
      views.push(...own);
      (row.type === "sun" ? suns : lamps).push({ row, views: own });
    }
    if (row.type === "point") points.set(light, slot);
    if (row.type === "sun") sunOf.set(light, slot);
    first[row.type].push(slot);
  }
  carrier.castShadow = views.length > 0;
  if (views.length) {
    // The parts are given in pixels.
    shadow.mapSize.set(1, 1);
    shadow.getFrameExtents().set(width, height);
    const depth = new THREE.DepthTexture(width, height);
    Object.assign(depth, { compareFunction: THREE.LessEqualCompare, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
    shadow.map = new THREE.WebGLRenderTarget(width, height, { depthTexture: depth, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  }

  // Compiled materials hold on to the objects of the uniforms, so only the values change.
  const put = <T,>(name: string, value: T) => ((uniforms[name] ??= { value: null }).value = value);
  put("lampDepth", shadow.map?.texture ?? null);
  put("lampTest", shadow.map?.depthTexture ?? null);
  const matrix = put("lampMatrix", views.map(() => new THREE.Matrix4()));
  // Left, bottom, width and height in the picture, as shares of it.
  put("lampTile", views.map(({ tile }) => new THREE.Vector4(tile.x / width, tile.y / height, tile.z / width, tile.w / height)));
  // Half the size of the shining surface (of a sun: by its distance), near, far, metres of a pixel (of a lamp: one metre away).
  const about = put("lampAbout", softness.map((size) => new THREE.Vector4(size)));
  put("sunView", [-1, ...first.sun]);
  put("spotView", first.spot);
  put("areaView", first.area);
  put("pointView", []);
  const inTile = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);

  function set(index: number, near: number, far: number, pixel: number) {
    const { camera } = views[index];
    camera.near = near;
    camera.far = far;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    matrix[index].multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).premultiply(inTile);
    about[index].set(about[index].x, near, far, pixel);
  }

  return {
    group,
    views: views.length,
    /** Bytes of the shadow picture. */
    bytes: views.length ? width * height * 8 : 0,
    /** Places the lamps for a picture. `room` holds everything that throws a shadow. */
    fit(seen: Seen, room: THREE.Box3) {
      const middle = seen.eye.clone().addScaledVector(seen.ahead, seen.focus);
      // In steps, so that a slowly changing lens does not let the edges of shadows crawl.
      const wish = Math.max(0.25, seen.half * seen.focus * Math.hypot(1, seen.aspect) * 1.4);
      const radius = 1.25 ** Math.ceil(Math.log(wish) / Math.log(1.25));
      const all = room.getBoundingSphere(new THREE.Sphere());
      const corner = new THREE.Vector3(), local = new THREE.Vector3();
      for (const { views: own } of suns) {
        own.forEach(({ camera, tile }, i) => {
          const lens = camera as THREE.OrthographicCamera, turn = lens.quaternion.clone().invert();
          let reach = radius * WIDER ** i;
          local.copy(middle);
          if (i === CASCADES - 1) {
            reach = Math.max(reach, Math.min(all.radius, 400));
            if (reach >= all.radius) local.copy(all.center);
          }
          local.applyQuaternion(turn);
          const pixel = (2 * reach) / tile.z;
          local.x = Math.round(local.x / pixel) * pixel;
          local.y = Math.round(local.y / pixel) * pixel;
          let nearest = local.z + reach, farthest = local.z - reach;
          for (let c = 0; c < 8; c++) {
            corner.set(c & 1 ? room.max.x : room.min.x, c & 2 ? room.max.y : room.min.y, c & 4 ? room.max.z : room.min.z).applyQuaternion(turn);
            nearest = Math.max(nearest, corner.z);
            farthest = Math.min(farthest, corner.z);
          }
          farthest = Math.max(farthest, local.z - reach * 4);
          lens.position.set(local.x, local.y, nearest + 1).applyQuaternion(lens.quaternion);
          lens.left = lens.bottom = -reach;
          lens.right = lens.top = reach;
          set(views.indexOf(own[i]), 0, nearest + 1 - farthest, pixel);
        });
      }
      for (const { row, views: own } of lamps) {
        const at = own[0].camera.position;
        const far = row.range ?? Math.max(2, all.center.distanceTo(at) + all.radius);
        own.forEach(({ camera, tile }, i) => {
          let opening = row.type === "point" ? POINT_VIEW : row.type === "area" ? AREA_VIEW : Math.min(2.6, ((row.angle! + 4) * Math.PI) / 180);
          if (row.type === "area" && i === 0) {
            // An area lamp shines on half of everything. What the camera looks at gets a look of its own, which also moves in steps.
            const ball = Math.max(NEAR, radius), step = ball / 8;
            local.copy(middle).divideScalar(step).round().multiplyScalar(step);
            const away = local.distanceTo(at);
            if (away > ball * 1.2) {
              opening = Math.min(opening, 2 * Math.asin((ball * 1.1) / away));
              camera.up.set(0, Math.abs(local.y - at.y) > 0.999 * away ? 0 : 1, Math.abs(local.y - at.y) > 0.999 * away ? 1 : 0);
              camera.lookAt(local);
            } else camera.lookAt(corner.set(...row.to!));
          }
          (camera as THREE.PerspectiveCamera).fov = (opening * 180) / Math.PI;
          set(views.indexOf(own[i]), Math.max(0.02, far / 4000), far, (2 * Math.tan(opening / 2)) / tile.z);
        });
      }
    },
    /** The shadow picture of a sun, for what is lit by it but not made of materials of the scene. */
    shadowOf(light: THREE.Object3D): KeyShadow | null {
      const from = sunOf.get(light) ?? -1;
      return from < 0 ? null : { picture: shadow.map!.depthTexture!, into: matrix.slice(from, from + CASCADES), tiles: uniforms.lampTile.value.slice(from, from + CASCADES) };
    },
    /** Effects bring point lamps of their own. three.js counts those with a shadow first, then the others as they stand in the scene. */
    order(scene: THREE.Object3D) {
      const found: THREE.PointLight[] = [];
      scene.traverseVisible((o) => {
        if (o instanceof THREE.PointLight) found.push(o);
      });
      put("pointView", [...found.filter((l) => l.castShadow), ...found.filter((l) => !l.castShadow)].map((l) => points.get(l) ?? -1));
    },
    dispose() {
      group.traverse((o) => {
        if (o instanceof THREE.Light) o.dispose();
      });
      shadow.map?.depthTexture?.dispose();
      shadow.map?.dispose();
    },
  };
}
export type Lamps = ReturnType<typeof createLamps>;

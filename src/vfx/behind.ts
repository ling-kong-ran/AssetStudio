import * as THREE from "three";

/**
 * Metres from a lamp to the place its shadows are looked for from, along the axes of the scene. Drawn without a graphics card, a
 * triangle with a corner exactly beside the camera, or up to 5 mm in front of or behind that plane, gets the depth of one of its corners
 * everywhere: with lamps and grounds at round places that is light where there is none.
 */
export const ASIDE = new THREE.Vector3(0.011, 0.007, 0.013);

/** Layers that bend the picture behind them are drawn before all other layers, from what was there before the effects. */
export const BEND_ORDER = 9.5;

// The scene behind the effects for the current camera, its colours and its depth, drawn once per picture before the first
// layer that needs it.
let target: THREE.WebGLRenderTarget | undefined;
let drawnFrame = -1;
let drawnCamera: THREE.Camera | undefined;
let drawnBy: THREE.WebGLRenderer | undefined;
/** What a picture that is drawn in two parts has of the scene already, for the second part. */
let lent: { camera: THREE.Camera; picture: THREE.Texture; depth: THREE.Texture } | undefined;
const size = new THREE.Vector2();
const hidden: THREE.Object3D[] = [];

function draw(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera) {
  if (drawnFrame === renderer.info.render.frame && drawnCamera === camera && drawnBy === renderer) return target!;
  const current = renderer.getRenderTarget();
  if (current) size.set(current.width, current.height);
  else renderer.getDrawingBufferSize(size);
  if (drawnBy !== renderer) {
    target?.depthTexture?.dispose();
    target?.dispose();
    target = undefined;
  }
  if (!target)
    target = new THREE.WebGLRenderTarget(size.x, size.y, {
      type: THREE.HalfFloatType,
      depthTexture: new THREE.DepthTexture(size.x, size.y),
    });
  else if (target.width !== size.x || target.height !== size.y) target.setSize(size.x, size.y);
  scene.traverseVisible((o) => {
    const m = (o as THREE.Mesh).material;
    // Something transparent has no place in the depth, and the effects themselves are not behind the effects.
    if (m && [m].flat().some((x) => x.transparent && (x.depthWrite || o.renderOrder >= BEND_ORDER))) hidden.push(o);
  });
  for (const o of hidden) o.visible = false;
  const xr = renderer.xr.enabled,
    shadows = renderer.shadowMap.autoUpdate,
    counting = renderer.info.autoReset;
  renderer.xr.enabled = false;
  renderer.shadowMap.autoUpdate = false;
  renderer.info.autoReset = false;
  try {
    renderer.setRenderTarget(target);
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
  drawnFrame = renderer.info.render.frame;
  drawnCamera = camera;
  drawnBy = renderer;
  return target;
}

/** Spares the effects that are drawn through this camera next their own look at the scene; without arguments no longer. */
export function lendScene(camera?: THREE.Camera, picture?: THREE.Texture, depth?: THREE.Texture) {
  lent = camera && { camera, picture: picture!, depth: depth! };
}

/** onBeforeRender of a mesh whose `userData.uniforms` have the scene behind it. */
export function bindScene(
  this: THREE.Mesh,
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
) {
  const u = this.userData.uniforms as Record<string, THREE.IUniform>;
  if (lent?.camera === camera) {
    u.sceneDepth.value = lent.depth;
    if (u.scenePicture) u.scenePicture.value = lent.picture;
  } else {
    const behind = draw(renderer, scene, camera);
    u.sceneDepth.value = behind.depthTexture;
    if (u.scenePicture) u.scenePicture.value = behind.texture;
  }
  u.depthClip.value = true;
  const lens = camera as THREE.PerspectiveCamera;
  u.cameraNear.value = lens.near;
  u.cameraFar.value = lens.far;
}

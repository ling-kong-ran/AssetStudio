import * as THREE from "three";

// Depth of the opaque scene for the current camera, drawn once per picture before the first layer that needs it.
let target: THREE.WebGLRenderTarget | undefined;
let drawnFrame = -1;
let drawnCamera: THREE.Camera | undefined;
let drawnBy: THREE.WebGLRenderer | undefined;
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
    target = new THREE.WebGLRenderTarget(size.x, size.y, { depthTexture: new THREE.DepthTexture(size.x, size.y) });
  else if (target.width !== size.x || target.height !== size.y) target.setSize(size.x, size.y);
  scene.traverseVisible((o) => {
    const m = (o as THREE.Mesh).material;
    if (m && [m].flat().some((x) => x.transparent || !x.depthWrite)) hidden.push(o);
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

/** onBeforeRender of a mesh whose material has the depth uniforms. */
export function useSceneDepth(
  this: THREE.Mesh,
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
) {
  const u = (this.material as THREE.ShaderMaterial).uniforms;
  u.sceneDepth.value = draw(renderer, scene, camera).depthTexture;
  u.depthClip.value = true;
  const lens = camera as THREE.PerspectiveCamera;
  u.cameraNear.value = lens.near;
  u.cameraFar.value = lens.far;
}

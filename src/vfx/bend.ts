import * as THREE from "three";

/** Layers that bend the picture behind them live here, out of sight of an ordinary camera. */
export const BEND_LAYER = 7;

/** GLSL: where to read the picture so that it appears bent. Offsets are in shares of the picture's height. */
export const bentAt = /* glsl */ `
vec2 bentAt(sampler2D bend, vec2 at, float aspect) {
  vec2 o = clamp(texture2D(bend, at).rg, -.12, .12);
  return clamp(at - vec2(o.x / aspect, o.y), 0., 1.);
}`;

/** The offsets of everything in a scene that bends the picture, drawn over a buffer that starts at "no change". */
export function createBendBuffer(renderer: THREE.WebGLRenderer) {
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false });
  const bending = new THREE.Layers();
  bending.set(BEND_LAYER);
  const clearColor = new THREE.Color();
  return {
    texture: target.texture,
    setSize: (width: number, height: number) => target.setSize(width, height),
    /** False when nothing in the scene bends; the buffer is not touched then. */
    draw(scene: THREE.Scene, camera: THREE.Camera) {
      let any = false;
      scene.traverseVisible((o) => {
        any ||= (o as THREE.Mesh).isMesh === true && o.layers.test(bending);
      });
      if (!any) return false;
      const into = renderer.getRenderTarget(), automatic = renderer.autoClear, mask = camera.layers.mask;
      const shadows = renderer.shadowMap.autoUpdate, background = scene.background, clearAlpha = renderer.getClearAlpha();
      renderer.getClearColor(clearColor);
      try {
        camera.layers.set(BEND_LAYER);
        scene.background = null;
        renderer.setRenderTarget(target);
        renderer.setClearColor(0, 0);
        renderer.clear();
        renderer.autoClear = false;
        renderer.shadowMap.autoUpdate = false;
        renderer.render(scene, camera);
      } finally {
        camera.layers.mask = mask;
        scene.background = background;
        renderer.shadowMap.autoUpdate = shadows;
        renderer.autoClear = automatic;
        renderer.setClearColor(clearColor, clearAlpha);
        renderer.setRenderTarget(into);
      }
      return true;
    },
    dispose: () => target.dispose(),
  };
}

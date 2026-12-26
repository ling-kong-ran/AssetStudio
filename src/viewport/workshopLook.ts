import * as THREE from "three";
import { previewAnchorAt } from "../anchor";
import { t } from "../i18n";
import { createDarkStudioEnvironment } from "../studioEnv";
import { createEffectOutput, inspection } from "../vfx/output";
import { readSceneLight } from "../vfx/player";
import { createWorkshopFloor } from "../workshopFloor";
import type { Look } from "./look";
import type { ViewCamera } from "./viewCamera";

/**
 * The stage of the effects workshop: neutral grey without a cast, so that an effect is judged by itself, and no curve
 * between its light and the screen.
 */
export function createWorkshopLook(renderer: THREE.WebGLRenderer, invalidate: () => void): Look {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#141517");
  scene.fog = new THREE.FogExp2("#141517", 0.026);
  scene.add(new THREE.HemisphereLight(0x8aa4be, 0x161a20, 0.9));
  const lamp = (color: number, strength: number, at: [number, number, number]) => {
    const light = new THREE.DirectionalLight(color, strength);
    light.position.set(...at);
    scene.add(light);
    return light;
  };
  const key = lamp(0xcbe0f5, 0.88, [7.5, 13, 6.5]);
  lamp(0x4b627c, 0.42, [-9, 6, -8]);
  lamp(0xdce8ff, 1.35, [5.5, 9, 6]);
  lamp(0x6dd5fa, 0.72, [-6.5, 5, -5.5]);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.left = key.shadow.camera.bottom = -11;
  key.shadow.camera.right = key.shadow.camera.top = 11;
  key.shadow.bias = -0.0005;
  key.shadow.normalBias = 0.025;
  const floor = createWorkshopFloor(), { envRT, pmrem } = createDarkStudioEnvironment(renderer), output = createEffectOutput(renderer);
  const unsubscribe = inspection.listen(invalidate);
  scene.add(floor.mesh);
  scene.environment = envRT.texture;
  scene.environmentIntensity = 0.95;

  return {
    scene,
    marks: scene,
    setSize(width, height, sharp) {
      renderer.setPixelRatio(sharp);
      renderer.setSize(width, height, false);
      output.setSize();
    },
    setGrid: floor.setGrid,
    ground: () => null,
    draw({ camera }) {
      readSceneLight(scene);
      output.render(scene, camera, inspection.current());
    },
    marksChanged: () => false,
    dispose() {
      floor.dispose();
      key.shadow.map?.dispose();
      unsubscribe();
      output.dispose();
      envRT.dispose();
      pmrem.dispose();
    },
  };
}

/** A place that moves along a path, to try out effects that leave something behind. */
export function createPreviewAnchor(host: HTMLElement) {
  const at = (frame: number) => {
    const { x, y, z } = previewAnchorAt(frame);
    return new THREE.Vector3(x, y, z);
  };
  const root = new THREE.Group();
  const path = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(Array.from({ length: 121 }, (_, frame) => at(frame))),
    new THREE.LineDashedMaterial({ color: 0xffc581, dashSize: 0.115, gapSize: 0.11, transparent: true, opacity: 0.7 }),
  );
  path.computeLineDistances();
  const gem = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.OctahedronGeometry(0.14)), new THREE.LineBasicMaterial({ color: 0xffd898, depthTest: false }));
  gem.renderOrder = 3;
  root.add(gem, path);
  const label = document.createElement("span");
  label.textContent = t("预览锚点");
  label.style.cssText =
    "display:none;position:absolute;left:0;top:0;pointer-events:none;box-shadow:0 0 0 1px var(--accent) inset;border-radius:var(--r-inner);background:var(--stage-chip);color:var(--stage-text);font:11px/1.5 var(--font-ui);padding:1px 5px;white-space:nowrap;";
  host.appendChild(label);
  return {
    root,
    at,
    /** `snapped`: something is about to be put on it. */
    show(frame: number, on: boolean, snapped: boolean, view: ViewCamera) {
      root.visible = on;
      gem.position.copy(at(frame));
      gem.scale.setScalar(snapped ? 1.6 : 1);
      gem.material.color.setHex(snapped ? 0xffffff : 0xffd898);
      const { x: left, y: top, depth } = view.toScreen(gem.position), x = Math.round(left), y = Math.round(top);
      label.style.display = on && depth > -1 && depth < 1 && x >= 0 && x <= view.width && y >= 0 && y <= view.height ? "block" : "none";
      label.style.transform = `translate(${x + 10}px,${y - 17}px)`;
      const said = host.dataset;
      if (on) Object.assign(said, { anchorScreen: `${x},${y}`, anchorScreenX: String(x), anchorScreenY: String(y) });
      else for (const name of ["anchorScreen", "anchorScreenX", "anchorScreenY"]) delete said[name];
    },
    near(frame: number, x: number, y: number, view: ViewCamera) {
      const seen = view.toScreen(at(frame));
      return root.visible && seen.depth > -1 && seen.depth < 1 && Math.hypot(x - seen.x, y - seen.y) < 30;
    },
    dispose() {
      label.remove();
      path.geometry.dispose();
      path.material.dispose();
      gem.geometry.dispose();
      gem.material.dispose();
    },
  };
}

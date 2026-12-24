import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { clipOf, putCamera, type ShotCamera } from "../scene/picture/shots";

export type ViewKind = "perspective" | "top";
/** Where the picture lies on the canvas, in its pixels. */
export interface Rect {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * The camera of a view: free around a target, or that of a scene. With a `picture` size it shows that picture as large
 * as it fits and more of the scene around it; without one the canvas is the picture.
 */
export function createViewCamera(canvas: HTMLCanvasElement, onChange: () => void) {
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 180);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = false;
  controls.enablePan = true;
  controls.addEventListener("change", onChange);
  // Height of what the picture shows, in degrees. The canvas around it shows more.
  let opening = 38, width = 1, height = 1, picture: { width: number; height: number } | null = null;

  const self = {
    camera,
    controls,
    get opening() {
      return opening;
    },
    get width() {
      return width;
    },
    get height() {
      return height;
    },
    setSize(wide: number, high: number) {
      width = wide;
      height = high;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    },
    setPicture(size: { width: number; height: number } | null) {
      picture = size;
    },
    rect(): Rect {
      const wide = picture ? Math.min(width, (height * picture.width) / picture.height) : width;
      const high = picture ? (wide * picture.height) / picture.width : height;
      return { left: (width - wide) / 2, top: (height - high) / 2, width: wide, height: high };
    },
    /** Sets the lens so that the picture, not the canvas, is `opening` high, and keeps what is seen between near and far. */
    setLens() {
      const fov = (Math.atan((Math.tan((opening * Math.PI) / 360) * height) / self.rect().height) * 360) / Math.PI;
      const { near, far } = picture ? clipOf(camera.position.distanceTo(controls.target)) : { near: 0.1, far: 180 };
      if (camera.fov === fov && camera.near === near && camera.far === far) return;
      Object.assign(camera, { fov, near, far });
      camera.updateProjectionMatrix();
    },
    /** Goes where the scene has its camera. */
    follow(shot: ShotCamera) {
      putCamera(camera, shot);
      opening = shot.fov;
      // The free view turns around what the camera was sharp on.
      controls.target.set(0, 0, -shot.lens.focus).applyQuaternion(camera.quaternion).add(camera.position);
    },
    /** The place from which an empty stage is shown. */
    home(view: ViewKind) {
      const size = Math.max(1, 1 / camera.aspect);
      controls.target.set(0, 0.48, 0);
      if (view === "top") camera.position.set(0, 8.6 * size, 0.001);
      else camera.position.set(5.8 * size, 4.8 * size, 6.8 * size);
      controls.update();
      camera.updateMatrixWorld();
    },
    /** Shows all of a room. The free view of a scene keeps its direction. */
    frame(room: THREE.Box3, view: ViewKind) {
      if (room.isEmpty()) return self.home(view);
      const ball = room.getBoundingSphere(new THREE.Sphere()), rect = self.rect();
      const half = Math.atan(Math.tan((opening * Math.PI) / 360) * Math.min(1, rect.width / rect.height));
      const away = camera.position.clone().sub(controls.target).normalize();
      if (view === "top") away.set(0, 1, 0.0001);
      else if (!picture || Math.abs(away.y) > 0.99) away.set(0, 0.56, 0.92);
      controls.target.copy(ball.center);
      camera.position.copy(ball.center).addScaledVector(away.normalize(), (Math.max(ball.radius, 0.05) / Math.sin(half)) * 1.08);
      controls.update();
      camera.updateMatrixWorld();
    },
    /** Where the free view is, to come back to it. */
    keep() {
      const at = { position: camera.position.clone(), quaternion: camera.quaternion.clone(), target: controls.target.clone(), opening };
      return () => {
        camera.position.copy(at.position);
        camera.quaternion.copy(at.quaternion);
        controls.target.copy(at.target);
        opening = at.opening;
        camera.updateMatrixWorld();
      };
    },
    /** A place of the scene on the canvas in its pixels; `depth` between -1 and 1 is before the camera. */
    toScreen(at: THREE.Vector3) {
      const { x, y, z } = at.clone().project(camera);
      return { x: ((x + 1) / 2) * width, y: ((1 - y) / 2) * height, depth: z };
    },
    /** Handles keep their size on the screen however near the camera stands. */
    handleSize: (at: THREE.Vector3) => (camera.position.distanceTo(at) * 0.088 * Math.tan((camera.fov * Math.PI) / 360)) / Math.tan((19 * Math.PI) / 180),
    dispose() {
      controls.removeEventListener("change", onChange);
      controls.dispose();
    },
  };
  return self;
}
export type ViewCamera = ReturnType<typeof createViewCamera>;

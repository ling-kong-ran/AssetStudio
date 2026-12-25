import type * as THREE from "three";
import type { Lens } from "../scene/picture/finish";
import type { Rect } from "./viewCamera";

/** What is to be seen through a camera. */
export interface Sight {
  /** Has the shape of the canvas. */
  camera: THREE.PerspectiveCamera;
  /** Where the picture lies on the canvas, in its pixels. */
  rect: Rect;
  lens: Lens | null;
  /** The next picture follows at once, so this one is not made finer afterwards. */
  moving: boolean;
}

/** The surroundings of a view and how its picture is drawn. A view keeps the one it was opened with. */
export interface Look {
  /** Actors and effects go in here. */
  scene: THREE.Scene;
  /** What belongs to the editor goes in here: it is not lit, and never in a kept picture. */
  marks: THREE.Object3D;
  setSize(width: number, height: number, sharp: number): void;
  setGrid(on: boolean): void;
  /** Where a ray meets the ground, null where there is none. */
  ground(ray: THREE.Raycaster): THREE.Vector3 | null;
  draw(sight: Sight): void;
  /** Draws only the marks again; false when that takes the whole picture. */
  marksChanged(): boolean;
  dispose(): void;
}

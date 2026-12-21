import * as THREE from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";

export type HandleMode = "translate" | "rotate" | "scale";

export interface TransformHandleParams {
  scene: THREE.Scene;
  camera: THREE.Camera;
  domElement: HTMLElement;
  size?: number;
  /** Hold Shift to turn in 15 degree steps. */
  shiftSnap?: boolean;
  onDraggingChanged?: (dragging: boolean) => void;
  onObjectChange?: () => void;
  /** Fires on every redraw request from the control, including hover highlights. */
  onChange?: () => void;
}

/**
 * A proxy object with three.js TransformControls on it. The owner moves the proxy to wherever the thing it edits is,
 * attaches the handle, and reads the proxy back while it is dragged. It knows nothing about bones or parts.
 */
export class TransformHandle {
  readonly proxy = new THREE.Object3D();
  private readonly controls: TransformControls;
  private readonly helper: THREE.Object3D;
  private readonly scene: THREE.Scene;
  private readonly shiftSnap: boolean;
  private readonly keys = { down: (e: KeyboardEvent) => this.onKey(e, true), up: (e: KeyboardEvent) => this.onKey(e, false) };

  constructor(params: TransformHandleParams) {
    this.scene = params.scene;
    this.shiftSnap = params.shiftSnap ?? false;
    this.controls = new TransformControls(params.camera, params.domElement);
    this.controls.setSize(params.size ?? 0.75);
    this.helper = this.controls.getHelper();
    this.helper.visible = false;
    this.scene.add(this.proxy, this.helper);
    this.controls.addEventListener("dragging-changed", (event) => {
      params.onDraggingChanged?.(Boolean((event as { value?: boolean }).value));
    });
    this.controls.addEventListener("objectChange", () => params.onObjectChange?.());
    this.controls.addEventListener("change", () => params.onChange?.());
    if (this.shiftSnap) {
      window.addEventListener("keydown", this.keys.down);
      window.addEventListener("keyup", this.keys.up);
    }
  }

  private onKey(e: KeyboardEvent, down: boolean) {
    if (e.key === "Shift") this.controls.setRotationSnap(down ? THREE.MathUtils.degToRad(15) : null);
  }

  get mode(): HandleMode {
    return this.controls.mode;
  }

  get dragging(): boolean {
    return this.controls.dragging;
  }

  /** Axis under the pointer or being dragged ("X", "XYZ", ...), null when none. */
  get axis(): string | null {
    return this.controls.axis;
  }

  get visible(): boolean {
    return this.helper.visible;
  }

  set visible(v: boolean) {
    this.helper.visible = v;
  }

  get attached(): boolean {
    return this.controls.object === this.proxy;
  }

  setSpace(space: "world" | "local") {
    this.controls.setSpace(space);
  }

  get rotationSnap(): number | null {
    return this.controls.rotationSnap;
  }

  setMode(mode: HandleMode) {
    if (this.controls.mode !== mode) this.controls.setMode(mode);
  }

  setCamera(camera: THREE.Camera) {
    this.controls.camera = camera;
  }

  attach() {
    this.controls.attach(this.proxy);
    this.helper.visible = true;
  }

  detach() {
    this.controls.detach();
    this.helper.visible = false;
  }

  dispose() {
    window.removeEventListener("keydown", this.keys.down);
    window.removeEventListener("keyup", this.keys.up);
    this.controls.detach();
    this.controls.dispose();
    this.scene.remove(this.helper, this.proxy);
  }
}

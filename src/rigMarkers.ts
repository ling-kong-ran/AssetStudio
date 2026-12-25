import * as THREE from "three";
import type { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { JointMarkers, type JointMark } from "./jointMarkers";
import { TransformHandle } from "./transformHandle";

export type JointSource = "measured" | "mirrored" | "estimated" | "placed";

/** Joints of a skeleton that does not exist yet, drawn over the model for the user to check and move. */
export interface RigJoints {
  /** Positions in the glTF scene frame. */
  joints: Record<string, [number, number, number]>;
  /** The joint each one hangs from, null at the root. */
  parents: Record<string, string | null>;
  sources: Record<string, JointSource>;
  selected: string | null;
}

const COLORS: Record<JointSource, number> = { measured: 0xffa040, mirrored: 0xffe14a, estimated: 0xff4fd0, placed: 0x4ade80 };
const SELECTED = 0x38d9ff;

export class RigMarkers {
  private readonly markers: JointMarkers;
  private readonly handle: TransformHandle;
  private root: THREE.Object3D | null = null;
  private data: RigJoints | null = null;
  private down: { x: number; y: number; onHandle: boolean } | null = null;

  constructor(private readonly params: {
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    domElement: HTMLElement;
    orbit: OrbitControls;
    onInvalidate: () => void;
    onSelect: (joint: string) => void;
    onMove: (joint: string, position: [number, number, number]) => void;
  }) {
    this.markers = new JointMarkers(params.scene, params.camera, params.domElement);
    this.handle = new TransformHandle({
      scene: params.scene,
      camera: params.camera,
      domElement: params.domElement,
      size: 0.6,
      onDraggingChanged: (dragging) => {
        params.orbit.enabled = !dragging;
        params.onInvalidate();
      },
      onObjectChange: () => {
        if (!this.handle.dragging || !this.data?.selected || !this.root) return;
        const p = this.root.worldToLocal(this.handle.proxy.position.clone());
        params.onMove(this.data.selected, [p.x, p.y, p.z]);
      },
      onChange: params.onInvalidate,
    });
    this.handle.setMode("translate");
    params.domElement.addEventListener("pointerdown", this.onPointerDown);
    params.domElement.addEventListener("pointerup", this.onPointerUp);
  }

  /** The loaded model the joints belong to, or null while there is none. */
  bind(root: THREE.Object3D | null) {
    this.root = root;
    this.sync();
  }

  set(data: RigJoints | null) {
    this.data = data;
    this.sync();
  }

  private sync() {
    const { data, root } = this;
    if (!data || !root) {
      this.markers.set(new Map());
      this.handle.detach();
      return;
    }
    root.updateWorldMatrix(true, false);
    const marks = new Map(Object.entries(data.joints).map(([joint, at]): [string, JointMark] => [joint, {
      at: root.localToWorld(new THREE.Vector3(...at)),
      color: joint === data.selected ? SELECTED : COLORS[data.sources[joint]],
      radius: joint === data.selected ? 8 : 6,
      parent: data.parents[joint],
    }]));
    this.markers.set(marks);
    if (data.selected) {
      if (!this.handle.dragging) this.handle.proxy.position.copy(marks.get(data.selected)!.at);
      if (!this.handle.attached) this.handle.attach();
    } else this.handle.detach();
  }

  private onPointerDown = (e: PointerEvent) => {
    this.down = { x: e.clientX, y: e.clientY, onHandle: this.handle.axis !== null };
  };

  private onPointerUp = (e: PointerEvent) => {
    const down = this.down;
    this.down = null;
    if (!down || down.onHandle || e.button !== 0 || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
    const hit = this.markers.pick(e);
    if (hit) this.params.onSelect(hit);
  };

  dispose() {
    this.params.domElement.removeEventListener("pointerdown", this.onPointerDown);
    this.params.domElement.removeEventListener("pointerup", this.onPointerUp);
    this.handle.dispose();
    this.markers.dispose();
  }
}

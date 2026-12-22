import * as THREE from "three";
import type { OrbitControls } from "three/addons/controls/OrbitControls.js";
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
/** Radius of a joint marker on screen, in CSS pixels. */
const RADIUS_PX = 6;

export class RigMarkers {
  private readonly group = new THREE.Group();
  private readonly sphere = new THREE.SphereGeometry(1, 16, 12);
  private readonly markers = new Map<string, THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>>();
  private readonly lines = new THREE.LineSegments(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.75, depthTest: false }),
  );
  private readonly handle: TransformHandle;
  private readonly raycaster = new THREE.Raycaster();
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
    this.lines.renderOrder = 996;
    this.lines.frustumCulled = false;
    this.group.add(this.lines);
    this.group.visible = false;
    params.scene.add(this.group);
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
    this.group.visible = Boolean(data && root);
    if (!data || !root) {
      this.handle.detach();
      return;
    }
    root.updateWorldMatrix(true, false);
    const at = (joint: string) => root.localToWorld(new THREE.Vector3(...data.joints[joint]));
    for (const [joint, marker] of this.markers) {
      if (joint in data.joints) continue;
      marker.material.dispose();
      this.group.remove(marker);
      this.markers.delete(joint);
    }
    const ends: THREE.Vector3[] = [];
    for (const joint of Object.keys(data.joints)) {
      let marker = this.markers.get(joint);
      if (!marker) {
        marker = new THREE.Mesh(this.sphere, new THREE.MeshBasicMaterial({ depthTest: false, transparent: true, toneMapped: false }));
        marker.renderOrder = 998;
        marker.name = joint;
        this.markers.set(joint, marker);
        this.group.add(marker);
      }
      marker.material.color.setHex(joint === data.selected ? SELECTED : COLORS[data.sources[joint]]);
      marker.position.copy(at(joint));
      const parent = data.parents[joint];
      if (parent && parent in data.joints) ends.push(at(parent), marker.position.clone());
    }
    this.lines.geometry.setFromPoints(ends);
    if (data.selected) {
      if (!this.handle.dragging) this.handle.proxy.position.copy(at(data.selected));
      if (!this.handle.attached) this.handle.attach();
    } else this.handle.detach();
  }

  /** Before each frame: markers keep their size on screen. */
  update(viewportHeight: number) {
    if (!this.group.visible) return;
    const { camera } = this.params;
    const perPixel = (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / Math.max(1, viewportHeight);
    for (const [joint, marker] of this.markers) {
      const px = RADIUS_PX * (joint === this.data?.selected ? 1.3 : 1);
      marker.scale.setScalar(marker.position.distanceTo(camera.position) * perPixel * px);
    }
  }

  private onPointerDown = (e: PointerEvent) => {
    this.down = { x: e.clientX, y: e.clientY, onHandle: this.handle.axis !== null };
  };

  private onPointerUp = (e: PointerEvent) => {
    const down = this.down;
    this.down = null;
    if (!down || down.onHandle || !this.group.visible || e.button !== 0) return;
    if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
    const rect = this.params.domElement.getBoundingClientRect();
    const point = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(point, this.params.camera);
    const hit = this.raycaster.intersectObjects([...this.markers.values()], false)[0];
    if (hit) this.params.onSelect(hit.object.name);
  };

  dispose() {
    this.params.domElement.removeEventListener("pointerdown", this.onPointerDown);
    this.params.domElement.removeEventListener("pointerup", this.onPointerUp);
    this.handle.dispose();
    for (const marker of this.markers.values()) marker.material.dispose();
    this.sphere.dispose();
    this.lines.geometry.dispose();
    this.lines.material.dispose();
    this.params.scene.remove(this.group);
  }
}

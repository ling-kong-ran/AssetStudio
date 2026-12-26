import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { TransformHandle, type HandleMode } from "../../transformHandle";
import { createJointPoser, type CheckedJoint, type JointValues } from "../../modelJoints";
import type { EditStroke, EditStrokePoint, SoftEdge } from "../types";
import { analyze, applyState, readState, restState, sizeOf, snapToNearest, uprightRotation, type Contacts, type Part, type PartState } from "./geometry";
import { PaintTarget } from "./paint";

export type Tool = "part" | "texture" | "joint" | "shape" | "bend";
export type ShapePick = "region" | "edge";
export type Pen = "pick" | "brush" | "eraser" | "clone" | "drop";

export interface Brush {
  color: [number, number, number];
  /** Fraction of the model's size; a stroke records metres. */
  size: number;
  hardness: number;
  opacity: number;
}

export interface JointDraft {
  type: string;
  axis: [number, number, number];
  origin: [number, number, number];
  range: [number, number];
}

export type LayerStep = { stroke: EditStroke } | { image: CanvasImageSource };

export interface ViewerHooks {
  onSelect(part: string | null): void;
  onPartChange(name: string, state: PartState, phase: "start" | "move" | "end"): void;
  onStroke(material: string, stroke: EditStroke): void;
  onPick(color: [number, number, number]): void;
  onCloneSource(): void;
  onContacts(c: Contacts): void;
  onJointChange(name: string, draft: JointDraft, phase: "start" | "move" | "end"): void;
  onProbe(material: string | null, uv: [number, number] | null): void;
  onBlock(material: string | null): void;
  onNoTexture(): void;
  onRegion(part: string, center: [number, number, number]): void;
  onEdgePick(id: string | null): void;
}

interface Session { target: PaintTarget; stroke: EditStroke }
type Synced = PaintTarget & { sig?: string };

/** The model of a touch-up session in its own three.js view: parts, hand paint and the joint axis, with one shared handle. */
export class TouchUpViewer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
  readonly orbit: OrbitControls;
  readonly handle: TransformHandle;
  readonly canvas: HTMLCanvasElement;
  readonly latency: number[] = [];
  /** Time of each render that sent paint to the graphics card, in ms, for automation. */
  readonly renderMs: number[] = [];
  parts: Part[] = [];
  targets: PaintTarget[] = [];
  root: THREE.Object3D | null = null;
  diag = 1;
  tool: Tool = "part";
  pen: Pen = "pick";
  brush: Brush = { color: [201, 160, 78], size: 0.04, hardness: 0.6, opacity: 1 };
  cloneSource: { material: string; uv: [number, number] } | null = null;
  selected: string | null = null;
  private mirrors = new Map<string, THREE.Object3D>();
  private states = new Map<string, PartState>();
  private box = new THREE.BoxHelper(new THREE.Object3D(), 0xf29e38);
  private highlight = new THREE.Mesh(
    new THREE.BufferGeometry(),
    new THREE.MeshBasicMaterial({ color: 0xf29e38, transparent: true, opacity: 0.4, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2 }),
  );
  shapePick: ShapePick = "region";
  private region = new THREE.Mesh(
    new THREE.SphereGeometry(1, 24, 16),
    new THREE.MeshBasicMaterial({ color: 0xf29e38, transparent: true, opacity: 0.22, depthWrite: false, wireframe: false }),
  );
  private regionRing = new THREE.LineSegments(new THREE.WireframeGeometry(new THREE.SphereGeometry(1, 16, 10)), new THREE.LineBasicMaterial({ color: 0xf29e38, transparent: true, opacity: 0.6 }));
  private edgeLines = new THREE.Group();
  private edgeData: SoftEdge[] = [];
  private joint = new THREE.Group();
  private jointDraft: { name: string; draft: JointDraft } | null = null;
  private jointDots: { kind: "lo" | "hi"; mesh: THREE.Mesh }[] = [];
  private jointDrag: "lo" | "hi" | null = null;
  private jointAxis0 = new THREE.Vector3(0, 1, 0);
  private poser: ReturnType<typeof createJointPoser> | null = null;
  private session: Session | null = null;
  private frame = 0;
  private disposed = false;
  private contactTimer = 0;
  private dragStart: PartState | null = null;
  private resize: ResizeObserver;
  private ring: HTMLDivElement;
  private showOriginal = false;
  private raycaster = new THREE.Raycaster();
  private downAt: { x: number; y: number } | null = null;
  private lastPx: { x: number; y: number } | null = null;
  private ringPx = 8;
  private pending = new Map<PaintTarget, DOMRect>();

  constructor(private host: HTMLElement, private hooks: ViewerHooks) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.canvas = this.renderer.domElement;
    this.canvas.style.touchAction = "none";
    host.prepend(this.canvas);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.7;
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(3, 5, 4);
    this.scene.add(sun, new THREE.HemisphereLight(0xffffff, 0x445066, 0.5), this.box, this.highlight, this.joint, this.region, this.regionRing, this.edgeLines);
    this.region.visible = false;
    this.regionRing.visible = false;
    this.box.visible = false;
    this.highlight.visible = false;

    this.orbit = new OrbitControls(this.camera, this.canvas);
    this.orbit.addEventListener("change", () => this.request());
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.handle = new TransformHandle({
      scene: this.scene, camera: this.camera, domElement: this.canvas, size: 0.8, shiftSnap: true,
      onChange: () => this.request(),
      onDraggingChanged: (d) => this.onHandleDragging(d),
      onObjectChange: () => this.onHandleChange(),
    });
    this.ring = document.createElement("div");
    this.ring.className = "tu-ring";
    this.ring.hidden = true;
    host.append(this.ring);

    this.canvas.addEventListener("pointerdown", this.down);
    this.canvas.addEventListener("pointermove", this.move);
    this.canvas.addEventListener("pointerup", this.up);
    this.canvas.addEventListener("pointercancel", this.up);
    this.canvas.addEventListener("pointerleave", this.leave);
    this.resize = new ResizeObserver(() => this.fit());
    this.resize.observe(host);
    this.setTool("part", "pick");
    this.fit();
  }

  /* ---------- loading ---------- */

  async load(bytes: ArrayBuffer) {
    const gltf = await new GLTFLoader().parseAsync(bytes.slice(0), "");
    if (this.disposed) return;
    this.root = gltf.scene;
    this.scene.add(gltf.scene);
    gltf.scene.updateMatrixWorld(true);
    this.parts = this.findParts(gltf.scene);
    this.diag = sizeOf(this.parts);
    this.targets = this.findTargets();
    this.frameModel();
    this.contacts();
    this.request();
  }

  private findParts(root: THREE.Object3D): Part[] {
    const out: Part[] = [];
    const make = (node: THREE.Object3D, meshes: THREE.Mesh[]) => {
      const p = new THREE.Vector3(), q = new THREE.Quaternion();
      node.matrixWorld.decompose(p, q, new THREE.Vector3());
      out.push({ name: node.name || `part${out.length + 1}`, node, meshes, baseLocal: { p: node.position.clone(), q: node.quaternion.clone(), s: node.scale.clone() }, baseWorld: { p, q } });
    };
    const walk = (node: THREE.Object3D) => {
      const kids = node.children.filter((c): c is THREE.Mesh => (c as THREE.Mesh).isMesh);
      // A node with several materials loads as a group of meshes: the group is the part, not each piece.
      if (!(node as THREE.Mesh).isMesh && kids.length > 1 && kids.length === node.children.length && node.name) { make(node, kids); return; }
      if ((node as THREE.Mesh).isMesh) { make(node, [node as THREE.Mesh]); return; }
      node.children.forEach(walk);
    };
    root.children.forEach(walk);
    const seen = new Map<string, number>();
    for (const p of out) {
      const n = seen.get(p.name) ?? 0;
      seen.set(p.name, n + 1);
      if (n) p.name = `${p.name}_${n + 1}`;
    }
    return out;
  }

  private findTargets(): PaintTarget[] {
    const byTexture = new Map<THREE.Texture, { name: string; meshes: Set<THREE.Mesh>; mats: Set<THREE.MeshStandardMaterial> }>();
    for (const part of this.parts) {
      for (const mesh of part.meshes) {
        const mats = (Array.isArray(mesh.material) ? mesh.material : [mesh.material]) as THREE.MeshStandardMaterial[];
        for (const m of mats) {
          if (!m.map || !m.map.image || !mesh.geometry.getAttribute("uv")) continue;
          const entry = byTexture.get(m.map) ?? { name: m.name || `material${byTexture.size + 1}`, meshes: new Set(), mats: new Set() };
          entry.meshes.add(mesh);
          entry.mats.add(m);
          byTexture.set(m.map, entry);
        }
      }
    }
    return [...byTexture].map(([map, e]) => new PaintTarget(e.name, [...e.meshes], [...e.mats], map.image as CanvasImageSource & { width: number; height: number }));
  }

  private frameModel() {
    const box = new THREE.Box3();
    for (const p of this.parts) box.expandByObject(p.node);
    const c = box.getCenter(new THREE.Vector3());
    const r = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 0.01);
    this.camera.near = r / 100;
    this.camera.far = r * 100;
    this.camera.position.copy(c).add(new THREE.Vector3(1, 0.7, 1.4).normalize().multiplyScalar(r * 2.6));
    this.camera.updateProjectionMatrix();
    this.orbit.target.copy(c);
    this.orbit.update();
  }

  /* ---------- state from the records ---------- */

  targetOf(material: string) { return this.targets.find((t) => t.material === material) ?? null; }
  partOfMesh(mesh: THREE.Object3D) { return this.parts.find((p) => p.meshes.includes(mesh as THREE.Mesh)) ?? null; }
  targetOfMesh(mesh: THREE.Mesh) { return this.targets.find((t) => t.meshes.includes(mesh)) ?? null; }
  private part(name: string | null) { return this.parts.find((p) => p.name === name) ?? null; }

  setStates(states: Map<string, PartState>) {
    this.states = states;
    this.applyAll();
    this.syncMirrors();
    this.syncHandle();
    this.scheduleContacts();
    this.request();
  }

  private applyAll() {
    for (const p of this.parts) applyState(p, this.showOriginal ? restState() : this.states.get(p.name) ?? restState());
  }

  private syncMirrors() {
    for (const [name, obj] of this.mirrors) { this.scene.remove(obj); this.mirrors.delete(name); }
    if (this.showOriginal) return;
    for (const p of this.parts) {
      if (!this.states.get(p.name)?.mirrorCopy) continue;
      const copy = p.node.clone(true);
      copy.name = `${p.name}_mirror`;
      copy.matrixAutoUpdate = false;
      p.node.updateWorldMatrix(true, false);
      copy.matrix.copy(new THREE.Matrix4().makeScale(-1, 1, 1).multiply(p.node.matrixWorld));
      this.scene.add(copy);
      this.mirrors.set(p.name, copy);
    }
  }

  setShowOriginal(on: boolean) {
    this.showOriginal = on;
    for (const t of this.targets) { t.hidden = on; t.redraw(); }
    this.applyAll();
    this.syncMirrors();
    this.syncHandle();
    this.request();
  }

  /** Brings every colour layer in line with the records. A layer that already shows exactly this is left alone. */
  syncLayers(plan: Map<string, { sig: string; steps: LayerStep[] }>) {
    for (const t of this.targets as Synced[]) {
      const want = plan.get(t.material);
      const sig = want?.sig ?? "";
      if ((t.sig ?? "") === sig) continue;
      t.sig = sig;
      t.rebuild(want?.steps ?? []);
    }
    this.request();
  }

  expectSig(material: string, sig: string) {
    const t = this.targetOf(material) as Synced | null;
    if (t) t.sig = sig;
  }

  /* ---------- tools ---------- */

  setTool(tool: Tool, pen: Pen) {
    this.tool = tool;
    this.pen = pen;
    const painting = tool === "texture" && pen !== "pick";
    this.orbit.mouseButtons = { LEFT: painting ? (-1 as unknown as THREE.MOUSE) : THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };
    this.canvas.style.cursor = painting ? "crosshair" : "";
    if (tool !== "texture") this.clearBlock();
    if (tool !== "shape") { this.region.visible = false; this.regionRing.visible = false; }
    this.edgeLines.visible = tool === "shape";
    this.ring.hidden = true;
    this.drawJoint();
    this.syncHandle();
    this.request();
  }

  /** The circle of a shape edit, in model space; null hides it. */
  setRegion(center: [number, number, number] | null, radius: number) {
    const on = center !== null && this.tool === "shape" && !this.showOriginal;
    this.region.visible = on;
    this.regionRing.visible = on;
    if (on && center) {
      const w = this.root ? this.root.localToWorld(new THREE.Vector3(...center)) : new THREE.Vector3(...center);
      const k = this.root ? new THREE.Vector3().setFromMatrixScale(this.root.matrixWorld).x : 1;
      for (const m of [this.region, this.regionRing]) { m.position.copy(w); m.scale.setScalar(Math.max(1e-4, radius * k)); }
    }
    this.request();
  }

  setShapePick(mode: ShapePick) { this.shapePick = mode; this.request(); }

  /** Blurred edge loops of one part drawn on top of the model; the chosen one is brighter. */
  setEdges(edges: SoftEdge[], active: string | null) {
    this.edgeData = edges;
    for (const c of [...this.edgeLines.children]) { this.edgeLines.remove(c); (c as THREE.Line).geometry.dispose(); }
    for (const e of edges) {
      const pts = e.points.map((q) => (this.root ? this.root.localToWorld(new THREE.Vector3(...q)) : new THREE.Vector3(...q)));
      const g = new THREE.BufferGeometry().setFromPoints(pts);
      const on = e.id === active;
      const line = new THREE.Line(g, new THREE.LineBasicMaterial({ color: on ? 0xf29e38 : 0x58b6ff, depthTest: false, transparent: true, opacity: on ? 1 : 0.7 }));
      line.renderOrder = 10;
      this.edgeLines.add(line);
    }
    this.edgeLines.visible = this.tool === "shape" && !this.showOriginal;
    this.request();
  }

  /** Screen position of an edge loop's centre, for automation. */
  edgeAt(id: string) {
    const e = this.edgeData.find((q) => q.id === id);
    if (!e || !this.root) return null;
    return this.project(this.root.localToWorld(new THREE.Vector3(...e.points[Math.floor(e.points.length / 2)])));
  }

  /** The loop nearest to a click, when one is within a few pixels. */
  private edgeNear(e: { clientX: number; clientY: number }): string | null {
    let best: { id: string; d: number } | null = null;
    for (const loop of this.edgeData) {
      for (const q of loop.points) {
        const p = this.project(this.root ? this.root.localToWorld(new THREE.Vector3(...q)) : new THREE.Vector3(...q));
        const d = Math.hypot(p.x - e.clientX, p.y - e.clientY);
        if (d < 14 && (!best || d < best.d)) best = { id: loop.id, d };
      }
    }
    return best?.id ?? null;
  }

  setMode(mode: HandleMode) { this.handle.setMode(mode); this.syncHandle(); this.request(); }

  select(name: string | null) {
    if (this.selected === name) return;
    this.selected = name;
    this.syncHandle();
    this.hooks.onSelect(name);
    this.request();
  }

  /** The handle sits on the chosen part, or on the joint origin in the joint tool. */
  syncHandle() {
    const part = this.part(this.selected);
    if (this.tool === "part" && part && !this.showOriginal) {
      part.node.updateWorldMatrix(true, false);
      const p = new THREE.Vector3(), q = new THREE.Quaternion();
      part.node.matrixWorld.decompose(p, q, new THREE.Vector3());
      const s = this.states.get(part.name) ?? restState();
      this.handle.proxy.position.copy(p);
      this.handle.proxy.quaternion.copy(q);
      this.handle.proxy.scale.set(...s.scale);
      this.handle.setSpace(this.handle.mode === "rotate" ? "world" : "local");
      this.handle.attach();
    } else if (this.tool === "joint" && this.jointDraft && this.jointDraft.name === this.selected) {
      this.handle.proxy.position.set(...this.jointDraft.draft.origin);
      this.handle.proxy.quaternion.identity();
      this.handle.proxy.scale.set(1, 1, 1);
      this.jointAxis0.set(...this.jointDraft.draft.axis).normalize();
      if (this.handle.mode === "scale") this.handle.setMode("translate");
      this.handle.setSpace("world");
      this.handle.attach();
    } else this.handle.detach();
    this.box.visible = Boolean(part) && this.tool !== "texture";
    if (part) this.box.setFromObject(part.node);
  }

  private onHandleDragging(dragging: boolean) {
    this.orbit.enabled = !dragging;
    const part = this.part(this.selected);
    if (this.tool === "part" && part) {
      if (dragging) { this.dragStart = this.states.get(part.name) ?? restState(); this.hooks.onPartChange(part.name, this.dragStart, "start"); }
      else if (this.dragStart) { this.dragStart = null; this.hooks.onPartChange(part.name, this.states.get(part.name) ?? readState(part), "end"); }
    } else if (this.tool === "joint" && this.jointDraft) {
      this.hooks.onJointChange(this.jointDraft.name, this.jointDraft.draft, dragging ? "start" : "end");
      if (!dragging) this.syncHandle();
    }
  }

  private onHandleChange() {
    const part = this.part(this.selected);
    const proxy = this.handle.proxy;
    if (this.tool === "part" && part) {
      const size = proxy.scale.toArray().map((v) => Math.min(5, Math.max(0.05, Math.abs(v)))) as [number, number, number];
      proxy.scale.set(...size);
      const state: PartState = {
        translate: proxy.position.clone().sub(part.baseWorld.p).toArray() as [number, number, number],
        rotate: proxy.quaternion.clone().multiply(part.baseWorld.q.clone().invert()).toArray() as PartState["rotate"],
        scale: size,
        mirrorCopy: this.states.get(part.name)?.mirrorCopy ?? false,
      };
      this.states.set(part.name, state);
      applyState(part, state);
      this.syncMirrors();
      this.hooks.onPartChange(part.name, state, "move");
      this.scheduleContacts();
    } else if (this.tool === "joint" && this.jointDraft) {
      const d = this.jointDraft.draft;
      if (this.handle.mode === "translate") d.origin = proxy.position.toArray() as [number, number, number];
      else d.axis = this.jointAxis0.clone().applyQuaternion(proxy.quaternion).normalize().toArray() as [number, number, number];
      this.drawJoint();
      this.hooks.onJointChange(this.jointDraft.name, d, "move");
    }
    this.request();
  }

  /** The part's state shifted so it touches the nearest other part, or null when it already does. */
  snapPart(name: string): PartState | null {
    const shift = snapToNearest(this.parts, name);
    if (!shift) return null;
    const s = this.states.get(name) ?? restState();
    return { ...s, translate: [s.translate[0] + shift.x, s.translate[1] + shift.y, s.translate[2] + shift.z] };
  }

  uprightPart(name: string): PartState | null {
    const part = this.part(name);
    if (!part) return null;
    const dq = uprightRotation(part.node.getWorldQuaternion(new THREE.Quaternion()), part.baseWorld.q);
    return { ...(this.states.get(name) ?? restState()), rotate: dq.toArray() as PartState["rotate"] };
  }

  contacts(): Contacts {
    const c = analyze(this.parts);
    this.hooks.onContacts(c);
    return c;
  }

  private scheduleContacts() {
    if (this.contactTimer) return;
    this.contactTimer = window.setTimeout(() => { this.contactTimer = 0; if (!this.disposed) this.contacts(); }, 120);
  }

  /* ---------- joints ---------- */

  setJointDraft(name: string | null, draft: JointDraft | null) {
    this.jointDraft = name && draft ? { name, draft: { ...draft } } : null;
    this.drawJoint();
    this.syncHandle();
    this.request();
  }

  /** Poses the model with the given joints, or puts it back when called with none. */
  setJointPreview(joints: CheckedJoint[], values: JointValues) {
    if (!this.root) return;
    if (!joints.length) {
      if (this.poser) { this.poser.reset(); this.poser = null; this.applyAll(); this.scheduleContacts(); }
    } else {
      this.poser ??= createJointPoser(this.root);
      this.poser.apply(joints, values);
      this.scheduleContacts();
    }
    this.request();
  }

  private drawJoint() {
    for (const c of [...this.joint.children]) { this.joint.remove(c); (c as THREE.Mesh).geometry?.dispose(); }
    this.jointDots = [];
    if (this.tool !== "joint" || !this.jointDraft) return;
    const { draft } = this.jointDraft;
    const o = new THREE.Vector3(...draft.origin);
    const a = new THREE.Vector3(...draft.axis).normalize();
    const len = this.diag * 0.35;
    const dotMat = (c: number) => new THREE.MeshBasicMaterial({ color: c, depthTest: false, transparent: true });
    const line = (pts: THREE.Vector3[], color: number) => {
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color, depthTest: false }));
      l.renderOrder = 10;
      this.joint.add(l);
    };
    line([o.clone().addScaledVector(a, -len), o.clone().addScaledVector(a, len)], 0xf29e38);
    if (draft.type === "hinge" || draft.type === "slide") {
      const e1 = (Math.abs(a.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0)).cross(a).normalize();
      const e2 = a.clone().cross(e1);
      const R = this.diag * 0.2;
      const at = (v: number) => draft.type === "slide"
        ? o.clone().addScaledVector(a, v / 100)
        : o.clone().addScaledVector(e1, Math.cos(THREE.MathUtils.degToRad(v)) * R).addScaledVector(e2, Math.sin(THREE.MathUtils.degToRad(v)) * R);
      if (draft.type === "hinge") {
        const [lo, hi] = draft.range;
        line(Array.from({ length: 33 }, (_, i) => at(lo + ((hi - lo) * i) / 32)), 0xffffff);
      }
      for (const kind of ["lo", "hi"] as const) {
        const dot = new THREE.Mesh(new THREE.SphereGeometry(this.diag * 0.018, 16, 12), dotMat(kind === "lo" ? 0x4da3ff : 0xf29e38));
        dot.position.copy(at(draft.range[kind === "lo" ? 0 : 1]));
        dot.renderOrder = 11;
        dot.userData = { e1, e2 };
        this.joint.add(dot);
        this.jointDots.push({ kind, mesh: dot });
      }
    }
    const pivot = new THREE.Mesh(new THREE.SphereGeometry(this.diag * 0.014, 12, 10), dotMat(0xffffff));
    pivot.position.copy(o);
    pivot.renderOrder = 11;
    this.joint.add(pivot);
  }

  private dragJointDot(e: PointerEvent) {
    const d = this.jointDraft!.draft;
    const o = new THREE.Vector3(...d.origin), a = new THREE.Vector3(...d.axis).normalize();
    this.raycaster.setFromCamera(this.ndc(e), this.camera);
    const kind = this.jointDrag!;
    let v: number;
    if (d.type === "slide") {
      // Closest point on the axis line to the pointer ray, in centimetres.
      const r = this.raycaster.ray;
      const w = o.clone().sub(r.origin);
      const b = a.dot(r.direction);
      const den = 1 - b * b;
      const t = den < 1e-6 ? 0 : (b * r.direction.dot(w) - a.dot(w)) / den * -1;
      v = Math.round(t * 1000) / 10;
    } else {
      const p = this.raycaster.ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(a, o), new THREE.Vector3());
      if (!p) return;
      const { e1, e2 } = this.jointDots.find((q) => q.kind === kind)!.mesh.userData as { e1: THREE.Vector3; e2: THREE.Vector3 };
      const rel = p.sub(o);
      v = Math.round(THREE.MathUtils.radToDeg(Math.atan2(rel.dot(e2), rel.dot(e1))));
    }
    d.range = kind === "lo" ? [Math.min(v, d.range[1]), d.range[1]] : [d.range[0], Math.max(v, d.range[0])];
    this.drawJoint();
    this.hooks.onJointChange(this.jointDraft!.name, d, "move");
    this.request();
  }

  /* ---------- pointer ---------- */

  private ndc(e: PointerEvent | { clientX: number; clientY: number }) {
    const b = this.canvas.getBoundingClientRect();
    return new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
  }

  private cast(e: { clientX: number; clientY: number }) {
    this.raycaster.setFromCamera(this.ndc(e), this.camera);
    return this.raycaster.intersectObjects(this.parts.flatMap((p) => p.meshes), false)[0] ?? null;
  }

  private radiusMetres() { return this.brush.size * this.diag; }

  private surfaceAt(target: PaintTarget, hit: THREE.Intersection, reach = this.radiusMetres() / 2) {
    return target.surface(hit.object as THREE.Mesh, hit.faceIndex ?? 0, hit.point, reach);
  }

  private down = (e: PointerEvent) => {
    this.downAt = { x: e.clientX, y: e.clientY };
    if (e.button !== 0 || this.handle.dragging || (this.handle.attached && this.handle.axis)) return;
    if (this.tool === "joint") {
      this.raycaster.setFromCamera(this.ndc(e), this.camera);
      const dot = this.raycaster.intersectObjects(this.jointDots.map((d) => d.mesh), false)[0];
      if (dot && this.jointDraft) {
        this.jointDrag = this.jointDots.find((d) => d.mesh === dot.object)!.kind;
        this.hooks.onJointChange(this.jointDraft.name, this.jointDraft.draft, "start");
        this.orbit.enabled = false;
        this.canvas.setPointerCapture(e.pointerId);
      }
      return;
    }
    if (this.tool !== "texture" || this.pen === "pick") return;
    const hit = this.cast(e);
    if (!hit) return;
    const target = this.targetOfMesh(hit.object as THREE.Mesh);
    if (!target) { this.hooks.onNoTexture(); return; }
    const here = this.surfaceAt(target, hit, 0).dabs[0];
    if (this.pen === "drop" || (this.pen === "brush" && e.altKey)) {
      const c = target.colorAt(here.uv[0], here.uv[1]);
      if (c) this.hooks.onPick(c);
      return;
    }
    if (this.pen === "clone" && (e.altKey || !this.cloneSource)) {
      this.setCloneSource(target.material, here.uv);
      return;
    }
    this.canvas.setPointerCapture(e.pointerId);
    this.lastPx = { x: e.clientX, y: e.clientY };
    this.beginStroke(target, this.surfaceAt(target, hit).dabs);
  };

  pickColor(c: [number, number, number]) { this.hooks.onPick(c); }

  setCloneSource(material: string, uv: [number, number]) {
    this.cloneSource = { material, uv };
    this.hooks.onCloneSource();
  }

  /** A stroke on one colour map begins; later points, from the model or from the flat layout, go through addDabs(). */
  beginStroke(target: PaintTarget, dabs: EditStrokePoint[]) {
    if (!dabs.length) return false;
    if (this.pen === "clone" && (!this.cloneSource || this.cloneSource.material !== target.material)) return false;
    const stroke: EditStroke = {
      tool: this.pen === "eraser" ? "eraser" : this.pen === "clone" ? "clone" : "brush",
      color: [...this.brush.color], size: this.radiusMetres(), hardness: this.brush.hardness, opacity: this.brush.opacity, points: [],
    };
    if (stroke.tool === "clone") {
      const src = this.cloneSource!.uv;
      stroke.cloneOffsetUv = [src[0] - dabs[0].uv[0], src[1] - dabs[0].uv[1]];
    }
    target.begin(stroke);
    this.session = { target, stroke };
    this.addDabs(dabs);
    return true;
  }

  addDabs(dabs: EditStrokePoint[]) {
    const s = this.session;
    if (!s || !dabs.length) return;
    const t0 = performance.now();
    s.stroke.points.push(...dabs);
    s.target.addPoints(s.stroke, dabs);
    const rect = s.target.flush(s.stroke);
    if (rect) this.queueUpload(s.target, rect);
    this.request();
    this.latency.push(performance.now() - t0);
  }

  endStroke() {
    const s = this.session;
    if (!s) return;
    this.session = null;
    s.target.end(s.stroke);
    if (s.stroke.points.length) this.hooks.onStroke(s.target.material, s.stroke);
  }

  get stroking() { return this.session !== null; }

  private queueUpload(target: PaintTarget, rect: DOMRect) {
    const known = this.pending.get(target);
    if (!known) { this.pending.set(target, rect); return; }
    const x0 = Math.min(known.x, rect.x), y0 = Math.min(known.y, rect.y);
    this.pending.set(target, new DOMRect(x0, y0, Math.max(known.right, rect.right) - x0, Math.max(known.bottom, rect.bottom) - y0));
  }

  /** Only the changed rectangle goes to the graphics card; the full map is re-sent just when it has never been sent. */
  private flushUploads() {
    for (const [target, rect] of this.pending) {
      if (!this.renderer.properties.has(target.texture)) { target.texture.needsUpdate = true; continue; }
      const patch = document.createElement("canvas");
      patch.width = rect.width;
      patch.height = rect.height;
      patch.getContext("2d")!.drawImage(target.display, rect.x, rect.y, rect.width, rect.height, 0, 0, rect.width, rect.height);
      const tex = new THREE.CanvasTexture(patch);
      tex.flipY = false;
      tex.colorSpace = THREE.SRGBColorSpace;
      try {
        this.renderer.copyTextureToTexture(tex, target.texture, null, new THREE.Vector2(rect.x, rect.y));
      } catch {
        target.texture.needsUpdate = true;
      }
      tex.dispose();
    }
    this.pending.clear();
  }

  private move = (e: PointerEvent) => {
    if (this.jointDrag && this.jointDraft) { this.dragJointDot(e); return; }
    if (this.session) {
      const prev = this.lastPx ?? { x: e.clientX, y: e.clientY };
      const steps = Math.max(1, Math.ceil(Math.hypot(e.clientX - prev.x, e.clientY - prev.y) / Math.max(2, this.ringPx * 0.3)));
      const t0 = performance.now();
      for (let i = 1; i <= steps; i++) {
        const at = { clientX: prev.x + ((e.clientX - prev.x) * i) / steps, clientY: prev.y + ((e.clientY - prev.y) * i) / steps };
        const hit = this.cast(at);
        const target = hit && this.targetOfMesh(hit.object as THREE.Mesh);
        if (hit && target === this.session.target) this.addDabs(this.surfaceAt(target, hit).dabs);
      }
      this.lastPx = { x: e.clientX, y: e.clientY };
      this.showRing(e);
      this.latency.push(performance.now() - t0);
      return;
    }
    if (this.tool !== "texture") return;
    this.showRing(e);
    const hit = this.cast(e);
    const target = hit && this.targetOfMesh(hit.object as THREE.Mesh);
    if (hit && target) this.hooks.onProbe(target.material, this.surfaceAt(target, hit, 0).dabs[0].uv);
    else this.hooks.onProbe(null, null);
  };

  private showRing(e: PointerEvent) {
    const hit = this.tool === "texture" && this.pen !== "pick" ? this.cast(e) : null;
    if (!hit) { this.ring.hidden = true; return; }
    const px = this.canvas.clientHeight / (2 * this.camera.position.distanceTo(hit.point) * Math.tan((this.camera.fov * Math.PI) / 360));
    const r = this.pen === "drop" ? 5 : Math.max(2, (this.radiusMetres() / 2) * px);
    this.ringPx = r;
    const h = this.host.getBoundingClientRect();
    Object.assign(this.ring.style, { width: `${r * 2}px`, height: `${r * 2}px`, left: `${e.clientX - h.left - r}px`, top: `${e.clientY - h.top - r}px` });
    this.ring.hidden = false;
  }

  private leave = () => { if (!this.session) { this.ring.hidden = true; this.hooks.onProbe(null, null); } };

  private up = (e: PointerEvent) => {
    const moved = this.downAt ? Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y) : 99;
    this.downAt = null;
    if (this.jointDrag && this.jointDraft) {
      this.jointDrag = null;
      this.orbit.enabled = true;
      this.hooks.onJointChange(this.jointDraft.name, this.jointDraft.draft, "end");
      this.syncHandle();
      return;
    }
    if (this.session) { this.endStroke(); this.lastPx = null; return; }
    if (e.button !== 0 || moved > 4 || this.handle.dragging) return;
    const hit = this.cast(e);
    if (this.tool === "part" || this.tool === "joint" || this.tool === "bend") this.select(hit ? this.partOfMesh(hit.object)?.name ?? null : null);
    else if (this.tool === "shape") {
      const part = hit ? this.partOfMesh(hit.object)?.name ?? null : null;
      if (this.shapePick === "edge") {
        const near = this.edgeNear(e);
        if (near) this.hooks.onEdgePick(near);
        else if (part && part !== this.selected) this.select(part);
      } else if (hit && part && this.root) {
        if (part !== this.selected) this.select(part);
        const c = this.root.worldToLocal(hit.point.clone());
        this.hooks.onRegion(part, [c.x, c.y, c.z]);
      }
    }
    else if (this.tool === "texture" && this.pen === "pick") {
      const target = hit && this.targetOfMesh(hit.object as THREE.Mesh);
      if (hit && target) {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(target.block(hit.object as THREE.Mesh, hit.faceIndex ?? 0), 3));
        this.highlight.geometry.dispose();
        this.highlight.geometry = g;
        this.highlight.visible = true;
        this.hooks.onBlock(target.material);
      } else { this.clearBlock(); this.hooks.onBlock(null); }
      this.request();
    }
  };

  private clearBlock() { this.highlight.visible = false; this.request(); }

  /** Screen position of an end of the joint's range, for automation and for keyboard-free checks. */
  jointDotAt(kind: "lo" | "hi") {
    const d = this.jointDots.find((q) => q.kind === kind);
    return d ? this.project(d.mesh.position) : null;
  }

  /** Where a model-space point lands on screen, in pixels of the host; used by tests and by the flat layout. */
  project(p: THREE.Vector3): { x: number; y: number } {
    const v = p.clone().project(this.camera);
    const b = this.canvas.getBoundingClientRect();
    return { x: b.left + ((v.x + 1) / 2) * b.width, y: b.top + ((1 - v.y) / 2) * b.height };
  }

  /* ---------- drawing ---------- */

  request() {
    if (this.frame || this.disposed) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.render(); });
  }

  private fit() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.canvas.style.width = "100%";
    this.canvas.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.request();
  }

  private render() {
    if (this.disposed) return;
    const t0 = performance.now();
    const sent = this.pending.size > 0;
    this.flushUploads();
    const part = this.part(this.selected);
    if (part && this.box.visible) this.box.setFromObject(part.node);
    this.renderer.render(this.scene, this.camera);
    if (sent) { this.renderer.getContext().finish(); this.renderMs.push(performance.now() - t0); }
  }

  /** What the person has in view, on a plain background: a PNG data URL. */
  picture(): string {
    this.render();
    const flat = document.createElement("canvas");
    flat.width = this.canvas.width;
    flat.height = this.canvas.height;
    const ink = flat.getContext("2d")!;
    ink.fillStyle = "#ebebeb";
    ink.fillRect(0, 0, flat.width, flat.height);
    ink.drawImage(this.canvas, 0, 0);
    return flat.toDataURL("image/png");
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.frame);
    clearTimeout(this.contactTimer);
    this.resize.disconnect();
    for (const [ev, fn] of [["pointerdown", this.down], ["pointermove", this.move], ["pointerup", this.up], ["pointercancel", this.up], ["pointerleave", this.leave]] as const) {
      this.canvas.removeEventListener(ev, fn as EventListener);
    }
    this.handle.dispose();
    this.orbit.dispose();
    this.poser?.reset();
    for (const t of this.targets) t.dispose();
    this.renderer.dispose();
    this.canvas.remove();
    this.ring.remove();
  }
}

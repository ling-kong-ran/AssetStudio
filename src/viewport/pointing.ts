import * as THREE from "three";
import { formatFixed, t } from "../i18n";
import type { SceneItem } from "../types";
import type { createMoveGizmo, GizmoAxis } from "./handles";
import type { Labels } from "./labels";
import type { StageContent, Target } from "./stageContent";
import type { ViewCamera } from "./viewCamera";

/** What a person does on the stage. */
export interface PointingHandlers {
  onSelect(picked: Target | null): void;
  /** Moving is off without it. */
  onPreviewMove?: (id: string, patch: { x: number; y: number; z: number }) => void;
  onBeginMove?: (id: string) => void;
  onCommitMove?: () => void;
  onDropAsset(assetId: string, x: number, z: number, anchor?: "preview"): void;
}

interface Parts {
  host: HTMLElement;
  canvas: HTMLCanvasElement;
  view: ViewCamera;
  content: StageContent;
  /** Where a ray meets the ground of the set. */
  ground: (ray: THREE.Raycaster) => THREE.Vector3 | null;
  gizmo: ReturnType<typeof createMoveGizmo>;
  labels: Labels;
  /** Handlers as they are now. */
  handlers: () => PointingHandlers;
  nearAnchor: (x: number, y: number) => boolean;
  /** Only the marks have changed. */
  onMarks: () => void;
  onChange: () => void;
}

/** Where the set has no ground, or none is there. */
const LEVEL = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const cents = (v: number) => Math.round(v * 100) / 100;

/** Selecting, moving and dropping on the canvas. While something is moved the camera stands still. */
export function createPointing({ host, canvas, view, content, ground, gizmo, labels, handlers, nearAnchor, onMarks, onChange }: Parts) {
  const raycaster = new THREE.Raycaster(), pointer = new THREE.Vector2();
  const marker = new THREE.Mesh(
    new THREE.RingGeometry(0.2, 0.225, 40),
    new THREE.MeshBasicMaterial({ color: 0xf29e38, transparent: true, opacity: 0.89, side: THREE.DoubleSide, depthWrite: false }),
  );
  marker.rotation.x = -Math.PI / 2;
  marker.visible = false;

  let snapped = false;
  let down: { x: number; y: number } | null = null;
  let move: {
    id: string;
    axis: GizmoAxis;
    fromGizmo: boolean;
    pointerId: number;
    downX: number;
    downY: number;
    started: boolean;
    plane: THREE.Plane;
    from: THREE.Vector3;
    row: { x: number; y: number; z: number };
    /** What a held effect counts its place along, instead of the axes of the scene. */
    axes: THREE.Vector3[] | null;
  } | null = null;

  const within = (x: number, y: number) => {
    const { left, top } = canvas.getBoundingClientRect();
    return [x - left, y - top] as const;
  };
  function aim({ clientX, clientY }: MouseEvent) {
    const { width, height } = canvas.getBoundingClientRect(), [x, y] = within(clientX, clientY);
    pointer.set((x / width) * 2 - 1, 1 - (y / height) * 2);
    view.camera.updateMatrixWorld();
    raycaster.setFromCamera(pointer, view.camera);
  }
  const onAnchor = ({ clientX, clientY }: MouseEvent) => nearAnchor(...within(clientX, clientY));
  function onGround(event: MouseEvent) {
    aim(event);
    const at = ground(raycaster) ?? raycaster.ray.intersectPlane(LEVEL, new THREE.Vector3());
    return at && at.length() < 80 ? at : null;
  }

  const dragover = (event: DragEvent) => {
    if (!event.dataTransfer?.types.includes("text/asset-id")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    const at = onGround(event);
    snapped = onAnchor(event);
    marker.visible = !!at && !snapped;
    if (at) marker.position.set(at.x, at.y + 0.075, at.z);
    onMarks();
  };
  const dragleave = () => {
    marker.visible = snapped = false;
    onMarks();
  };
  const drop = (event: DragEvent) => {
    const id = event.dataTransfer?.getData("text/asset-id");
    if (!id) return;
    event.preventDefault();
    dragleave();
    const at = onGround(event);
    if (onAnchor(event)) handlers().onDropAsset(id, 0, 0, "preview");
    else if (at) handlers().onDropAsset(id, cents(at.x), cents(at.z));
  };

  /** Where a pointer goes along: the ground, or for up and down an upright plane that faces the camera. */
  function planeFor(axis: GizmoAxis, at: THREE.Vector3) {
    if (axis !== "y") return new THREE.Plane(new THREE.Vector3(0, 1, 0), -at.y);
    const ahead = view.camera.getWorldDirection(new THREE.Vector3()).setY(0);
    if (ahead.lengthSq() < 1e-4) ahead.set(0, 0, 1);
    return new THREE.Plane().setFromNormalAndCoplanarPoint(ahead.normalize(), at);
  }

  const pointerdown = (event: PointerEvent) => {
    down = event.button === 0 ? { x: event.clientX, y: event.clientY } : null;
    const selected = down && handlers().onPreviewMove && content.selection();
    if (!selected) return;
    aim(event);
    const handle = gizmo.pick(raycaster), hit = handle ? null : content.pick(raycaster);
    if (!handle && !(hit?.kind === selected.kind && hit.id === selected.id)) return;
    const axis = handle ?? "xz", plane = planeFor(axis, selected.at), from = raycaster.ray.intersectPlane(plane, new THREE.Vector3());
    if (!from) return;
    const { id, row: { x, y, z } } = selected;
    move = {
      id, axis, plane, from, fromGizmo: !!handle, pointerId: event.pointerId, downX: event.clientX, downY: event.clientY, started: false, row: { x, y, z },
      axes: selected.kind === "item" ? content.axesOf(selected.row as SceneItem) : null,
    };
    view.controls.enabled = false;
    gizmo.setHighlight(axis);
    canvas.style.cursor = "grabbing";
    try {
      canvas.setPointerCapture(event.pointerId);
    } catch {
      // The pointer is gone already, or was made by a test.
    }
    event.stopImmediatePropagation();
    onMarks();
  };

  function hover(event: PointerEvent) {
    if (!gizmo.root.visible) {
      canvas.style.cursor = "";
      return;
    }
    aim(event);
    const axis = gizmo.pick(raycaster), picked = axis ? null : content.pick(raycaster), selected = content.selection();
    canvas.style.cursor = axis ? "grab" : picked && picked.id === selected?.id && picked.kind === selected.kind ? "move" : "";
    if (gizmo.setHighlight(axis)) onMarks();
  }

  const pointermove = (event: PointerEvent) => {
    if (!move) return hover(event);
    if (!move.started) {
      if (Math.hypot(event.clientX - move.downX, event.clientY - move.downY) < 3) return;
      move.started = true;
      handlers().onBeginMove?.(move.id);
    }
    aim(event);
    const by = raycaster.ray.intersectPlane(move.plane, new THREE.Vector3())?.sub(move.from);
    if (!by) return;
    const { axis, axes, row } = move;
    by.set(axis === "x" || axis === "xz" ? by.x : 0, axis === "y" ? by.y : 0, axis === "z" || axis === "xz" ? by.z : 0);
    if (axes) by.set(by.dot(axes[0]), by.dot(axes[1]), by.dot(axes[2]));
    let to = [row.x + by.x, row.y + by.y, row.z + by.z];
    if (event.shiftKey) to = to.map((v) => Math.round(v * 2) / 2);
    if (axis === "y" && Math.abs(to[1]) < 0.08) to[1] = 0;
    const [x, y, z] = to.map(cents);
    handlers().onPreviewMove?.(move.id, { x, y, z });
    const said = {
      axis: axis === "xz" ? t("地面 XZ") : t("{axis} 轴", { axis: axis.toUpperCase() }),
      x: formatFixed(x, 2), y: formatFixed(y, 2), z: formatFixed(z, 2), shortcut: "Shift",
    };
    labels.moving(event.shiftKey ? t("移动 [{axis}]  X {x} · Y {y} · Z {z} · 已吸附", said) : t("移动 [{axis}]  X {x} · Y {y} · Z {z} · {shortcut} 吸附", said));
    onChange();
  };

  const letGo = () => {
    if (!move) return;
    const { started, pointerId } = move;
    move = null;
    gizmo.setHighlight(null);
    canvas.style.cursor = "";
    labels.moving(null);
    if (canvas.hasPointerCapture(pointerId)) canvas.releasePointerCapture(pointerId);
    if (started) handlers().onCommitMove?.();
    // Also gives the camera back to the pointer.
    onChange();
  };

  const pointerup = (event: PointerEvent) => {
    const moved = move && (move.started || move.fromGizmo), began = down;
    letGo();
    down = null;
    if (moved || !began || event.button !== 0 || Math.hypot(event.clientX - began.x, event.clientY - began.y) > 4) return;
    const anchored = onAnchor(event) ? content.anchored() : undefined;
    if (anchored !== undefined) return handlers().onSelect({ kind: "item", id: anchored });
    aim(event);
    handlers().onSelect(content.pick(raycaster));
  };

  host.addEventListener("dragover", dragover);
  host.addEventListener("dragleave", dragleave);
  host.addEventListener("drop", drop);
  canvas.addEventListener("pointerdown", pointerdown, { capture: true });
  window.addEventListener("pointermove", pointermove);
  window.addEventListener("pointerup", pointerup);
  window.addEventListener("pointercancel", letGo);
  return {
    /** Shows where on the ground something is about to be dropped. */
    marker,
    get moving() {
      return !!move;
    },
    /** Something is about to be put on the preview anchor. */
    get snapped() {
      return snapped;
    },
    dispose() {
      host.removeEventListener("dragover", dragover);
      host.removeEventListener("dragleave", dragleave);
      host.removeEventListener("drop", drop);
      canvas.removeEventListener("pointerdown", pointerdown, { capture: true });
      window.removeEventListener("pointermove", pointermove);
      window.removeEventListener("pointerup", pointerup);
      window.removeEventListener("pointercancel", letGo);
      marker.geometry.dispose();
      marker.material.dispose();
    },
  };
}

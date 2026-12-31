import { useEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import * as THREE from "three";
import { apiBytes, post } from "./coreApi";
import { t } from "./i18n";
import type { ActorMeta } from "./sceneActors";
import { SENSOR } from "./scene/lens";
import { throwCamera } from "./scene/picture/content";
import { Interfaces, interfacesAt, type InterfaceSource } from "./scene/picture/interfaces";
import type { Quality } from "./scene/picture/picture";
import type { LoadedSet } from "./scene/picture/set";
import { cameraAt, putCamera } from "./scene/picture/shots";
import type { CameraTrack, Pose, SceneActor, SceneItem, SceneUi, Shot, Vec3 } from "./types";
import { createMoveGizmo, createSelectionRing } from "./viewport/handles";
import { createLabels } from "./viewport/labels";
import type { Look } from "./viewport/look";
import { createPointing } from "./viewport/pointing";
import { createSetLook, type SetLook } from "./viewport/setLook";
import { createStageContent, type Shown } from "./viewport/stageContent";
import { createViewCamera, type ViewKind } from "./viewport/viewCamera";
import { createPreviewAnchor, createWorkshopLook } from "./viewport/workshopLook";

export interface ViewportCaptureResult {
  width: number;
  height: number;
  imageDataUrl: string;
  /** What is missing from the picture and why: actors, effects and interfaces that could not be drawn as they are now. */
  problems: string[];
}
/** A picture of the stage once everything on it is ready; null when the stage has no size or is gone. Of a scene it is
 * what its camera sees at that frame, without anything of the editor, also while the view is free. */
export type CaptureViewport = (maxWidth?: number) => Promise<ViewportCaptureResult | null>;

/** A whole scene: where it is, what looks at it, and what lies over the picture. */
export interface ViewportScene {
  /** The baked cameras of `shots`. Null until they are computed. */
  track: CameraTrack | null;
  playCamera?: ReturnType<typeof cameraAt>;
  shots: Shot[];
  /** Size of the picture; everything beside it is darkened. */
  picture: { width: number; height: number };
  /** Looks through the camera of the scene. Otherwise the view is free, and begins where that camera was. */
  through: boolean;
  /** Null until it is built. */
  set: LoadedSet | null;
  quality: Quality;
  ui: SceneUi[];
  /** Null while there is nothing to draw them from. */
  interfaces: InterfaceSource | null;
  /** Something of this has changed since, and is on its way. */
  pending: boolean;
  /** What of it cannot be shown, for a person. */
  problems: string[];
}
export interface ViewportControls {
  /** The free view as a camera of the scene. */
  camera(): Pose & { fov: number };
  /** The room the posed model of an actor takes up at a frame, in the units of the model. Null while it is not there. */
  extent(actorId: string, frame: number): { min: Vec3; max: Vec3 } | null;
  /** How high the ground of the set is there. */
  groundAt(x: number, z: number): number;
}

/** How long a picture waits for what is still being prepared. */
const CAPTURE_WAIT_MS = 30_000;

interface ViewportProps {
  items: SceneItem[];
  actors?: SceneActor[];
  selectedId: string | null;
  selectedActorId?: string | null;
  /** Shows only this layer of the selected effect. */
  soloLayerId?: string | null;
  frame: number;
  /** Frames a second of the scene. Effects run at 30 of their own whatever it is. */
  fps: number;
  /** Left out, everything stands on the neutral stage of the effects workshop. A view stays with what it began with. */
  scene?: ViewportScene;
  controlsRef?: MutableRefObject<ViewportControls | null>;
  grid: boolean;
  anchorEnabled: boolean;
  view: ViewKind;
  resetKey: number;
  frameAllKey?: number;
  replay: { id: string; frame: number } | null;
  /** Let the effect workshop start its replay clock after drawing the loaded effect for the first time. */
  onReplayReady?: () => void;
  playing?: boolean;
  captureRef?: MutableRefObject<CaptureViewport | null>;
  onSelect(id: string | null): void;
  onSelectActor?: (id: string | null) => void;
  onActorMeta?: (actorId: string, meta: ActorMeta) => void;
  onDropAsset(assetId: string, x: number, z: number, anchor?: "preview"): void;
  onBeginMove?: (id: string) => void;
  onPreviewMove?: (id: string, patch: { x: number; y: number; z: number }) => void;
  onCommitMove?: () => void;
  /** Show socket markers (bone attach points) of the selection, as `.socket` chips over the canvas. */
  socketMarkers?: boolean;
  onStageError?: (message: string) => void;
}

const said = (error: unknown) => (error instanceof Error ? error.message : String(error));

export default function Viewport(props: ViewportProps) {
  const container = useRef<HTMLDivElement>(null), area = useRef<HTMLDivElement>(null);
  const [stageError, setStageError] = useState<string | null>(null);
  // Of the picture on the canvas.
  const [size, setSize] = useState({ width: 0, height: 0 });
  const latest = useRef(props);
  latest.current = props;
  const requestDraw = useRef<() => void>(() => {});
  const { scene } = props;
  useEffect(() => requestDraw.current(), [
    props.items, props.actors, props.frame, props.fps, scene?.playCamera, scene?.track, scene?.shots, scene?.picture, scene?.through, scene?.set, scene?.quality, props.selectedId,
    props.selectedActorId, props.soloLayerId, props.grid, props.view, props.resetKey, props.frameAllKey, props.replay, props.anchorEnabled, props.playing, props.socketMarkers,
  ]);

  useEffect(() => {
    const host = container.current!, canvas = document.createElement("canvas"), whole = !!latest.current.scene;
    let renderer: THREE.WebGLRenderer;
    try {
      // Pictures are drawn multisampled into targets of their own. Only the marks over a scene go to the canvas directly.
      renderer = new THREE.WebGLRenderer({ canvas, antialias: whole, alpha: false, powerPreference: "high-performance" });
    } catch (error) {
      setStageError(t("无法显示三维画面：这台电脑或当前的显卡驱动不支持 WebGL 2。{reason}", { reason: said(error) }));
      return;
    }
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    canvas.setAttribute("aria-label", t("可旋转的三维特效预览场景"));
    canvas.style.cssText = "width:100%;height:100%;display:block;touch-action:none;";
    host.appendChild(canvas);

    let pending = false, disposed = false;
    /** Draws what has changed by then, once. */
    function invalidate() {
      if (pending || disposed) return;
      pending = true;
      queueMicrotask(() => {
        if (disposed) return;
        try {
          draw();
          setStageError(null);
        } catch (error) {
          setStageError(said(error));
          latest.current.onStageError?.(said(error));
        }
        pending = false;
      });
    }
    const setLook: SetLook | null = whole ? createSetLook(renderer, latest.current.scene!.quality) : null;
    const look: Look = setLook ?? createWorkshopLook(renderer, invalidate);
    const view = createViewCamera(canvas, invalidate), labels = createLabels(host, view);
    const content = createStageContent(look.scene, invalidate, (id, meta) => latest.current.onActorMeta?.(id, meta));
    const gizmo = createMoveGizmo(), ring = createSelectionRing(), anchor = createPreviewAnchor(host);
    const marks = new THREE.Group();
    look.marks.add(marks);
    const marksChanged = () => look.marksChanged() || invalidate();
    const pointing = createPointing({
      host, canvas, view, content, gizmo, labels, onChange: invalidate, ground: look.ground,
      nearAnchor: (x, y) => anchor.near(latest.current.frame, x, y, view),
      onMarks: () => {
        anchor.show(latest.current.frame, latest.current.anchorEnabled, pointing.snapped, view);
        marksChanged();
      },
      handlers: () => ({
        ...latest.current,
        onSelect(picked) {
          const { onSelect, onSelectActor } = latest.current;
          if (picked?.kind === "actor") {
            onSelect(null);
            onSelectActor?.(picked.id);
          } else {
            onSelectActor?.(null);
            onSelect(picked?.id ?? null);
          }
        },
      }),
    });
    marks.add(gizmo.root, ring.root, anchor.root, pointing.marker);
    requestDraw.current = invalidate;
    canvas.addEventListener("webglcontextrestored", invalidate);
    window.addEventListener("studio-presets-changed", content.retry);

    const groundAt = (x: number, z: number) => look.ground(new THREE.Raycaster(new THREE.Vector3(x, 1e4, z), new THREE.Vector3(0, -1, 0)))?.y ?? 0;

    let lastView: ViewKind | null = null, lastReset = -1, lastFrameAll = props.frameAllKey ?? 0;
    const cameraNow = () => {
      const { scene, frame } = latest.current;
      if (scene?.playCamera) return scene.playCamera;
      return scene?.track ? cameraAt(scene.track, scene.shots, frame) : null;
    };
    const shown = (): Shown => {
      const { items, actors = [], frame, fps, replay, selectedId, selectedActorId = null, soloLayerId = null } = latest.current;
      return { items, actors, frame, fps, replay, selectedId, selectedActorId, soloLayerId };
    };

    function placeCamera() {
      const { scene, view: kind, resetKey, frameAllKey = 0 } = latest.current, shot = scene?.through ? cameraNow() : null;
      view.setPicture(scene?.picture ?? null);
      view.controls.enabled = !shot && !pointing.moving;
      view.controls.enableRotate = kind === "perspective";
      if (shot) view.follow(shot);
      else if (resetKey !== lastReset || kind !== lastView) {
        // A scene that is just opened is shown through its camera as soon as that is computed.
        if (scene && lastReset !== -1) view.frame(content.room(), kind);
        else view.home(kind);
      } else if (frameAllKey !== lastFrameAll) view.frame(content.room(), kind);
      [lastReset, lastView, lastFrameAll] = [resetKey, kind, frameAllKey];
      view.setLens();
      const rect = view.rect(), element = area.current;
      if (element) {
        for (const side of ["left", "top", "width", "height"] as const) element.style[side] = `${rect[side]}px`;
        element.dataset.through = String(!!shot);
        setSize((last) => (last.width === rect.width && last.height === rect.height ? last : { width: rect.width, height: rect.height }));
      }
      return shot;
    }

    function drawSight(shot: ReturnType<typeof cameraNow>) {
      // The camera is thrown only while the picture is drawn, so that the controls keep their own place.
      const back = view.keep(), { camera, controls } = view;
      const lens = shot?.lens ?? { focus: camera.position.distanceTo(controls.target), fStop: null, sensor: SENSOR };
      throwCamera(camera, content.thrown(camera.position));
      look.draw({ camera, rect: view.rect(), lens, moving: !!latest.current.playing });
      back();
    }

    function draw() {
      const { scene, frame, anchorEnabled, grid, socketMarkers } = latest.current;
      if (setLook && scene) {
        setLook.setQuality(scene.quality);
        setLook.setSet(scene.set);
      }
      const notices = content.show(shown(), anchor.at(frame).toArray()), shot = placeCamera();
      look.setGrid(grid);
      const selected = content.selection();
      gizmo.root.visible = ring.root.visible = !!selected;
      if (selected) {
        gizmo.root.position.copy(selected.at);
        gizmo.root.scale.setScalar(view.handleSize(selected.at));
        const { x, z, radius } = selected.circle;
        ring.place(x, groundAt(x, z), z, radius);
      }
      anchor.show(frame, anchorEnabled, pointing.snapped, view);
      labels.placeSockets(socketMarkers ? content.sockets() : []);
      labels.placeNotices(notices);
      look.scene.updateMatrixWorld(true);
      drawSight(shot);
      if (latest.current.replay && !content.replayBusy) latest.current.onReplayReady?.();
      canvas.dataset.renderCount = String(Number(canvas.dataset.renderCount ?? 0) + 1);
    }

    const observer = new ResizeObserver(() => resize());
    function resize() {
      const bounds = host.getBoundingClientRect(), width = Math.max(1, bounds.width), height = Math.max(1, bounds.height);
      if (width === view.width && height === view.height) return;
      view.setSize(width, height);
      look.setSize(width, height, Math.min(window.devicePixelRatio || 1, 1.75));
      invalidate();
    }
    observer.observe(host);
    resize();
    invalidate();

    /** The picture of the workshop as it is on the canvas, without the marks. */
    function photograph(maxWidth: number): HTMLCanvasElement | null {
      marks.visible = false;
      try {
        // Right before the canvas is read: the browser clears it as soon as it has shown it.
        drawSight(null);
      } finally {
        marks.visible = true;
      }
      if (!canvas.width || !canvas.height) return null;
      const scale = Math.min(1, maxWidth / canvas.width);
      const picture = Object.assign(document.createElement("canvas"), { width: Math.max(64, Math.round(canvas.width * scale)), height: Math.max(64, Math.round(canvas.height * scale)) });
      picture.getContext("2d")!.drawImage(canvas, 0, 0, picture.width, picture.height);
      return picture;
    }

    /** The picture of a scene in the size that the stills of the daemon have (core_daemon/scene_design/look.py). */
    async function develop(maxWidth: number, problems: string[]): Promise<HTMLCanvasElement | null> {
      const { scene, frame } = latest.current, shot = cameraNow();
      if (!shot || !scene?.set) return null;
      const width = Math.min(Math.round(maxWidth), scene.picture.width), height = Math.max(1, Math.round((width * scene.picture.height) / scene.picture.width));
      const camera = new THREE.PerspectiveCamera(), picture = Object.assign(document.createElement("canvas"), { width, height }), to = picture.getContext("2d")!;
      putCamera(camera, shot);
      throwCamera(camera, content.thrown(camera.position));
      to.putImageData(setLook!.capture(camera, shot.lens, width, height), 0, 0);
      const ui = scene.interfaces ? interfacesAt(scene.ui, frame, scene.interfaces.documents) : [];
      if (ui.length) try {
        // A page cannot photograph itself, so the daemon lays them over the picture, with the same component.
        const png = await apiBytes("/production/scene/interfaces", post({ ui, frame, picture: picture.toDataURL("image/png") }));
        to.drawImage(await createImageBitmap(new Blob([png])), 0, 0);
      } catch (error) {
        problems.push(t("画面上的界面没有拍进去：{reason}", { reason: said(error) }));
      }
      return picture;
    }

    const { captureRef, controlsRef } = latest.current;
    if (captureRef)
      captureRef.current = async (maxWidth = 960) => {
        // The first draw starts loading what was just added.
        if (!disposed) draw();
        const giveUp = performance.now() + CAPTURE_WAIT_MS;
        // At least one turn: a frame that was just set has to reach the stage.
        do await new Promise((resolve) => setTimeout(resolve, 50));
        while (!disposed && performance.now() < giveUp && (latest.current.scene?.pending || content.busy));
        if (disposed) return null;
        content.show(shown(), anchor.at(latest.current.frame).toArray());
        look.scene.updateMatrixWorld(true);
        const problems = [...content.problems(), ...(latest.current.scene?.problems ?? [])];
        if (latest.current.scene?.pending) problems.push(t("布景、镜头或界面还没准备好，这张图可能不是场景现在的样子"));
        const picture = await (setLook ? develop(maxWidth, problems) : photograph(maxWidth));
        invalidate();
        return picture && { width: picture.width, height: picture.height, imageDataUrl: picture.toDataURL("image/png"), problems };
      };
    if (controlsRef)
      controlsRef.current = {
        camera: () => ({ position: view.camera.position.toArray(), target: view.controls.target.toArray(), fov: view.opening }),
        extent: content.extent,
        groundAt,
      };
    return () => {
      disposed = true;
      if (controlsRef) controlsRef.current = null;
      if (captureRef) captureRef.current = null;
      requestDraw.current = () => {};
      observer.disconnect();
      canvas.removeEventListener("webglcontextrestored", invalidate);
      window.removeEventListener("studio-presets-changed", content.retry);
      for (const part of [pointing, labels, anchor, gizmo, ring, content, look, view, renderer]) part.dispose();
      canvas.remove();
    };
  }, []);

  const over = useMemo(() => scene?.through && scene.interfaces && size.width > 0 && (
    <Interfaces rows={scene.ui} frame={props.frame} width={size.width} height={size.height} source={scene.interfaces} />
  ), [scene?.through, scene?.interfaces, scene?.ui, props.frame, size]);
  return (
    <div ref={container} data-testid="scene-canvas" className="three-viewport" style={{ position: "absolute", inset: 0, overflow: "hidden" }}>
      {scene && <div ref={area} className="picture-area">{over}</div>}
      {stageError && (
        <div className="banner error" role="alert" style={{ position: "absolute", top: 12, left: 12, right: 12, zIndex: 20, pointerEvents: "auto" }}>
          <span>{stageError}</span>
        </div>
      )}
    </div>
  );
}

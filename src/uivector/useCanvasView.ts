import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import type { UiArtboard, UiDocument } from "./model";

/** Pan and zoom of the canvas. */
export function useCanvasView() {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState(0.55);
  const [pan, setPan] = useState({ x: 40, y: 36 });
  const [panning, setPanning] = useState(false);
  const drag = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const now = useRef({ zoom, pan });
  now.current = { zoom, pan };

  const area = () => {
    const rect = stageRef.current?.getBoundingClientRect();
    return rect && rect.width >= 80 && rect.height >= 80 ? rect : null;
  };

  const fit = useCallback((doc: UiDocument | null) => {
    const rect = area();
    if (!rect || !doc?.artboards.length) return;
    const boards = doc.artboards;
    const left = Math.min(...boards.map((ab) => ab.x)), top = Math.min(...boards.map((ab) => ab.y - 30));
    const width = Math.max(200, Math.max(...boards.map((ab) => ab.x + ab.width)) - left);
    const height = Math.max(200, Math.max(...boards.map((ab) => ab.y + ab.height)) - top);
    const next = Math.max(0.02, Math.min(1.1, (rect.width - 96) / width, (rect.height - 96) / height));
    setZoom(Number(next.toFixed(3)));
    setPan({ x: Math.round((rect.width - width * next) / 2 - left * next), y: Math.round((rect.height - height * next) / 2 - top * next) });
  }, []);

  /** Shows one artboard as large as it fits; alone it stands at the origin. */
  const focus = useCallback((ab: UiArtboard, alone = false) => {
    const rect = area();
    if (!rect) return;
    const [padX, padY, most] = alone ? [36, 68, 1.85] : [48, 56, 1.35];
    const next = Math.max(0.05, Math.min(most, (rect.width - padX * 2) / ab.width, (rect.height - padY * 2) / (ab.height + 34)));
    const [x, y] = alone ? [0, 0] : [ab.x, ab.y];
    setZoom(Number(next.toFixed(3)));
    setPan({ x: Math.round((rect.width - ab.width * next) / 2 - x * next), y: Math.round((rect.height - (ab.height + 28) * next) / 2 - (y - 12) * next - (alone ? 12 : 0)) });
  }, []);

  /** Zooms around a point of the window, the middle of the canvas when none is given. */
  const zoomAt = useCallback((wanted: number, clientX?: number, clientY?: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    const before = now.current;
    const next = Number(Math.max(0.02, Math.min(4, wanted)).toFixed(3));
    setZoom(next);
    if (!rect) return;
    const x = clientX !== undefined ? clientX - rect.left : rect.width / 2, y = clientY !== undefined ? clientY - rect.top : rect.height / 2;
    setPan({ x: Math.round(x - ((x - before.pan.x) / before.zoom) * next), y: Math.round(y - ((y - before.pan.y) / before.zoom) * next) });
  }, []);

  // React's own wheel listener is passive and could not keep the page from scrolling.
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomAt(now.current.zoom * (e.deltaY < 0 ? 1.09 : 0.92), e.clientX, e.clientY);
    };
    stage.addEventListener("wheel", onWheel, { passive: false });
    return () => stage.removeEventListener("wheel", onWheel);
  }, [zoomAt]);

  useEffect(() => {
    if (!panning) return;
    const onMove = (e: PointerEvent) => {
      const from = drag.current;
      if (from) setPan({ x: from.origX + (e.clientX - from.startX), y: from.origY + (e.clientY - from.startY) });
    };
    const stop = () => {
      drag.current = null;
      setPanning(false);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", stop);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", stop);
    };
  }, [panning]);

  const startPan = (e: ReactPointerEvent) => {
    e.preventDefault();
    drag.current = { startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
    setPanning(true);
  };
  const stopPan = useCallback(() => {
    drag.current = null;
    setPanning(false);
  }, []);
  /** Where a point of the window lies on the canvas. */
  const place = (clientX: number, clientY: number): [number, number] => {
    const rect = stageRef.current!.getBoundingClientRect();
    return [Math.round((clientX - rect.left - pan.x) / zoom), Math.round((clientY - rect.top - pan.y) / zoom)];
  };
  return { stageRef, zoom, pan, panning, fit, focus, zoomAt, startPan, stopPan, place };
}

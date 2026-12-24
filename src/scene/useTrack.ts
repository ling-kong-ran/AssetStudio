import { useEffect, useMemo, useRef, useState } from "react";
import { apiJson, post } from "../coreApi";
import type { CameraTrack, Scene } from "../types";
import { blank } from "./format";

/** The parts of a scene that decide what its cameras do. */
type Seen = Pick<Scene, "name" | "fps" | "frames" | "frame" | "actors" | "items" | "shots" | "set">;
const SETTLE_MS = 160;

/**
 * The cameras of a scene as the daemon works them out (core_daemon/scene_design/camera.py). The last answer stays while a
 * new one is on its way; `problem` says why there is none for the scene as it is now.
 */
export function useTrack(scene: Seen): { track: CameraTrack | null; pending: boolean; problem: string; retry: () => void } {
  const { name, fps, frames, frame, actors, items, shots, set } = scene;
  const asked = useMemo<Scene>(
    () => ({ ...blank(name), fps, frames, frame, actors, items, shots, set }),
    // The name does not move a camera.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [fps, frames, frame, actors, items, shots, set],
  );
  const [answer, setAnswer] = useState<{ of: Scene | null; track: CameraTrack | null; problem: string }>({ of: null, track: null, problem: "" });
  const [tries, setTries] = useState(0);
  const first = useRef(true);
  useEffect(() => {
    let live = true;
    const timer = setTimeout(() => {
      apiJson<CameraTrack>("/production/scene/shots/bake", post({ scene: asked })).then(
        (track) => live && setAnswer({ of: asked, track, problem: "" }),
        (error) => live && setAnswer((last) => ({ of: asked, track: last.track, problem: error instanceof Error ? error.message : String(error) })),
      );
    }, first.current ? 0 : SETTLE_MS);
    first.current = false;
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [asked, tries]);
  return { track: answer.track, pending: answer.of !== asked, problem: answer.problem, retry: () => setTries((n) => n + 1) };
}

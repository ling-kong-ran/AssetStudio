import { useEffect, useRef, useState } from "react";
import { apiBytes, apiJson, post } from "../coreApi";
import type { Scene } from "../types";
import { loadSet, type BuiltSet, type LoadedSet } from "./picture/set";

const SETTLE_MS = 160;

/**
 * The set of a scene as the daemon builds it (core_daemon/scene_design/sets.py), ready to be drawn. The last one stays
 * while a new one is on its way; `problem` says why there is none for the scene as it is now.
 */
export function useBuiltSet(set: Scene["set"]): { built: LoadedSet | null; pending: boolean; problem: string; retry: () => void } {
  const [answer, setAnswer] = useState<{ of: Scene["set"] | null; built: LoadedSet | null; problem: string }>({ of: null, built: null, problem: "" });
  const [tries, setTries] = useState(0);
  // The daemon builds one set after the other. One is asked for at a time, so that values passed over meanwhile are never built.
  const busy = useRef<Promise<void>>(Promise.resolve());
  useEffect(() => {
    let live = true;
    const ask = async () => {
      if (!live) return;
      const { glb, sky, ...about } = await apiJson<BuiltSet & { digest: string; glb: string; sky: string }>("/production/scene/set/build", post({ set }));
      if (!live) return;
      const [model, picture] = await Promise.all([apiBytes(glb), apiBytes(sky)]);
      const built = live ? await loadSet(about, model, picture) : null;
      if (live) setAnswer({ of: set, built, problem: "" });
      else built?.dispose();
    };
    const timer = setTimeout(() => {
      busy.current = busy.current.then(ask).catch((error) => {
        if (live) setAnswer((last) => ({ of: set, built: last.built, problem: error instanceof Error ? error.message : String(error) }));
      });
    }, tries || answer.of ? SETTLE_MS : 0);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // The time to settle is for the changes after the first one.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [set, tries]);
  const { built } = answer;
  useEffect(() => () => built?.dispose(), [built]);
  return { built, pending: answer.of !== set, problem: answer.problem, retry: () => setTries((n) => n + 1) };
}

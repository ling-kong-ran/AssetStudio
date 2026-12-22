import { useEffect, useRef, useState } from "react";
import { fetchDeliveries, type DeliveredVersion, type PublishTarget } from "../coreApi";
import type { EngineFolders } from "./deliveryPrefs";

/** Engines in which a delivery can take the place of an earlier version. */
const UPDATABLE: PublishTarget[] = ["godot", "unity", "unreal"];

interface Loaded { key: string; options: DeliveredVersion[]; error: unknown }
interface Picked { key: string; replaces: string | null }

/** Versions of this model in one engine project, and the one a delivery takes the place of (null: added as a new model). */
export interface EngineVersions { engine: PublishTarget; options: DeliveredVersion[]; error: unknown; replaces: string | null }

/** An update is the default only when a single delivered version leads to this one; otherwise the user picks. */
const usual = (options: DeliveredVersion[]) => {
  const direct = options.filter((o) => o.direct);
  return direct.length === 1 ? direct[0].assetId : null;
};

const choice = (options: DeliveredVersion[], picked: Picked | undefined, key: string) =>
  picked?.key === key && (picked.replaces === null || options.some((o) => o.assetId === picked.replaces)) ? picked.replaces : usual(options);

/** What the engine projects of a delivery already hold of this model. */
export function useDeliveredVersions(assetId: string | null, engines: PublishTarget[], folders: EngineFolders) {
  const [loaded, setLoaded] = useState<Partial<Record<PublishTarget, Loaded>>>({});
  const [picked, setPicked] = useState<Partial<Record<PublishTarget, Picked>>>({});
  const [round, setRound] = useState(0);
  const asked = UPDATABLE.filter((engine) => engines.includes(engine));
  const keyOf = (engine: PublishTarget) => JSON.stringify([assetId, folders[engine] ?? null]);
  const keys = JSON.stringify(asked.map((engine) => [engine, keyOf(engine)]));
  const latest = useRef(keys);
  latest.current = keys;

  useEffect(() => {
    if (!assetId) return;
    for (const engine of asked) {
      const key = keyOf(engine);
      const keep = (options: DeliveredVersion[], error: unknown) => {
        if (latest.current === keys) setLoaded((all) => ({ ...all, [engine]: { key, options, error } }));
      };
      fetchDeliveries(assetId, engine, folders[engine] ?? null).then((res) => keep(res.updatable, null), (error: unknown) => keep([], error));
    }
    // `keys` stands for the asset, the engines and their folders.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keys, round]);

  return {
    list: asked.map((engine): EngineVersions => {
      const key = keyOf(engine), now = loaded[engine]?.key === key ? loaded[engine] : undefined;
      return { engine, options: now?.options ?? [], error: now?.error ?? null, replaces: choice(now?.options ?? [], picked[engine], key) };
    }),
    choose: (engine: PublishTarget, replaces: string | null) => setPicked((all) => ({ ...all, [engine]: { key: keyOf(engine), replaces } })),
    /** What a delivery started now uses. Asks again, so one started early does not add a second copy. */
    async resolve(engine: PublishTarget): Promise<string | null> {
      if (!assetId || !UPDATABLE.includes(engine)) return null;
      return choice((await fetchDeliveries(assetId, engine, folders[engine] ?? null)).updatable, picked[engine], keyOf(engine));
    },
    /** After a delivery: the projects hold something else now. */
    reload() { setPicked({}); setRound((n) => n + 1); },
  };
}

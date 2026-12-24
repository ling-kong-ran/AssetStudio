import { useEffect, useRef, useState } from "react";
import type { Deliveries, DeliveredVersion, PublishTarget } from "../coreApi";
import type { EngineFolders } from "./deliveryPrefs";

/** Engines in which a delivery can take the place of an earlier version. */
const UPDATABLE: PublishTarget[] = ["godot", "unity", "unreal"];

/** What is delivered: which one it is, and how to ask what a project holds of it. */
export interface Delivered { id: string; ask: (engine: PublishTarget, folder: string | null) => Promise<Deliveries> }

interface Loaded { key: string; found: Deliveries; error: unknown }
interface Picked { key: string; replaces: string | null }

/** What of this is in one engine project (`delivered`: this very one), and what a delivery takes the place of (null: it is added). */
export interface EngineVersions {
  engine: PublishTarget; options: DeliveredVersion[]; delivered: boolean; unreadable: string[]; error: unknown; replaces: string | null;
}

const NOTHING: Deliveries = { delivered: false, updatable: [], unreadable: [] };

/** An update is the default only when a single delivered version leads to this one; otherwise the user picks. */
const usual = (options: DeliveredVersion[]) => {
  const direct = options.filter((o) => o.direct);
  return direct.length === 1 ? direct[0].id : null;
};

const choice = (options: DeliveredVersion[], picked: Picked | undefined, key: string) =>
  picked?.key === key && (picked.replaces === null || options.some((o) => o.id === picked.replaces)) ? picked.replaces : usual(options);

/** What the engine projects of a delivery already hold of this. */
export function useDeliveredVersions(what: Delivered | null, engines: PublishTarget[], folders: EngineFolders) {
  const [loaded, setLoaded] = useState<Partial<Record<PublishTarget, Loaded>>>({});
  const [picked, setPicked] = useState<Partial<Record<PublishTarget, Picked>>>({});
  const [round, setRound] = useState(0);
  const asked = UPDATABLE.filter((engine) => engines.includes(engine));
  const keyOf = (engine: PublishTarget) => JSON.stringify([what?.id, folders[engine] ?? null]);
  const keys = JSON.stringify(asked.map((engine) => [engine, keyOf(engine)]));
  const latest = useRef(keys);
  latest.current = keys;

  useEffect(() => {
    if (!what) return;
    for (const engine of asked) {
      const key = keyOf(engine);
      const keep = (found: Deliveries, error: unknown) => {
        if (latest.current === keys) setLoaded((all) => ({ ...all, [engine]: { key, found, error } }));
      };
      what.ask(engine, folders[engine] ?? null).then((found) => keep(found, null), (error: unknown) => keep(NOTHING, error));
    }
    // `keys` stands for what is delivered, the engines and their folders.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keys, round]);

  return {
    list: asked.map((engine): EngineVersions => {
      const key = keyOf(engine), now = loaded[engine]?.key === key ? loaded[engine] : undefined;
      const { updatable: options, delivered, unreadable } = now?.found ?? NOTHING;
      return { engine, options, delivered, unreadable, error: now?.error ?? null, replaces: choice(options, picked[engine], key) };
    }),
    choose: (engine: PublishTarget, replaces: string | null) => setPicked((all) => ({ ...all, [engine]: { key: keyOf(engine), replaces } })),
    /** What a delivery started now uses. Asks again, so one started early does not add a second copy. */
    async resolve(engine: PublishTarget): Promise<string | null> {
      if (!what || !UPDATABLE.includes(engine)) return null;
      return choice((await what.ask(engine, folders[engine] ?? null)).updatable, picked[engine], keyOf(engine));
    },
    /** After a delivery: the projects hold something else now. */
    reload() { setPicked({}); setRound((n) => n + 1); },
  };
}

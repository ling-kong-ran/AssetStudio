import { useState } from "react";
import type { PublishTarget } from "../coreApi";
import { getEffectiveProjectId, projectDraftKey, useProjects } from "../projects";

const ENGINES_KEY = "asset-studio.model.engines";
const FOLDERS_KEY = "asset-studio.model.engine-folders";
const TARGETS: readonly PublishTarget[] = ["blender", "godot", "unity", "unreal"];

export type EngineFolders = Partial<Record<PublishTarget, string>>;

/** `target` is the project's target engine the choice was made under: once that changes, the project setting counts again. */
interface EngineChoice { target: string; engines: PublishTarget[] }

const isTarget = (value: unknown): value is PublishTarget => TARGETS.includes(value as PublishTarget);

function read(key: string): unknown {
  try { return JSON.parse(localStorage.getItem(key) || "null"); } catch { return null; }
}

function write(key: string, value: unknown) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode: kept until the page closes */ }
}

function savedChoice(raw: unknown): EngineChoice | null {
  // A bare list was saved before the project's target engine was taken into account.
  if (Array.isArray(raw)) return { target: "", engines: raw.filter(isTarget) };
  const choice = raw as Partial<EngineChoice> | null;
  return choice && typeof choice.target === "string" && Array.isArray(choice.engines)
    ? { target: choice.target, engines: choice.engines.filter(isTarget) } : null;
}

function savedFolders(raw: unknown): EngineFolders {
  if (!raw || typeof raw !== "object") return {};
  return Object.fromEntries(Object.entries(raw).filter(([key, path]) => isTarget(key) && typeof path === "string" && path));
}

/** The engines and engine project folders to deliver into. Remembered per project; the project's own settings are the default. */
export function useDeliveryPrefs() {
  const { projects } = useProjects();
  const settings = projects.find((p) => p.id === getEffectiveProjectId())?.settings;
  const target = settings?.targetEngine ?? "";
  const enginesKey = projectDraftKey(ENGINES_KEY), foldersKey = projectDraftKey(FOLDERS_KEY);
  // By storage key: the project is only known once the project list has loaded.
  const [choices, setChoices] = useState<Record<string, EngineChoice>>({});
  const [folders, setFolders] = useState<Record<string, EngineFolders>>({});

  const choice = choices[enginesKey] ?? savedChoice(read(enginesKey));
  const engines: PublishTarget[] = choice && choice.target === target ? choice.engines
    : isTarget(target) ? [target] : ["godot", "unity", "unreal"];
  const engineFolders = folders[foldersKey] ?? savedFolders(read(foldersKey));

  return {
    engines,
    engineFolders,
    /** The budget tier of the project's target platform. Only these two platforms have one. */
    platform: settings?.platform === "mobile" ? "mobile" as const : settings?.platform === "pc_console" ? "pc" as const : null,
    toggleEngine(engine: PublishTarget) {
      const next = { target, engines: engines.includes(engine) ? engines.filter((e) => e !== engine) : [...engines, engine] };
      setChoices((all) => ({ ...all, [enginesKey]: next }));
      write(enginesKey, next);
    },
    setEngineFolder(engine: PublishTarget, path: string | null) {
      const next = { ...engineFolders };
      if (path) next[engine] = path; else delete next[engine];
      setFolders((all) => ({ ...all, [foldersKey]: next }));
      write(foldersKey, next);
    },
  };
}

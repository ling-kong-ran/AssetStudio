import { useSyncExternalStore } from "react";
import { apiJson, setProjectHeaderProvider } from "./coreApi";

export type ProjectItemKind =
  | "asset"
  | "audio"
  | "scene"
  | "ui_doc"
  | "assembly"
  | "frame_note"
  | "model_job"
  | "single_asset"
  | "reference_job"
  | "concept_draft";

export interface ProjectSettings {
  brief: string;
  targetEngine: string;
  platform: string;
}

export interface ProjectCounts {
  asset: number;
  model: number;
  motion: number;
  effect: number;
  audio: number;
  scene: number;
  ui_doc: number;
  assembly: number;
  frame_note: number;
  model_job: number;
  single_asset: number;
  reference_job: number;
  concept_draft?: number;
  total: number;
}

export interface ProjectSummary {
  id: string;
  name: string;
  createdAt: number;
  archived: boolean;
  isDefault: boolean;
  active: boolean;
  settings: ProjectSettings;
  counts: ProjectCounts;
}

export interface ProjectsSnapshot {
  projects: ProjectSummary[];
  activeProjectId: string;
  defaultProjectId: string;
  /** Currently selected id in the UI, or "all" for 全部项目, or "" before initial load. */
  selectedProjectId: string;
  loaded: boolean;
  loading: boolean;
  error: string | null;
  /** Monotonic counter bumped whenever lists should refetch (switch or move). */
  revision: number;
}

export const ALL_PROJECTS_ID = "all";
const STORAGE_KEY = "asset-studio.selected-project";

function readStoredSelection(): string {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw && /^[A-Za-z0-9_-]{1,64}$/.test(raw)) return raw;
  } catch {
    // ignore private mode
  }
  return "";
}

function writeStoredSelection(id: string): void {
  try {
    if (id) window.localStorage.setItem(STORAGE_KEY, id);
    else window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore private mode
  }
}

let state: ProjectsSnapshot = {
  projects: [],
  activeProjectId: "",
  defaultProjectId: "",
  selectedProjectId: readStoredSelection(),
  loaded: false,
  loading: false,
  error: null,
  revision: 0,
};

const listeners = new Set<() => void>();
let openItemProjectId: string | null = null;
let inflightLoad: Promise<ProjectsSnapshot> | null = null;

function emit() {
  for (const fn of listeners) fn();
}

function updateState(patch: Partial<ProjectsSnapshot>) {
  state = { ...state, ...patch };
  emit();
}

export function getProjectsSnapshot(): ProjectsSnapshot {
  return state;
}

export function getSelectedProjectId(): string {
  return state.selectedProjectId;
}

export function getEffectiveProjectId(): string {
  if (state.selectedProjectId && state.selectedProjectId !== ALL_PROJECTS_ID) {
    return state.selectedProjectId;
  }
  return state.activeProjectId || state.defaultProjectId || "";
}

export function isDefaultProjectId(id?: string): boolean {
  const target = id ?? getEffectiveProjectId();
  if (!target) return true;
  if (!state.defaultProjectId) return true;
  return target === state.defaultProjectId;
}

/**
 * Resolve a per-project browser storage key. The default project keeps the legacy unprefixed
 * key so existing drafts become the default project's without migration.
 */
export function projectDraftKey(baseKey: string, projectId?: string): string {
  const pid = projectId ?? getEffectiveProjectId();
  if (!pid || isDefaultProjectId(pid)) return baseKey;
  return `${baseKey}::${pid}`;
}

export function projectCompositionPrefix(projectId?: string): string {
  const pid = projectId ?? getEffectiveProjectId();
  if (!pid || isDefaultProjectId(pid)) return "asset-studio.v1.composition.";
  return `asset-studio.v1.p.${pid}.composition.`;
}

export function reportOpenItemProject(projectId: string | null | undefined): void {
  openItemProjectId = projectId || null;
}

export function getOpenItemProject(): string | null {
  return openItemProjectId;
}

export function projectNameById(projectId: string | null | undefined): string {
  if (!projectId) return "";
  return state.projects.find((p) => p.id === projectId)?.name ?? "";
}

export function useProjects(): ProjectsSnapshot {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => state,
    () => state,
  );
}

// Wire the selected project header into the shared coreApi helper.
setProjectHeaderProvider(() => state.selectedProjectId || undefined);

export async function refreshProjects(bumpRevision = false): Promise<ProjectsSnapshot> {
  if (inflightLoad) return inflightLoad;
  updateState({ loading: true });
  inflightLoad = (async () => {
    try {
      const res = await apiJson<{
        activeProjectId: string;
        defaultProjectId: string;
        projects: ProjectSummary[];
      }>("/projects");
      const validActive = new Set(res.projects.filter((p) => !p.archived).map((p) => p.id));
      let nextSelected = state.selectedProjectId;
      if (nextSelected !== ALL_PROJECTS_ID && !validActive.has(nextSelected)) {
        nextSelected = res.activeProjectId || res.defaultProjectId || "";
        writeStoredSelection(nextSelected);
      }
      updateState({
        projects: res.projects,
        activeProjectId: res.activeProjectId,
        defaultProjectId: res.defaultProjectId,
        selectedProjectId: nextSelected,
        loaded: true,
        loading: false,
        error: null,
        revision: bumpRevision ? state.revision + 1 : state.revision,
      });
      return state;
    } catch (err) {
      updateState({
        loading: false,
        error: err instanceof Error ? err.message : String(err),
      });
      return state;
    } finally {
      inflightLoad = null;
    }
  })();
  return inflightLoad;
}

export async function selectProject(nextId: string): Promise<void> {
  const prevId = state.selectedProjectId;
  if (!nextId || nextId === prevId) return;
  const keepMounted =
    nextId === ALL_PROJECTS_ID ||
    (Boolean(openItemProjectId) && openItemProjectId === nextId);

  writeStoredSelection(nextId);
  updateState({
    selectedProjectId: nextId,
    activeProjectId: nextId === ALL_PROJECTS_ID ? state.activeProjectId : nextId,
    revision: state.revision + 1,
  });

  if (nextId !== ALL_PROJECTS_ID) {
    try {
      await apiJson(`/projects/${encodeURIComponent(nextId)}/activate`, {
        method: "POST",
        body: "{}",
      });
      updateState({ error: null });
    } catch (err) {
      const prevActive = prevId === ALL_PROJECTS_ID ? state.activeProjectId : prevId;
      writeStoredSelection(prevId);
      updateState({
        selectedProjectId: prevId,
        activeProjectId: prevActive,
        error: err instanceof Error ? err.message : String(err),
      });
      return;
    }
  }

  window.dispatchEvent(
    new CustomEvent("studio-project-changed", {
      detail: { prevId, nextId, keepMounted },
    }),
  );
  void refreshProjects(false);
}

export async function createProject(
  name: string,
  options?: { activate?: boolean; settings?: Partial<ProjectSettings> },
): Promise<ProjectSummary> {
  const activate = options?.activate ?? true;
  const res = await apiJson<{ ok: boolean; project: ProjectSummary }>("/projects", {
    method: "POST",
    body: JSON.stringify({ name, activate, settings: options?.settings }),
  });
  await refreshProjects(false);
  if (activate) {
    await selectProject(res.project.id);
  }
  return res.project;
}

export async function updateProject(
  id: string,
  patch: { name?: string; settings?: Partial<ProjectSettings> },
): Promise<ProjectSummary> {
  const res = await apiJson<{ ok: boolean; project: ProjectSummary }>(
    `/projects/${encodeURIComponent(id)}`,
    {
      method: "PATCH",
      body: JSON.stringify(patch),
    },
  );
  await refreshProjects(false);
  return res.project;
}

export async function archiveProject(id: string): Promise<void> {
  const res = await apiJson<{ ok: boolean; project: ProjectSummary; activeProjectId: string }>(
    `/projects/${encodeURIComponent(id)}/archive`,
    { method: "POST", body: "{}" },
  );
  const wasSelected = state.selectedProjectId === id;
  await refreshProjects(false);
  if (wasSelected && res.activeProjectId) {
    await selectProject(res.activeProjectId);
  }
}

export async function restoreProject(id: string): Promise<void> {
  await apiJson(`/projects/${encodeURIComponent(id)}/restore`, {
    method: "POST",
    body: "{}",
  });
  await refreshProjects(false);
}

export async function deleteProject(id: string, moveTo?: string): Promise<void> {
  const qs = moveTo ? `?moveTo=${encodeURIComponent(moveTo)}` : "";
  const res = await apiJson<{ ok: boolean; deleted: string; activeProjectId: string }>(
    `/projects/${encodeURIComponent(id)}${qs}`,
    { method: "DELETE" },
  );
  const wasSelected = state.selectedProjectId === id;
  await refreshProjects(true);
  if (wasSelected && res.activeProjectId) {
    await selectProject(res.activeProjectId);
  } else {
    window.dispatchEvent(new CustomEvent("studio-project-items-changed"));
  }
}

export async function moveItemsToProject(
  targetProjectId: string,
  kind: ProjectItemKind,
  ids: string[],
): Promise<{ count: number }> {
  const res = await apiJson<{ ok: boolean; count: number }>(
    `/projects/${encodeURIComponent(targetProjectId)}/items`,
    {
      method: "POST",
      body: JSON.stringify({ kind, ids }),
    },
  );
  await refreshProjects(true);
  window.dispatchEvent(
    new CustomEvent("studio-project-items-changed", {
      detail: { kind, ids, targetProjectId },
    }),
  );
  return { count: res.count };
}

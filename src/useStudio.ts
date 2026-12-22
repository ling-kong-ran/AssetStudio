import { parseDraft, serializeDraft, warmDrafts } from "./draftTextures";
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  WorkspaceBus,
  DRAFT_KEY,
  generateId,
  isObject,
  nameOf,
  readActors,
  readAudioClips,
  readAudioCues,
  readCustomAssets,
  readItems,
  sceneTitle,
  skippedRowsText,
  type ActorPatch,
  type AudioPatch,
  type CommandResult,
  type Draft,
  type ItemPatch,
  type SkippedRow,
  type WorkspaceCommand,
} from "./commandBus";
import { apiJson, errorCode, errorPayload, post } from "./coreApi";
import { presetErrorText } from "./presets";
import { loadPresetDesign, loadPresetPreview, presetFields, withPresetDesigns } from "./vfxPresets";
import { t } from "./i18n";
import {
  getEffectiveProjectId,
  projectCompositionPrefix,
  projectDraftKey,
  useProjects,
} from "./projects";
import type {
  Composition,
  SavedSceneSummary,
  SceneActor,
  SceneAudioClip,
  SceneAudioCue,
  SceneItem,
} from "./types";

const SAVED = "asset-studio.v1.composition.";
function saveError() {
  return t("组合保存失败，草稿仍在当前场景。请检查本机存储空间后重试。");
}

function readCompositions(prefix: string) {
  const entries: Composition[] = [];
  let error: string | null = null;
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key?.startsWith(prefix)) continue;
      try {
        const raw = localStorage.getItem(key);
        if (!raw) continue;
        const obj: unknown = parseDraft(raw);
        if (!isObject(obj) || obj.version !== 1 || !nameOf(obj.name))
          throw Error("invalid composition");
        const skipped: SkippedRow[] = [];
        const customAssets = readCustomAssets(obj.customAssets, skipped);
        entries.push({
          id: key.slice(prefix.length),
          name: nameOf(obj.name),
          items: readItems(obj.items ?? [], customAssets, skipped),
          actors: readActors(obj.actors, skipped),
          audioClips: readAudioClips(obj.audioClips, skipped),
          audioCues: readAudioCues(obj.audioCues, skipped),
          customAssets,
          savedAt:
            typeof obj.savedAt === "number" && Number.isFinite(obj.savedAt)
              ? obj.savedAt
              : 0,
        });
        if (skipped.length) error = t("本机组合「{name}」不完整：{detail}", { name: nameOf(obj.name), detail: skippedRowsText(skipped) });
      } catch {
        error = t("部分本机组合无法读取，其他组合仍可使用。");
      }
    }
  } catch {
    error = t("无法访问本机存储，当前编辑仅保存在本次会话。");
  }
  entries.sort((a, b) => b.savedAt - a.savedAt);
  return { entries, error };
}

export interface UseStudioOptions {
  draftKey?: string;
  initialDraft?: Draft;
  syncBackendActors?: boolean;
}

export function useStudio(options?: UseStudioOptions) {
  const projectsSnap = useProjects();
  const effectiveProjectId =
    projectsSnap.selectedProjectId && projectsSnap.selectedProjectId !== "all"
      ? projectsSnap.selectedProjectId
      : (projectsSnap.activeProjectId || projectsSnap.defaultProjectId || getEffectiveProjectId());
  const baseDraftKey = options?.draftKey || DRAFT_KEY;
  const draftKey = projectDraftKey(baseDraftKey, effectiveProjectId);
  const compPrefix = projectCompositionPrefix(effectiveProjectId);
  const syncBackendActors = options?.syncBackendActors !== false;
  const initialDraftRef = useRef(options?.initialDraft);
  const bus = useMemo(() => {
    try {
      return new WorkspaceBus(window.localStorage, {
        draftKey,
        initialDraft: initialDraftRef.current,
      });
    } catch {
      return new WorkspaceBus(null, {
        draftKey,
        initialDraft: initialDraftRef.current,
      });
    }
  }, [draftKey]);
  const state = useSyncExternalStore(
    bus.subscribe,
    bus.getSnapshot,
    bus.getSnapshot,
  );
  const [compositions, setCompositions] = useState<Composition[]>(() => readCompositions(compPrefix).entries);
  const [libraryError, setLibraryError] = useState<string | null>(() => readCompositions(compPrefix).error);
  const [savedScenes, setSavedScenes] = useState<SavedSceneSummary[]>([]);

  useEffect(() => {
    const next = readCompositions(compPrefix);
    setCompositions(next.entries);
    setLibraryError(next.error);
  }, [compPrefix]);

  const refreshSavedScenes = useCallback(async () => {
    try {
      const res = await apiJson<{ scenes: SavedSceneSummary[] }>("/scenes");
      setSavedScenes(res.scenes ?? []);
      setLibraryError((cur) => (cur === saveError() ? cur : null));
    } catch (err) {
      setLibraryError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    let alive = true;
    void (async () => {
      try {
        const [scenesRes, assetsRes] = await Promise.all([
          apiJson<{ scenes: SavedSceneSummary[] }>("/scenes"),
          apiJson<{ assets: Array<{ id: string }> }>("/assets"),
        ]);
        if (!alive) return;
        const scenes = scenesRes.scenes ?? [];
        setSavedScenes(scenes);
        const validIds = new Set((assetsRes.assets ?? []).map((a) => a.id));
        const cur = bus.readWorkspace();
        const hasMissingActor = syncBackendActors && (cur.actors ?? []).some((ac) => ac.assetId && !validIds.has(ac.assetId));
        if (hasMissingActor) {
          const matched = scenes.find((sc) => sc.name === cur.name);
          if (matched) {
            const detail = await apiJson<{
              ok: boolean;
              scene: SavedSceneSummary & { scene: Composition };
            }>(`/scenes/${encodeURIComponent(matched.id)}`);
            const payload = detail.scene?.scene;
            if (alive && payload) {
              bus.dispatchCommand({
                type: "scene.load",
                name: detail.scene.name,
                scene: {
                  name: detail.scene.name,
                  items: payload.items ?? [],
                  actors: payload.actors ?? [],
                  audioClips: payload.audioClips ?? [],
                  audioCues: payload.audioCues ?? [],
                  customAssets: payload.customAssets ?? [],
                  selectedId: payload.items?.[0]?.id ?? null,
                },
              });
            }
          }
        }
      } catch (err) {
        if (alive) setLibraryError(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => {
      alive = false;
    };
  }, [bus]);

  useEffect(() => {
    void refreshSavedScenes();
  }, [projectsSnap.revision, projectsSnap.selectedProjectId, refreshSavedScenes]);

  useEffect(() => {
    function onRetryVfx(event: Event) {
      const detail = (event as CustomEvent<{ itemId?: string; assetId?: string }>).detail;
      const itemId = detail?.itemId;
      const assetId = detail?.assetId;
      if (!itemId || !assetId) return;
      void loadPresetDesign(assetId)
        .then(({ graph }) => {
          bus.dispatchCommand({ type: "item.update", id: itemId, patch: { vfx: graph, unavailable: null } });
        })
        .catch((err) => {
          const msg = presetErrorText(err);
          setLibraryError(msg);
          bus.dispatchCommand({
            type: "item.update",
            id: itemId,
            patch: {
              unavailable: {
                ...(errorPayload(err) ?? {}),
                code: errorCode(err) ?? "UNAVAILABLE",
                detail: msg,
                assetId,
              },
            },
          });
        });
    }
    window.addEventListener("studio-retry-vfx-item", onRetryVfx);
    return () => window.removeEventListener("studio-retry-vfx-item", onRetryVfx);
  }, [bus]);

  useEffect(() => {
    let live = true;
    async function onStorage(event: StorageEvent) {
      const isDraft = !event.key || event.key === draftKey;
      const isComposition = !event.key || event.key.startsWith(compPrefix);
      if (!isDraft && !isComposition) return;
      if (event.newValue?.includes("draft-texture:")) await warmDrafts(event.newValue);
      if (!live) return;
      if (isDraft) bus.syncStorage();
      if (isComposition) {
        const next = readCompositions(compPrefix);
        setCompositions(next.entries);
        setLibraryError(next.error);
      }
    }
    window.addEventListener("storage", onStorage);
    return () => { live = false; window.removeEventListener("storage", onStorage); };
  }, [bus, draftKey, compPrefix]);

  const actions = useMemo(() => {
    function execute(command: WorkspaceCommand): CommandResult {
      const settled = bus.commitEdit();
      return settled.ok ? bus.dispatchCommand(command) : settled;
    }
    return {
      select: (id: string | null) => execute({ type: "item.select", id }),
      add: (
        assetId: string,
        x = 0,
        z = 0,
        anchor?: SceneItem["anchor"],
        extra?: { vfx?: SceneItem["vfx"] },
      ) => {
        const result = execute({
          type: "item.add",
          assetId,
          x,
          z,
          anchor,
          ...(extra?.vfx ? { vfx: extra.vfx } : {}),
        });
        return result.ok &&
          isObject(result.data) &&
          typeof result.data.id === "string"
          ? result.data.id
          : null;
      },
      /** Places a cloud VFX preset: its design is fetched through the preset store (throws with its codes, see
       * presetErrorText) and the placed effect carries it as the user's own scene data. */
      addPreset: async (assetId: string, x = 0, z = 0, anchor?: SceneItem["anchor"]) => {
        const { preset, graph, previewOnly } = await loadPresetPreview(assetId);
        const result = execute({
          type: "item.add",
          assetId: preset.assetId,
          x,
          z,
          anchor,
          vfx: graph,
          preset: presetFields(preset),
          originPreset: previewOnly || (preset.tier && preset.tier !== "free") ? preset.assetId : undefined,
          previewOnly: Boolean(previewOnly),
        });
        return result.ok &&
          isObject(result.data) &&
          typeof result.data.id === "string"
          ? result.data.id
          : null;
      },
      update: (id: string, patch: ItemPatch) =>
        execute({ type: "item.update", id, patch }),
      remove: (id: string) => execute({ type: "item.remove", id }),
      duplicate: (id: string) => execute({ type: "item.duplicate", id }),
      addActor: (actor: Partial<SceneActor> & { assetId: string }) => {
        const result = execute({ type: "actor.add", actor });
        return result.ok &&
          isObject(result.data) &&
          typeof result.data.id === "string"
          ? result.data.id
          : null;
      },
      updateActor: (id: string, patch: ActorPatch) =>
        execute({ type: "actor.update", id, patch }),
      removeActor: (id: string) => execute({ type: "actor.remove", id }),
      addAudio: (audio: Partial<SceneAudioClip> & { audioId: string; url: string }) => {
        const result = execute({ type: "audio.add", audio });
        return result.ok &&
          isObject(result.data) &&
          typeof result.data.id === "string"
          ? result.data.id
          : null;
      },
      updateAudio: (id: string, patch: AudioPatch) =>
        execute({ type: "audio.update", id, patch }),
      removeAudio: (id: string) => execute({ type: "audio.remove", id }),
      mergeAudioCues: (cues: Partial<SceneAudioCue>[]) =>
        execute({ type: "audioCue.merge", cues }),
      removeAudioCue: (id: string) => execute({ type: "audioCue.remove", id }),
      clearAudioCues: () => execute({ type: "audioCue.clear" }),
      fillAudioCue: (id: string, audio: Partial<SceneAudioClip> & { audioId: string; url: string }) => {
        const result = execute({ type: "audioCue.fill", id, audio });
        return result.ok &&
          isObject(result.data) &&
          typeof result.data.id === "string"
          ? result.data.id
          : null;
      },
      applyFoleyPlan: (plan: {
        clips: Array<Partial<SceneAudioClip> & { audioId: string; url: string }>;
        filledKeys?: Array<{ startFrame: number; soundClass?: string; material?: string }>;
        openCues?: Partial<SceneAudioCue>[];
      }) => execute({ type: "audioCue.applyPlan", ...plan }),
      undo: () => execute({ type: "history.undo" }),
      redo: () => execute({ type: "history.redo" }),
      newScene: () => execute({ type: "scene.new" }),
      checkoutRevision: (revisionId: string) =>
        execute({ type: "history.checkout", revisionId }),
      replayRevisions: (revisionIds: string[]) =>
        execute({ type: "history.replay", revisionIds }),
      branch: (name: string) => execute({ type: "history.branch", name }),
      beginEdit: bus.beginEdit,
      updatePreview: bus.updatePreview,
      commitEdit: bus.commitEdit,
      cancelEdit: bus.cancelEdit,
      dispatchCommand: bus.dispatchCommand,
      readWorkspace: bus.readWorkspace,
      /** The rows the scene that was just opened had to leave out, before the next render brings them in the state. */
      readSkippedRows: () => bus.getSnapshot().skippedRows,
    };
  }, [bus]);

  function saveComposition(input: string): string | null {
    const name = nameOf(input);
    if (!name || !bus.commitEdit().ok) return null;
    const scene = bus.readWorkspace(),
      used = new Set(scene.items.map((i) => i.assetId));
    const saved: Composition = {
      id: generateId(),
      name,
      items: scene.items.map((item) => {
        if (!item.originPreset && !item.previewOnly) return item;
        const { vfx: _vfx, ...rest } = item;
        return {
          ...rest,
          unavailable: item.unavailable ?? {
            code: "ONLINE_REQUIRED",
            detail: t("付费内容需要联网使用"),
            assetId: item.originPreset,
          },
        };
      }),
      actors: scene.actors ?? [],
      audioClips: scene.audioClips ?? [],
      audioCues: scene.audioCues ?? [],
      savedAt: Date.now(),
      customAssets: scene.customAssets?.filter((a) => used.has(a.id)) ?? [],
    };
    try {
      localStorage.setItem(compPrefix + saved.id, serializeDraft({ version: 1, ...saved }));
    } catch {
      setLibraryError(saveError());
      return null;
    }
    setLibraryError((e) => (e === saveError() ? null : e));
    setCompositions((entries) => [saved, ...entries]);
    bus.dispatchCommand({ type: "scene.rename", name });
    // Mirror to standalone backend SQLite scene library asynchronously with matching id
    void apiJson(
      "/scenes",
      post({
        id: saved.id,
        name,
        scene: {
          name,
          items: saved.items,
          actors: saved.actors,
          audioClips: saved.audioClips,
          audioCues: saved.audioCues,
          customAssets: saved.customAssets,
        },
      }),
    )
      .then(() => refreshSavedScenes())
      .catch((err) => {
        setLibraryError(err instanceof Error ? err.message : String(err));
      });
    return saved.id;
  }

  function loadComposition(id: string) {
    const saved = compositions.find((c) => c.id === id);
    if (!saved || !bus.commitEdit().ok) return;
    const result = bus.dispatchCommand({
      type: "scene.restore",
      draft: {
        name: saved.name,
        items: saved.items,
        actors: saved.actors ?? [],
        audioClips: saved.audioClips ?? [],
        audioCues: saved.audioCues ?? [],
        customAssets: saved.customAssets,
        selectedId: saved.items[0]?.id ?? null,
      },
    });
    if (!result.ok) setLibraryError(result.error ?? t("组合载入失败。"));
  }

  /** Opens a saved scene: the rows that had to be left out, or null when it did not open (storageError says why). */
  async function loadSavedScene(id: string): Promise<readonly SkippedRow[] | null> {
    if (!bus.commitEdit().ok) return null;
    try {
      const res = await apiJson<{
        ok: boolean;
        scene: SavedSceneSummary & { scene: Composition };
      }>(`/scenes/${encodeURIComponent(id)}`);
      const payload = res.scene?.scene;
      if (!payload) {
        setLibraryError(t("无法从本地场景库载入该场景。"));
        return null;
      }
      // A scene an agent saved can hold a paid effect as a reference only: its design is fetched with this session.
      const command = await withPresetDesigns({
        type: "scene.load",
        name: res.scene.name,
        scene: {
          name: res.scene.name,
          items: payload.items ?? [],
          actors: payload.actors ?? [],
          audioClips: payload.audioClips ?? [],
          audioCues: payload.audioCues ?? [],
          customAssets: payload.customAssets ?? [],
          selectedId: payload.items?.[0]?.id ?? null,
        },
      });
      const result = bus.dispatchCommand(command);
      if (!result.ok) {
        setLibraryError(result.error ?? t("场景载入失败。"));
        return null;
      }
      return bus.getSnapshot().skippedRows;
    } catch (err) {
      setLibraryError(err instanceof Error ? err.message : t("无法从本地场景库载入该场景。"));
      return null;
    }
  }

  async function deleteSavedScene(id: string): Promise<void> {
    try {
      await apiJson(`/scenes/${encodeURIComponent(id)}/delete`, post({}));
      await refreshSavedScenes();
    } catch {
      setLibraryError(t("未能删除该已保存场景。"));
    }
  }

  function deleteComposition(id: string) {
    try {
      localStorage.removeItem(compPrefix + id);
    } catch {
      setLibraryError(t("本机存储未能删除这份组合。"));
      return;
    }
    setCompositions((entries) => entries.filter((e) => e.id !== id));
    void deleteSavedScene(id);
  }

  return {
    ...state,
    ...actions,
    /** The scene name to show, export or send: a default name in the interface language. */
    sceneTitle: sceneTitle({ name: state.sceneName, defaultName: state.sceneDefaultName }),
    compositions,
    savedScenes,
    refreshSavedScenes,
    saveComposition,
    loadComposition,
    loadSavedScene,
    deleteSavedScene,
    deleteComposition,
    storageError: libraryError ?? state.storageError,
  };
}

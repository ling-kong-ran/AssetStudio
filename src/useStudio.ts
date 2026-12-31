import { warmDrafts } from "./draftTextures";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  WorkspaceBus,
  DRAFT_KEY,
  isObject,
  nameOf,
  sceneTitle,
  stripPaidItem,
  type ActorPatch,
  type AudioPatch,
  type CommandResult,
  type CuePatch,
  type Draft,
  type ItemPatch,
  type ScenePatch,
  type SkippedRow,
  type WorkspaceCommand,
} from "./commandBus";
import { apiJson, errorCode, errorPayload, post } from "./coreApi";
import { presetErrorText } from "./presets";
import { loadSceneFormat } from "./scene/format";
import { initialPlayback } from "./motion/playback";
import { convertScene, importCompositions } from "./scene/oldScenes";
import { loadPresetDesign, loadPresetPreview, presetFields, withPresetDesigns, type LoadedPreset } from "./vfxPresets";
import { t } from "./i18n";
import {
  getEffectiveProjectId,
  projectCompositionPrefix,
  projectDraftKey,
  useProjects,
} from "./projects";
import type {
  SavedSceneSummary,
  Scene,
  SceneActor,
  SceneAudioClip,
  SceneAudioCue,
  SceneItem,
  Shot,
} from "./types";

type StoredScene = SavedSceneSummary & { scene: Scene; notes: string[] };
const why = (error: unknown) => (error instanceof Error ? error.message : String(error));

export interface UseStudioOptions {
  draftKey?: string;
  initialDraft?: Draft;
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
  const active = useRef<WorkspaceBus | null>(null);
  useLayoutEffect(() => {
    active.current = bus;
    return () => { active.current = null; };
  }, [bus]);
  const state = useSyncExternalStore(
    bus.subscribe,
    bus.getSnapshot,
    bus.getSnapshot,
  );
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [savedScenes, setSavedScenes] = useState<SavedSceneSummary[]>([]);

  const refreshSavedScenes = useCallback(async () => {
    try {
      setSavedScenes((await apiJson<{ scenes: SavedSceneSummary[] }>("/scenes")).scenes);
    } catch (err) {
      setLibraryError(why(err));
    }
  }, []);

  // The workspace checks what goes into a scene with the tables of the daemon.
  useEffect(() => {
    loadSceneFormat().catch((err) => setLibraryError(why(err)));
  }, []);

  useEffect(() => {
    const older = bus.olderDraft();
    if (!older) return;
    convertScene(older).then(
      ({ scene, notes }) => {
        bus.adopt(scene);
        if (notes.length) setLibraryError(notes.join(" "));
      },
      (err: Error & { status?: number }) => {
        // Only a scene the daemon has read and refused is given up; without an answer it is tried again next time.
        const refused = err.status === 422;
        if (refused) bus.setAside();
        setLibraryError(
          refused
            ? t("上次的草稿读不出来，已经原样留在浏览器里，现在从空场景开始：{reason}", { reason: why(err) })
            : t("上次的草稿要先转换成现在的格式，这次没有成功，重新打开时再试：{reason}", { reason: why(err) }),
        );
      },
    ).catch((err) => setLibraryError(why(err)));
  }, [bus]);

  useEffect(() => {
    if (!projectsSnap.loaded) return;
    let live = true;
    importCompositions(compPrefix).then(
      (said) => {
        if (!live) return;
        if (said.length) setLibraryError(said.join("\n"));
        void refreshSavedScenes();
      },
      (err) => live && setLibraryError(why(err)),
    );
    return () => {
      live = false;
    };
  }, [compPrefix, projectsSnap.loaded, refreshSavedScenes]);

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
      if (event.key && event.key !== draftKey) return;
      if (event.newValue) await warmDrafts(event.newValue);
      if (live) bus.syncStorage();
    }
    window.addEventListener("storage", onStorage);
    return () => { live = false; window.removeEventListener("storage", onStorage); };
  }, [bus, draftKey]);

  const actions = useMemo(() => {
    function execute(command: WorkspaceCommand): CommandResult {
      const settled = bus.commitEdit();
      return settled.ok ? bus.dispatchCommand(command) : settled;
    }
    function presetItem({ preset, graph, previewOnly }: LoadedPreset) {
      return {
        assetId: preset.assetId,
        vfx: graph,
        preset: presetFields(preset),
        originPreset: previewOnly || preset.tier === "paid" ? preset.assetId : undefined,
        previewOnly: Boolean(previewOnly),
      };
    }
    function placePreset(source: LoadedPreset, x: number, z: number, anchor?: SceneItem["anchor"], y = 0) {
      const result = execute({ type: "item.add", ...presetItem(source), x, y, z, anchor });
      return result.ok &&
        isObject(result.data) &&
        typeof result.data.id === "string"
        ? result.data.id
        : null;
    }
    return {
      select: (id: string | null) => execute({ type: "item.select", id }),
      add: (
        assetId: string,
        x = 0,
        z = 0,
        anchor?: SceneItem["anchor"],
        extra?: { id?: string; vfx?: SceneItem["vfx"]; y?: number },
      ) => {
        const result = execute({
          type: "item.add",
          assetId,
          x,
          z,
          anchor,
          ...extra,
        });
        return result.ok &&
          isObject(result.data) &&
          typeof result.data.id === "string"
          ? result.data.id
          : null;
      },
      /** Places a cloud VFX preset: its design is fetched through the preset store (throws with its codes, see
       * presetErrorText) and the placed effect carries it as the user's own scene data. */
      placePreset,
      previewAsset: (assetId: string, source?: LoadedPreset) => {
        const result = execute({ type: "item.preview", ...(source ? presetItem(source) : { assetId }) });
        if (!result.ok || !isObject(result.data) || typeof result.data.id !== "string")
          throw new Error(result.error || t("无法读取这个特效的源文件"));
        const snapshot = bus.getSnapshot();
        const { id } = result.data;
        const item = snapshot.items.find((row) => row.id === id);
        if (!item?.vfx || !item.color) throw new Error(t("无法读取这个特效的源文件"));
        return { id, graph: item.vfx, color: item.color, hasOthers: snapshot.items.length > 1 };
      },
      addPreset: async (assetId: string, x = 0, z = 0, anchor?: SceneItem["anchor"], y = 0) =>
        placePreset(await loadPresetPreview(assetId), x, z, anchor, y),
      update: (id: string, patch: ItemPatch) =>
        execute({ type: "item.update", id, patch }),
      remove: (id: string) => execute({ type: "item.remove", id }),
      duplicate: (id: string) => execute({ type: "item.duplicate", id }),
      addActor: async (actor: Partial<SceneActor> & Pick<SceneActor, "assetId" | "name">, onError?: (message: string) => void) => {
        try {
          // Existing scene rows and copies already have an explicit setting.
          if (actor.loop === undefined) {
            const project = getEffectiveProjectId(), { documentId } = bus.getSnapshot();
            const { loop, hasMesh } = await initialPlayback(actor.assetId, actor.clipIndex);
            if (active.current !== bus || project !== getEffectiveProjectId() || bus.getSnapshot().documentId !== documentId) {
              throw new Error(t("场景或项目已切换，未添加角色。素材仍在库中，请在目标场景重新添加。"));
            }
            if (!hasMesh) throw new Error(t("该动作资产不含角色网格，请先在动作工坊重定向绑定角色"));
            actor = { ...actor, loop };
          }
          const result = execute({ type: "actor.add", actor });
          if (!result.ok || !isObject(result.data) || typeof result.data.id !== "string") {
            throw new Error(result.error ?? t("场景载入失败。"));
          }
          return result.data.id;
        } catch (err) {
          (onError ?? setLibraryError)(why(err));
          return null;
        }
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
      muteAudio: (clips: SceneAudioClip[], muted: boolean) => execute({ type: "audio.mute", ids: clips.map((clip) => clip.id), muted }),
      removeAudio: (id: string) => execute({ type: "audio.remove", id }),
      mergeAudioCues: (cues: Partial<SceneAudioCue>[]) =>
        execute({ type: "audioCue.merge", cues }),
      attachAudio: (id: string, row: string) => execute({ type: "audio.attach", id, row }),
      updateAudioCue: (id: string, patch: CuePatch) => execute({ type: "audioCue.update", id, patch }),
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
      updateScene: (patch: ScenePatch) => execute({ type: "scene.update", patch }),
      setShots: (shots: Shot[]) => execute({ type: "shots.set", shots }),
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

  /** Writes the scene back to where it was opened from; a new one, or one that is saved `asNew`, becomes a scene of its
   * own. Says whether it is stored; storageError says why it is not. */
  async function saveScene(input: string, { asNew = false } = {}): Promise<boolean> {
    const name = nameOf(input);
    if (!name || !bus.commitEdit().ok) return false;
    const { scene, stored, currentRevision } = bus.readWorkspace(), used = new Set(scene.items.map((i) => i.assetId));
    try {
      const { scene: saved } = await apiJson<{ scene: StoredScene }>("/scenes", post({
        name,
        scene: { ...scene, name, customAssets: scene.customAssets?.filter((a) => used.has(a.id)) },
        ...(stored && !asNew ? stored : {}),
      }));
      const noted = bus.dispatchCommand({ type: "scene.saved", id: saved.id, revision: saved.revision, name, of: currentRevision });
      setLibraryError(noted.ok ? null : (noted.error ?? null));
      void refreshSavedScenes();
      return true;
    } catch (err) {
      setLibraryError(why(err));
      return false;
    }
  }

  /** Opens a scene in the present format. A paid effect may be there as a reference only: its design is fetched with this session. */
  async function openScene(name: string, scene: Scene, stored?: { id: string; revision: number }): Promise<readonly SkippedRow[] | null> {
    const result = bus.dispatchCommand(await withPresetDesigns({ type: "scene.load", name, scene: { ...scene, selectedId: scene.items[0]?.id ?? null }, ...stored }));
    if (!result.ok) {
      setLibraryError(result.error ?? t("场景载入失败。"));
      return null;
    }
    return bus.getSnapshot().skippedRows;
  }

  /** Opens a saved scene: the rows that had to be left out, or null when it did not open (storageError says why). */
  async function loadSavedScene(id: string): Promise<readonly SkippedRow[] | null> {
    if (!bus.commitEdit().ok) return null;
    try {
      const { scene: saved } = await apiJson<{ scene: StoredScene }>(`/scenes/${encodeURIComponent(id)}`);
      const skipped = await openScene(saved.name, saved.scene, { id: saved.id, revision: saved.revision });
      if (skipped) setLibraryError(saved.notes.length ? saved.notes.join(" ") : null);
      return skipped;
    } catch (err) {
      setLibraryError(why(err));
      return null;
    }
  }

  async function openExampleScene(assetId: string) {
    if (!bus.commitEdit().ok) return null;
    try {
      const made = await apiJson<{ id: string }>(`/scenes/examples/${encodeURIComponent(assetId)}`, post({}));
      await refreshSavedScenes();
      return await loadSavedScene(made.id);
    } catch (err) {
      setLibraryError(why(err));
      return null;
    }
  }

  /** The scene as a file: without the designs that belong to an account. */
  function sceneFile(): Scene {
    const { scene } = bus.readWorkspace();
    return { ...scene, items: scene.items.map(stripPaidItem) };
  }

  /** Opens a scene file, of any version, as a new scene. */
  async function openSceneFile(file: File): Promise<readonly SkippedRow[] | null> {
    if (!bus.commitEdit().ok) return null;
    let raw: unknown;
    try {
      raw = JSON.parse(await file.text());
    } catch {
      setLibraryError(t("场景 JSON 文件格式无效"));
      return null;
    }
    const name = (isObject(raw) && nameOf(raw.name)) || file.name.replace(/(\.scene)?\.json$/i, "");
    try {
      const { scene, notes } = await convertScene(isObject(raw) ? { ...raw, name } : raw);
      const skipped = await openScene(name, scene);
      if (skipped) setLibraryError(notes.length ? notes.join(" ") : null);
      return skipped;
    } catch (err) {
      setLibraryError(why(err));
      return null;
    }
  }

  async function deleteSavedScene(id: string): Promise<void> {
    try {
      await apiJson(`/scenes/${encodeURIComponent(id)}/delete`, post({}));
      bus.dispatchCommand({ type: "scene.forget", id });
    } catch (err) {
      setLibraryError(why(err));
    }
    await refreshSavedScenes();
  }

  return {
    ...state,
    ...actions,
    /** The scene name to show, export or send: a default name in the interface language. */
    sceneTitle: sceneTitle({ name: state.sceneName, defaultName: state.sceneDefaultName }),
    savedScenes,
    refreshSavedScenes,
    saveScene,
    loadSavedScene,
    openExampleScene,
    openSceneFile,
    sceneFile,
    deleteSavedScene,
    storageError: libraryError ?? state.storageError,
  };
}

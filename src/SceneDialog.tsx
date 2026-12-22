import { useEffect, useRef, useState } from "react";
import { skippedRowsText } from "./commandBus";
import { Download, FolderOpen, Layers, Trash2, Upload, X } from "lucide-react";
import { openContextMenu } from "./ContextMenu";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "./projects";
import { buildMoveToProjectEntry } from "./projectMenu";
import type { SavedSceneSummary } from "./types";
import type { useStudio } from "./useStudio";
import { useT } from "./i18n";

type Composition = {
  id: string;
  name: string;
  items: unknown[];
  actors?: unknown[];
  audioClips?: unknown[];
};

interface Props {
  mode: "save" | "library";
  name: string;
  compositions: Composition[];
  savedScenes?: SavedSceneSummary[];
  onSave: (name: string) => boolean;
  onLoad: (id: string) => void;
  onLoadSavedScene?: (id: string) => void;
  onDelete: (id: string) => void;
  onDeleteSavedScene?: (id: string) => void;
  onExportSceneFile?: () => void;
  onImportSceneFile?: (file: File) => void;
  onNew: () => void;
  close: () => void;
}

export default function SceneDialog({
  mode,
  name,
  compositions,
  savedScenes = [],
  onSave,
  onLoad,
  onLoadSavedScene,
  onDelete,
  onDeleteSavedScene,
  onExportSceneFile,
  onImportSceneFile,
  onNew,
  close,
}: Props) {
  const t = useT();
  const projectsSnap = useProjects();
  const showProjectName = projectsSnap.selectedProjectId === ALL_PROJECTS_ID;
  const ref = useRef<HTMLDialogElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [value, setValue] = useState(name);
  const [saveFailed, setSaveFailed] = useState(false);
  const [deleting, setDeleting] = useState<string | null>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);
  return (
    <dialog
      className="scene-dialog"
      ref={ref}
      aria-labelledby="dialog-title"
      onCancel={close}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          const b = e.currentTarget.getBoundingClientRect();
          if (
            e.clientX < b.left ||
            e.clientX > b.right ||
            e.clientY < b.top ||
            e.clientY > b.bottom
          )
            close();
        }
      }}
    >
      <header>
        <h2 id="dialog-title">
          {mode === "save" ? t("保存场景 / 组合") : t("场景与组合库")}
        </h2>
        <button aria-label={t("关闭对话框")} onClick={close}>
          <X size={18} />
        </button>
      </header>
      {mode === "save" ? (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (value.trim()) setSaveFailed(!onSave(value.trim()));
          }}
        >
          <label htmlFor="combo-name">{t("组合名称")}</label>
          <input
            id="combo-name"
            autoFocus
            required
            maxLength={80}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onFocus={(e) => e.currentTarget.select()}
          />
          <p className="scene-dialog-hint">
            {t("将当前场景内的 3D 模型、骨骼动作、技能特效、骨骼挂点、AI 贴图与音效完整保存为独立场景。")}
          </p>
          {saveFailed && (
            <p role="alert">{t("组合写入失败。请检查本机存储空间后重试。")}</p>
          )}
          <footer>
            {onExportSceneFile && (
              <button
                type="button"
                className="scene-io-btn"
                title={t("导出为独立的 {file} 场景文件", { file: ".scene.json" })}
                onClick={onExportSceneFile}
              >
                <Download size={13} /> {t("导出文件")}
              </button>
            )}
            <button type="button" onClick={close}>
              {t("取消")}
            </button>
            <button disabled={!value.trim()} className="primary">
              {t("保存组合")}
            </button>
          </footer>
        </form>
      ) : (
        <>
          {(() => {
            const localIds = new Set(compositions.map((c) => c.id));
            const localNames = new Set(compositions.map((c) => c.name));
            const remoteOnly = savedScenes.filter(
              (sc) => !localIds.has(sc.id) && !localNames.has(sc.name),
            );
            return remoteOnly.length > 0 && onLoadSavedScene ? (
              <div className="scene-dialog-group">
                <div className="scene-dialog-subhead">
                  <Layers size={13} /> {t("独立保存的完整场景（含模型 / 动作 / 特效 / 音效）")}
                </div>
                <ul>
                  {remoteOnly.map((sc) => (
                    <li
                      key={sc.id}
                      onContextMenu={(e) => {
                        const moveEntry = buildMoveToProjectEntry("scene", [sc.id], sc.projectId);
                        openContextMenu(e, [
                          { type: "header", label: sc.name },
                          { label: t("打开场景"), icon: <FolderOpen size={13} />, onClick: () => onLoadSavedScene(sc.id) },
                          ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
                          ...(onDeleteSavedScene
                            ? [
                                { type: "divider" as const },
                                { label: t("删除独立场景"), icon: <Trash2 size={13} />, danger: true, onClick: () => onDeleteSavedScene(sc.id) },
                              ]
                            : []),
                        ]);
                      }}
                    >
                      <button
                        className="combo-open"
                        onClick={() => onLoadSavedScene(sc.id)}
                      >
                        <FolderOpen size={17} />
                        <span>{sc.name}</span>
                        {showProjectName && sc.projectId && (
                          <span className="proj-row-badge" title={projectNameById(sc.projectId)}>
                            {projectNameById(sc.projectId)}
                          </span>
                        )}
                        <small>
                          {[t("{n} 模型", { n: sc.actorCount }), t("{n} 特效", { n: sc.vfxCount }), t("{n} 音效", { n: sc.audioCount })].join(" · ")}
                        </small>
                      </button>
                      {onDeleteSavedScene && (
                        <button
                          aria-label={t("删除场景 {name}", { name: sc.name })}
                          title={t("删除独立场景")}
                          onClick={() => onDeleteSavedScene(sc.id)}
                        >
                          <Trash2 size={15} />
                        </button>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null;
          })()}
          {compositions.length > 0 && (
            <div className="scene-dialog-group">
              {savedScenes.length > 0 && (
                <div className="scene-dialog-subhead">{t("本机浏览器快速组合")}</div>
              )}
              <ul>
                {compositions.map((c) => (
                  <li key={c.id}>
                    <button className="combo-open" onClick={() => onLoad(c.id)}>
                      <FolderOpen size={17} />
                      <span>{c.name}</span>
                      <small>
                        {(c.actors?.length ?? 0) > 0
                          ? [
                              t("{n} 模型", { n: c.actors!.length }),
                              t("{n} 特效", { n: c.items.length }),
                              ...((c.audioClips?.length ?? 0) > 0 ? [t("{n} 音效", { n: c.audioClips!.length })] : []),
                            ].join(" · ")
                          : t("{n} 个实例", { n: c.items.length })}
                      </small>
                    </button>
                    <button
                      aria-label={t("删除组合 {name}", { name: c.name })}
                      title={t("删除组合")}
                      onClick={() => setDeleting(c.id)}
                    >
                      <Trash2 size={15} />
                    </button>
                    {deleting === c.id && (
                      <div className="delete-prompt">
                        {t("删除此组合？")}
                        <button
                          onClick={() => {
                            onDelete(c.id);
                            setDeleting(null);
                          }}
                        >
                          {t("删除")}
                        </button>
                        <button onClick={() => setDeleting(null)}>{t("保留")}</button>
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {!compositions.length && !savedScenes.length && (
            <p>{t("还没有已保存的组合。可以在当前场景试放效果，再保存组合。")}</p>
          )}
          <footer>
            {onImportSceneFile && (
              <>
                <input
                  ref={fileRef}
                  type="file"
                  accept=".json,.scene.json"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = "";
                    if (f) onImportSceneFile(f);
                  }}
                />
                <button
                  type="button"
                  className="scene-io-btn"
                  onClick={() => fileRef.current?.click()}
                >
                  <Upload size={13} /> {t("导入场景文件")}
                </button>
              </>
            )}
            <button onClick={close}>{t("返回场景")}</button>
            <button className="primary" onClick={onNew}>
              {t("新建空场景")}
            </button>
          </footer>
        </>
      )}
    </dialog>
  );
}

/** SceneDialog wired to a studio: save, scene list, scene files. Shared by every place that opens the
    scene document dialogs (the director's stage header today; App's bar can use it too). */
export function SceneDocumentDialog({
  studio,
  mode,
  close,
  notify,
  reportError,
  onSceneChanged,
}: {
  studio: ReturnType<typeof useStudio>;
  mode: "save" | "library";
  close: () => void;
  notify?: (message: string) => void;
  reportError?: (message: string) => void;
  /** Called after another scene replaced the current one (load, new, import). */
  onSceneChanged?: () => void;
}) {
  const t = useT();
  const changeScene = (action: () => void) => {
    action();
    close();
    onSceneChanged?.();
  };
  return (
    <SceneDialog
      mode={mode}
      name={studio.sceneTitle}
      compositions={studio.compositions}
      savedScenes={studio.savedScenes}
      close={close}
      onSave={(name) => {
        const id = studio.saveComposition(name);
        if (id) {
          close();
          notify?.(t("完整场景已保存"));
        }
        return Boolean(id);
      }}
      onDelete={studio.deleteComposition}
      onDeleteSavedScene={(id) => void studio.deleteSavedScene(id)}
      onLoadSavedScene={(id) => {
        void studio.loadSavedScene(id).then((skipped) => {
          if (!skipped) return;
          close();
          onSceneChanged?.();
          if (skipped.length) reportError?.(skippedRowsText(skipped));
          else notify?.(t("已载入完整场景"));
        });
      }}
      onExportSceneFile={() => {
        const ws = studio.readWorkspace();
        const payload = {
          version: 1,
          name: ws.name,
          ...(ws.defaultName ? { defaultName: ws.defaultName } : {}),
          actors: ws.actors ?? [],
          items: ws.items,
          audioClips: ws.audioClips ?? [],
          audioCues: ws.audioCues ?? [],
          customAssets: ws.customAssets ?? [],
          exportedAt: new Date().toISOString(),
        };
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${studio.sceneTitle.replace(/[\\/:*?"<>|]/g, "_") || "scene"}.scene.json`;
        a.click();
        URL.revokeObjectURL(url);
        notify?.(t("已导出独立场景文件 (.scene.json)"));
      }}
      onImportSceneFile={(file) => {
        void file.text().then((raw) => {
          try {
            const parsed = JSON.parse(raw);
            const res = studio.dispatchCommand({
              type: "scene.load",
              name: parsed.name || file.name.replace(/\.scene\.json$|\.json$/i, ""),
              scene: parsed,
            });
            if (res.ok) {
              close();
              onSceneChanged?.();
              const skipped = studio.readSkippedRows();
              if (skipped.length) reportError?.(skippedRowsText(skipped));
              else notify?.(t("已导入独立场景文件"));
            } else {
              reportError?.(res.error || t("导入场景失败"));
            }
          } catch {
            reportError?.(t("场景 JSON 文件格式无效"));
          }
        });
      }}
      onNew={() => changeScene(studio.newScene)}
      onLoad={(id) => changeScene(() => studio.loadComposition(id))}
    />
  );
}

import { useEffect, useRef, useState } from "react";
import { presetName, presetDescription, usePresetList, type PresetEntry } from "./presets";
import { skippedRowsText } from "./commandBus";
import { Download, FolderOpen, Trash2, Upload, X } from "lucide-react";
import { openContextMenu } from "./ContextMenu";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "./projects";
import { buildMoveToProjectEntry } from "./projectMenu";
import type { SavedSceneSummary } from "./types";
import type { useStudio } from "./useStudio";
import { useT } from "./i18n";

export type SceneDialogMode = "save" | "saveAs" | "library";

/** Saving under a name, the saved scenes, and scene files. Shared by the effect workshop and the director. */
export function SceneDocumentDialog({
  studio,
  mode,
  close,
  notify,
  reportError,
  onSceneChanged,
}: {
  studio: ReturnType<typeof useStudio>;
  mode: SceneDialogMode;
  close: () => void;
  notify?: (message: string) => void;
  reportError?: (message: string) => void;
  /** Called after another scene replaced the current one (load, new, import). */
  onSceneChanged?: () => void;
}) {
  const t = useT();
  const examples = usePresetList<PresetEntry & { assetId: string; description: string }>("/production/presets?family=scene&bundledOnly=1");
  const showProjectName = useProjects().selectedProjectId === ALL_PROJECTS_ID;
  const ref = useRef<HTMLDialogElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [value, setValue] = useState(studio.sceneTitle);
  const [busy, setBusy] = useState(false);
  const [deleting, setDeleting] = useState<string | null>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  async function save() {
    setBusy(true);
    const stored = await studio.saveScene(value, { asNew: mode === "saveAs" });
    setBusy(false);
    if (!stored) return;
    close();
    notify?.(t("场景已保存"));
  }

  async function open(opening: ReturnType<typeof studio.loadSavedScene>, done: string) {
    setBusy(true);
    const skipped = await opening;
    setBusy(false);
    if (!skipped) return;
    close();
    onSceneChanged?.();
    if (skipped.length) reportError?.(skippedRowsText(skipped));
    else notify?.(done);
  }

  function exportFile() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(studio.sceneFile(), null, 2)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${studio.sceneTitle.replace(/[\\/:*?"<>|]/g, "_")}.scene.json`;
    a.click();
    URL.revokeObjectURL(url);
    notify?.(t("已导出独立场景文件 (.scene.json)"));
  }

  const removal = (row: SavedSceneSummary) => () => setDeleting(row.id);
  return (
    <dialog
      className="scene-dialog"
      ref={ref}
      aria-labelledby="dialog-title"
      onCancel={close}
      onClick={(e) => {
        if (e.target !== e.currentTarget) return;
        const b = e.currentTarget.getBoundingClientRect();
        if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) close();
      }}
    >
      <header>
        <h2 id="dialog-title">{mode === "library" ? t("场景库") : mode === "saveAs" ? t("另存为新场景") : t("保存场景")}</h2>
        <button aria-label={t("关闭对话框")} onClick={close}>
          <X size={18} />
        </button>
      </header>
      {studio.storageError && <p role="alert">{studio.storageError}</p>}
      {mode !== "library" ? (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void save();
          }}
        >
          <label htmlFor="combo-name">{t("场景名称")}</label>
          <input
            id="combo-name"
            autoFocus
            required
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onFocus={(e) => e.currentTarget.select()}
          />
          <p className="scene-dialog-hint">
            {mode === "saveAs"
              ? t("原来的场景不变，之后的修改保存到新场景里。")
              : t("保存模型、特效、声音、镜头和布景。以后再点保存，会更新同一个场景。")}
          </p>
          <footer>
            <button
              type="button"
              className="scene-io-btn"
              title={t("导出为独立的 {file} 场景文件", { file: ".scene.json" })}
              onClick={exportFile}
            >
              <Download size={13} /> {t("导出文件")}
            </button>
            <button type="button" onClick={close}>
              {t("取消")}
            </button>
            <button disabled={busy || !value.trim()} className="primary">
              {t("保存")}
            </button>
          </footer>
        </form>
      ) : (
        <>
          <ul>
            {examples.error && <li role="alert">{examples.error}</li>}
            {examples.skipped && <li role="alert">{examples.skipped}</li>}
            {examples.presets.map((sc) => (
              <li key={sc.assetId}>
                <button type="button" className="combo-open" disabled={busy} title={presetDescription(sc)}
                  onClick={() => void open(studio.openExampleScene(sc.assetId), t("场景已打开"))}>
                  <FolderOpen size={17} />
                  <span>{presetName(sc)}</span>
                  <span className="proj-row-badge">{t("内置场景")}</span>
                  <small>{t("打开副本")}</small>
                </button>
              </li>
            ))}
            {studio.savedScenes.map((sc) => (
              <li
                key={sc.id}
                onContextMenu={(e) => {
                  const moveEntry = buildMoveToProjectEntry("scene", [sc.id], sc.projectId);
                  openContextMenu(e, [
                    { type: "header", label: sc.name },
                    { label: t("打开场景"), icon: <FolderOpen size={13} />, onClick: () => void open(studio.loadSavedScene(sc.id), t("场景已打开")) },
                    ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
                    { type: "divider" as const },
                    { label: t("删除场景"), icon: <Trash2 size={13} />, danger: true, onClick: removal(sc) },
                  ]);
                }}
              >
                <button className="combo-open" disabled={busy} onClick={() => void open(studio.loadSavedScene(sc.id), t("场景已打开"))}>
                  <FolderOpen size={17} />
                  <span>{sc.name}</span>
                  {sc.id === studio.stored?.id && <span className="proj-row-badge">{t("正在编辑")}</span>}
                  {showProjectName && sc.projectId && (
                    <span className="proj-row-badge" title={projectNameById(sc.projectId)}>
                      {projectNameById(sc.projectId)}
                    </span>
                  )}
                  <small>
                    {[t("{n} 模型", { n: sc.actorCount }), t("{n} 特效", { n: sc.vfxCount }), t("{n} 音效", { n: sc.audioCount })].join(" · ")}
                  </small>
                </button>
                <button aria-label={t("删除场景 {name}", { name: sc.name })} title={t("删除场景")} onClick={removal(sc)}>
                  <Trash2 size={15} />
                </button>
                {deleting === sc.id && (
                  <div className="delete-prompt">
                    {t("删除这个场景？删掉后不能恢复。")}
                    <button
                      onClick={() => {
                        setDeleting(null);
                        void studio.deleteSavedScene(sc.id);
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
          {!studio.savedScenes.length && <p>{t("场景库里还没有场景。")}</p>}
          <footer>
            <input
              ref={fileRef}
              type="file"
              accept=".json,.scene.json"
              style={{ display: "none" }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = "";
                if (file) void open(studio.openSceneFile(file), t("已导入独立场景文件"));
              }}
            />
            <button type="button" className="scene-io-btn" disabled={busy} onClick={() => fileRef.current?.click()}>
              <Upload size={13} /> {t("导入场景文件")}
            </button>
            <button onClick={close}>{t("返回场景")}</button>
            <button
              className="primary"
              onClick={() => {
                studio.newScene();
                close();
                onSceneChanged?.();
              }}
            >
              {t("新建空场景")}
            </button>
          </footer>
        </>
      )}
    </dialog>
  );
}

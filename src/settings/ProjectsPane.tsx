import { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, Plus } from "lucide-react";
import { useT } from "../i18n";
import {
  ALL_PROJECTS_ID,
  archiveProject,
  createProject,
  deleteProject,
  refreshProjects,
  restoreProject,
  selectProject,
  updateProject,
  useProjects,
  type ProjectCounts,
  type ProjectSummary,
} from "../projects";
import { Select } from "../shell/Plate";
import { PaneHead, SettingsNotice, SettingsRow, SettingsSection, type NoticeTone } from "./shared";

function formatProjectCounts(counts: ProjectCounts, t: ReturnType<typeof useT>): string {
  const parts: string[] = [];
  if (counts.model > 0) parts.push(t("{n} 模型", { n: counts.model }));
  if (counts.motion > 0) parts.push(t("{n} 动作", { n: counts.motion }));
  if (counts.effect > 0) parts.push(t("{n} 特效", { n: counts.effect }));
  if (counts.scene > 0) parts.push(t("{n} 场景", { n: counts.scene }));
  if (counts.audio > 0) parts.push(t("{n} 音效", { n: counts.audio }));
  if (counts.ui_doc > 0) parts.push(t("{n} 界面稿", { n: counts.ui_doc }));
  const jobs = counts.model_job + counts.single_asset + counts.reference_job;
  if (jobs > 0) parts.push(t("{n} 任务", { n: jobs }));
  if (parts.length === 0) return t("暂无资产");
  return parts.join(" · ");
}

export default function ProjectsPane() {
  const t = useT();
  const snap = useProjects();
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);

  const activeProjects = snap.projects.filter((p) => !p.archived);
  const archivedProjects = snap.projects.filter((p) => p.archived);

  // Current project being edited in Section 1: selected concrete project or daemon active project.
  const currentProject: ProjectSummary | undefined =
    (snap.selectedProjectId && snap.selectedProjectId !== ALL_PROJECTS_ID
      ? activeProjects.find((p) => p.id === snap.selectedProjectId)
      : undefined)
    ?? activeProjects.find((p) => p.id === snap.activeProjectId)
    ?? activeProjects[0];

  const [editName, setEditName] = useState(currentProject?.name ?? "");
  const [editBrief, setEditBrief] = useState(currentProject?.settings.brief ?? "");
  const [editEngine, setEditEngine] = useState(currentProject?.settings.targetEngine ?? "");
  const [editPlatform, setEditPlatform] = useState(currentProject?.settings.platform ?? "");
  const [savingCurrent, setSavingCurrent] = useState(false);

  // Create-new inline row in "全部项目"
  const [creating, setCreating] = useState(false);
  const [createName, setCreateName] = useState("");
  const [creatingBusy, setCreatingBusy] = useState(false);

  // In-place rename state
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [renameBusy, setRenameBusy] = useState(false);

  // In-row delete confirmation state
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteMoveTo, setDeleteMoveTo] = useState("");
  const [deleteBusy, setDeleteBusy] = useState(false);

  // Archived section collapsed by default
  const [archivedOpen, setArchivedOpen] = useState(false);
  const [rowBusyId, setRowBusyId] = useState<string | null>(null);

  useEffect(() => {
    void refreshProjects(false);
  }, []);

  useEffect(() => {
    if (!currentProject) return;
    setEditName(currentProject.name);
    setEditBrief(currentProject.settings.brief);
    setEditEngine(currentProject.settings.targetEngine);
    setEditPlatform(currentProject.settings.platform);
  }, [
    currentProject?.id,
    currentProject?.name,
    currentProject?.settings.brief,
    currentProject?.settings.targetEngine,
    currentProject?.settings.platform,
  ]);

  const currentDirty = Boolean(
    currentProject && (
      editName.trim() !== currentProject.name ||
      editBrief.trim() !== currentProject.settings.brief ||
      editEngine !== currentProject.settings.targetEngine ||
      editPlatform !== currentProject.settings.platform
    ),
  );

  const handleSaveCurrent = async () => {
    if (!currentProject || savingCurrent) return;
    const trimmed = editName.trim();
    if (!trimmed) {
      setNotice({ tone: "error", text: t("项目名称不能为空") });
      return;
    }
    setSavingCurrent(true);
    setNotice(null);
    try {
      await updateProject(currentProject.id, {
        name: trimmed,
        settings: {
          brief: editBrief.trim(),
          targetEngine: editEngine,
          platform: editPlatform,
        },
      });
      setNotice({ tone: "success", text: t("已保存项目设置") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("保存项目设置失败") });
    } finally {
      setSavingCurrent(false);
    }
  };

  const handleCreate = async () => {
    const trimmed = createName.trim();
    if (!trimmed || creatingBusy) return;
    setCreatingBusy(true);
    setNotice(null);
    try {
      await createProject(trimmed, { activate: true });
      setCreateName("");
      setCreating(false);
      setNotice({ tone: "success", text: t("已创建并切换到「{name}」", { name: trimmed }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("创建项目失败") });
    } finally {
      setCreatingBusy(false);
    }
  };

  const handleRenameSubmit = async (proj: ProjectSummary) => {
    const trimmed = renameValue.trim();
    if (!trimmed || renameBusy) return;
    setRenameBusy(true);
    setNotice(null);
    try {
      await updateProject(proj.id, { name: trimmed });
      setRenamingId(null);
      setRenameValue("");
      setNotice({ tone: "success", text: t("已重命名为「{name}」", { name: trimmed }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("重命名失败") });
    } finally {
      setRenameBusy(false);
    }
  };

  const handleArchive = async (proj: ProjectSummary) => {
    setRowBusyId(proj.id);
    setNotice(null);
    try {
      await archiveProject(proj.id);
      setNotice({ tone: "info", text: t("已归档「{name}」，其中的资产仍保留", { name: proj.name }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("归档失败") });
    } finally {
      setRowBusyId(null);
    }
  };

  const handleRestore = async (proj: ProjectSummary) => {
    setRowBusyId(proj.id);
    setNotice(null);
    try {
      await restoreProject(proj.id);
      setNotice({ tone: "success", text: t("已恢复「{name}」", { name: proj.name }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("恢复失败") });
    } finally {
      setRowBusyId(null);
    }
  };

  const handleDeleteConfirm = async (proj: ProjectSummary) => {
    if (deleteBusy) return;
    const needsTarget = proj.counts.total > 0;
    if (needsTarget && !deleteMoveTo) return;
    setDeleteBusy(true);
    setNotice(null);
    try {
      await deleteProject(proj.id, needsTarget ? deleteMoveTo : undefined);
      setDeletingId(null);
      setDeleteMoveTo("");
      setNotice({ tone: "info", text: t("已删除项目「{name}」", { name: proj.name }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("删除项目失败") });
    } finally {
      setDeleteBusy(false);
    }
  };

  const engineOptions = [
    { value: "", label: t("未指定") },
    { value: "unity", label: "Unity" },
    { value: "unreal", label: "Unreal Engine" },
    { value: "godot", label: "Godot" },
    { value: "blender", label: "Blender" },
  ];

  const platformOptions = [
    { value: "", label: t("未指定") },
    { value: "pc_console", label: t("PC / 主机") },
    { value: "mobile", label: t("移动端") },
    { value: "web", label: t("Web / 小游戏") },
    { value: "vr", label: t("VR / XR") },
  ];

  const renderProjectRow = (proj: ProjectSummary, archived: boolean) => {
    const isCurrent = !archived && (
      snap.selectedProjectId === proj.id ||
      (snap.selectedProjectId === ALL_PROJECTS_ID && snap.activeProjectId === proj.id)
    );
    const isRenaming = renamingId === proj.id;
    const isDeleting = deletingId === proj.id;
    const busy = rowBusyId === proj.id || (isDeleting && deleteBusy);
    const recipients = activeProjects.filter((p) => p.id !== proj.id);

    return (
      <div
        key={proj.id}
        className="sw-proj-row"
        data-testid={`project-row-${proj.id}`}
        data-project-name={proj.name}
      >
        <div className="sw-proj-row-main">
          {isRenaming ? (
            <div className="sw-proj-rename-form">
              <input
                type="text"
                className="input sw-field-md"
                data-testid="project-rename-input"
                data-escape-scope="inline"
                maxLength={100}
                autoFocus
                disabled={renameBusy}
                value={renameValue}
                aria-label={t("项目名称")}
                onChange={(e) => setRenameValue(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleRenameSubmit(proj);
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    e.stopPropagation();
                    setRenamingId(null);
                  }
                }}
              />
              <button
                type="button"
                className="btn btn-secondary"
                disabled={renameBusy || !renameValue.trim()}
                onClick={() => void handleRenameSubmit(proj)}
              >
                {t("确定")}
              </button>
              <button
                type="button"
                className="btn btn-quiet"
                disabled={renameBusy}
                onClick={() => setRenamingId(null)}
              >
                {t("取消")}
              </button>
            </div>
          ) : (
            <div className="sw-proj-row-info">
              <div className="sw-proj-row-title">
                <span className="sw-proj-row-name trunc" title={proj.name}>
                  {proj.name}
                </span>
                {isCurrent && <span className="tag sw-proj-current">{t("当前")}</span>}
              </div>
              <div className="sw-proj-row-counts">{formatProjectCounts(proj.counts, t)}</div>
            </div>
          )}

          {!isRenaming && (
            <div className="sw-proj-row-actions">
              {!archived && !isCurrent && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={busy}
                  onClick={() => void selectProject(proj.id)}
                >
                  {t("切换")}
                </button>
              )}
              {!archived && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  data-testid="project-btn-rename"
                  disabled={busy}
                  onClick={() => {
                    setDeletingId(null);
                    setRenamingId(proj.id);
                    setRenameValue(proj.name);
                  }}
                >
                  {t("重命名")}
                </button>
              )}
              {!archived && activeProjects.length > 1 && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  data-testid="project-btn-archive"
                  disabled={busy}
                  onClick={() => void handleArchive(proj)}
                >
                  {t("归档")}
                </button>
              )}
              {archived && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  data-testid="project-btn-restore"
                  disabled={busy}
                  onClick={() => void handleRestore(proj)}
                >
                  {t("恢复")}
                </button>
              )}
              {!proj.isDefault && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  data-testid="project-btn-delete"
                  disabled={busy}
                  onClick={() => {
                    setRenamingId(null);
                    setDeletingId(isDeleting ? null : proj.id);
                    setDeleteMoveTo("");
                  }}
                >
                  {t("删除")}
                </button>
              )}
            </div>
          )}
        </div>

        {isDeleting && (
          <div className="sw-confirm sw-proj-delete-confirm" role="group" data-testid="project-delete-confirm">
            {proj.counts.total > 0 ? (
              <>
                <span className="sw-confirm-msg">
                  {t("该项目还有 {n} 项资产，请选择接收项目后再删除：", { n: proj.counts.total })}
                </span>
                <Select
                  label={t("接收项目")}
                  value={deleteMoveTo}
                  onChange={setDeleteMoveTo}
                  options={[
                    { value: "", label: t("选择接收项目…") },
                    ...recipients.map((r) => ({ value: r.id, label: r.name })),
                  ]}
                  className="sw-field-md"
                />
                <button
                  type="button"
                  className="btn sw-btn-danger-quiet"
                  data-testid="project-confirm-delete"
                  disabled={deleteBusy || !deleteMoveTo}
                  onClick={() => void handleDeleteConfirm(proj)}
                >
                  {t("迁移并删除")}
                </button>
              </>
            ) : (
              <>
                <span className="sw-confirm-msg">
                  {t("确定删除空项目「{name}」？", { name: proj.name })}
                </span>
                <button
                  type="button"
                  className="btn sw-btn-danger-quiet"
                  data-testid="project-confirm-delete"
                  disabled={deleteBusy}
                  onClick={() => void handleDeleteConfirm(proj)}
                >
                  {t("确认删除")}
                </button>
              </>
            )}
            <button
              type="button"
              className="btn btn-quiet"
              disabled={deleteBusy}
              onClick={() => {
                setDeletingId(null);
                setDeleteMoveTo("");
              }}
            >
              {t("取消")}
            </button>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="sw-pane" data-testid="projects-pane">
      <PaneHead
        title={t("项目")}
        state={
          snap.selectedProjectId === ALL_PROJECTS_ID
            ? t("全部项目")
            : (currentProject?.name ?? t("默认项目"))
        }
        actions={
          <button
            type="button"
            className="btn btn-secondary has-icon"
            onClick={() => {
              setCreating(true);
              setNotice(null);
            }}
          >
            <Plus className="i sm" />
            <span>{t("新建项目")}</span>
          </button>
        }
      />

      <div className="sw-pane-body">
        {notice && (
          <SettingsNotice
            tone={notice.tone}
            text={notice.text}
            onClose={() => setNotice(null)}
          />
        )}

        {currentProject && (
          <SettingsSection title={t("当前项目")}>
            <SettingsRow label={t("项目名称")} htmlFor="sw-proj-name">
              <input
                id="sw-proj-name"
                type="text"
                className="input sw-field-md"
                maxLength={100}
                value={editName}
                onChange={(e) => setEditName(e.target.value)}
              />
            </SettingsRow>
            <SettingsRow
              label={t("项目说明")}
              htmlFor="sw-proj-brief"
              top
              help={t("各工坊中的 Agent、特效设计和概念图生成会参考这段说明。")}
            >
              <textarea
                id="sw-proj-brief"
                className="input textarea sw-proj-brief"
                rows={3}
                maxLength={2000}
                value={editBrief}
                placeholder={t("填写世界观、美术风格、比例基准或命名约定")}
                onChange={(e) => setEditBrief(e.target.value)}
              />
            </SettingsRow>
            <SettingsRow label={t("目标引擎")} help={t("3D 模型工坊默认交付到这个引擎，Agent 也会看到这一项。")}>
              <Select
                label={t("目标引擎")}
                value={editEngine}
                onChange={setEditEngine}
                options={engineOptions}
                className="sw-field-md"
              />
            </SettingsRow>
            <SettingsRow label={t("目标平台")} help={t("Agent 会看到这一项；选 PC / 主机或移动端时，还会作为 3D 模型工坊默认的面数档位。")}>
              <Select
                label={t("目标平台")}
                value={editPlatform}
                onChange={setEditPlatform}
                options={platformOptions}
                className="sw-field-md"
              />
            </SettingsRow>
            <div className="sw-proj-save-row">
              <button
                type="button"
                className="btn btn-primary"
                disabled={!currentDirty || savingCurrent}
                onClick={() => void handleSaveCurrent()}
              >
                {savingCurrent && <span className="spinner sm is-spinning" aria-hidden="true" />}
                {t("保存")}
              </button>
            </div>
          </SettingsSection>
        )}

        <SettingsSection title={t("全部项目")} count={activeProjects.length}>
          {creating && (
            <div className="sw-proj-row sw-proj-create-row">
              <div className="sw-proj-rename-form">
                <input
                  type="text"
                  className="input sw-field-md"
                  data-escape-scope="inline"
                  autoFocus
                  maxLength={100}
                  disabled={creatingBusy}
                  value={createName}
                  placeholder={t("新项目名称")}
                  aria-label={t("新项目名称")}
                  onChange={(e) => setCreateName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      void handleCreate();
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      e.stopPropagation();
                      setCreating(false);
                      setCreateName("");
                    }
                  }}
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={creatingBusy || !createName.trim()}
                  onClick={() => void handleCreate()}
                >
                  {t("创建")}
                </button>
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={creatingBusy}
                  onClick={() => {
                    setCreating(false);
                    setCreateName("");
                  }}
                >
                  {t("取消")}
                </button>
              </div>
            </div>
          )}

          {activeProjects.map((proj) => renderProjectRow(proj, false))}
        </SettingsSection>

        {archivedProjects.length > 0 && (
          <section className="sw-sec">
            <div className="sw-sec-head">
              <button
                type="button"
                className="sw-proj-archive-toggle"
                aria-expanded={archivedOpen}
                onClick={() => setArchivedOpen((v) => !v)}
              >
                {archivedOpen ? <ChevronDown className="i sm" /> : <ChevronRight className="i sm" />}
                <span className="sw-sec-title">{t("已归档项目")}</span>
                <span className="sw-sec-count num">{archivedProjects.length}</span>
              </button>
            </div>
            {archivedOpen && (
              <div className="sw-rows">
                {archivedProjects.map((proj) => renderProjectRow(proj, true))}
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}

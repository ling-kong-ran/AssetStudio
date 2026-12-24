import { useCallback, useEffect, useState } from "react";
import { ChevronDown, ChevronRight, RefreshCw, Share2 } from "lucide-react";
import { apiJson } from "../coreApi";
import { formatDate, useT } from "../i18n";
import { useProjects } from "../projects";
import type { CommercialStatus } from "./commercialTypes";
import {
  InlineConfirm,
  PaneHead,
  SettingsNotice,
  SettingsRow,
  SettingsSection,
  type NoticeTone,
} from "./shared";

interface SkillChapterSummary {
  id: string;
  modified: boolean;
  /** What is wrong with the local edit when it, or the record next to it, cannot be read. */
  damaged: string;
  overrideBaseVersion: number | null;
  updateAvailable: boolean;
}

interface SkillSummary {
  name: string;
  description: string;
  version: number;
  source: "bundled" | "updated";
  modified: boolean;
  updateAvailable: boolean;
  chapters: SkillChapterSummary[];
}

interface SkillChapterDetail {
  skill: string;
  chapter: string;
  officialVersion: number;
  source: "bundled" | "updated";
  officialContent: string;
  content: string;
  modified: boolean;
  overrideBaseVersion: number | null;
  overrideUpdatedAt: number | null;
  updateAvailable: boolean;
  diff: string;
}

interface SkillLesson {
  id: string;
  skill: string;
  chapter: string;
  scope: "project" | "user";
  projectId: string;
  situation: string;
  lesson: string;
  authorKind: "agent" | "user";
  authorName: string;
  state: "unverified" | "supported" | "contradicted";
  deliveredCount: number;
  jobsCount: number;
  jobsDelivered: number;
  meanScore: number | null;
  sharedAt: number | null;
}

interface SkillSettingsState {
  telemetryEnabled: boolean;
  lastCheckAt: number | null;
  lastCheckStatus: string;
  lastCheckError: string | null;
  lastCheckFailures: Array<{ skill: string; version: number; code: string; detail: string }>;
  lastTelemetryUploadAt: number | null;
  pendingTelemetryCount: number;
  cloudConfigured: boolean;
  signedIn: boolean;
}

interface SkillsOverview {
  ok: boolean;
  appVersion: string;
  /** Installed packages that were passed over: their files are not the signed ones, or a chapter the workflows need is missing. */
  damagedPackages: SkillSettingsState["lastCheckFailures"];
  skills: SkillSummary[];
  lessons: SkillLesson[];
  settings: SkillSettingsState;
}

export default function AgentSkillsPane({
  status,
  onGoAccount,
}: {
  status: CommercialStatus | null;
  onGoAccount?: () => void;
}) {
  const t = useT();
  const projSnap = useProjects();
  const [data, setData] = useState<SkillsOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);

  // Skill expansion & chapter viewer / editor / reset
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [activeChapter, setActiveChapter] = useState<{
    mode: "view" | "edit";
    detail: SkillChapterDetail;
    draft: string;
  } | null>(null);
  const [chapterBusy, setChapterBusy] = useState(false);
  const [resetTarget, setResetTarget] = useState<{ skill: string; chapter: string } | null>(null);

  // Lesson inline edit / delete / clear-project confirmation
  const [editingLessonId, setEditingLessonId] = useState<string | null>(null);
  const [editSituation, setEditSituation] = useState("");
  const [editLesson, setEditLesson] = useState("");
  const [editScope, setEditScope] = useState<"project" | "user">("project");
  const [lessonBusyId, setLessonBusyId] = useState<string | null>(null);
  const [deleteLessonId, setDeleteLessonId] = useState<string | null>(null);
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [clearingAll, setClearingAll] = useState(false);

  // Updates, telemetry & share dialog
  const [checkingUpdates, setCheckingUpdates] = useState(false);
  const [savingTelemetry, setSavingTelemetry] = useState(false);
  const [shareOpen, setShareOpen] = useState(false);
  const [selectedShareIds, setSelectedShareIds] = useState<string[]>([]);
  const [sharePreview, setSharePreview] = useState<string>("");
  const [sharePreviewBusy, setSharePreviewBusy] = useState(false);
  const [sharingBusy, setSharingBusy] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await apiJson<SkillsOverview>("/production/skills");
      setData(res);
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("加载技能列表失败") });
    } finally {
      setLoading(false);
    }
  }, [t]);

  useEffect(() => {
    void load();
  }, [load, projSnap.selectedProjectId, projSnap.activeProjectId]);

  const signedIn = Boolean(status?.account.signedIn ?? data?.settings.signedIn);
  const skills = data?.skills ?? [];
  const lessons = data?.lessons ?? [];
  const supportedLessons = lessons.filter((l) => l.state === "supported");
  const settings = data?.settings;

  const updatedCount = skills.filter((s) => s.source === "updated").length;
  const headState = data
    ? updatedCount > 0
      ? t("{n} 套技能 · {updated} 套已更新", { n: skills.length, updated: updatedCount })
      : t("{n} 套内置技能", { n: skills.length })
    : t("正在读取…");

  async function openChapter(skill: string, chapter: string, mode: "view" | "edit") {
    setChapterBusy(true);
    setNotice(null);
    try {
      const detail = await apiJson<SkillChapterDetail>(
        `/production/skills/${encodeURIComponent(skill)}/chapters/${encodeURIComponent(chapter)}`,
      );
      setActiveChapter({ mode, detail, draft: detail.content });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("读取章节失败") });
    } finally {
      setChapterBusy(false);
    }
  }

  async function saveChapterOverride() {
    if (!activeChapter || chapterBusy) return;
    setChapterBusy(true);
    setNotice(null);
    try {
      const updated = await apiJson<SkillChapterDetail>(
        `/production/skills/${encodeURIComponent(activeChapter.detail.skill)}/chapters/${encodeURIComponent(activeChapter.detail.chapter)}/override`,
        { method: "POST", body: JSON.stringify({ content: activeChapter.draft }) },
      );
      setActiveChapter({ mode: "view", detail: updated, draft: updated.content });
      await load();
      setNotice({ tone: "success", text: t("已保存本地修改") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("保存本地修改失败") });
    } finally {
      setChapterBusy(false);
    }
  }

  async function confirmResetChapter(skill: string, chapter: string) {
    setChapterBusy(true);
    setNotice(null);
    try {
      await apiJson(
        `/production/skills/${encodeURIComponent(skill)}/chapters/${encodeURIComponent(chapter)}/override`,
        { method: "DELETE" },
      );
      setResetTarget(null);
      if (activeChapter?.detail.skill === skill && activeChapter.detail.chapter === chapter) {
        setActiveChapter(null);
      }
      await load();
      setNotice({ tone: "info", text: t("已恢复官方版本") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("恢复官方版本失败") });
    } finally {
      setChapterBusy(false);
    }
  }

  function startEditLesson(item: SkillLesson) {
    setDeleteLessonId(null);
    setEditingLessonId(item.id);
    setEditSituation(item.situation);
    setEditLesson(item.lesson);
    setEditScope(item.scope);
  }

  async function saveLessonEdit(id: string) {
    setLessonBusyId(id);
    setNotice(null);
    try {
      await apiJson(`/production/skills/lessons/${encodeURIComponent(id)}`, {
        method: "PATCH",
        body: JSON.stringify({
          situation: editSituation.trim(),
          lesson: editLesson.trim(),
          scope: editScope,
        }),
      });
      setEditingLessonId(null);
      await load();
      setNotice({ tone: "success", text: t("已更新经验") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("更新经验失败") });
    } finally {
      setLessonBusyId(null);
    }
  }

  async function confirmDeleteLesson(id: string) {
    setLessonBusyId(id);
    setNotice(null);
    try {
      await apiJson(`/production/skills/lessons/${encodeURIComponent(id)}`, { method: "DELETE" });
      setDeleteLessonId(null);
      await load();
      setNotice({ tone: "info", text: t("已删除该条经验") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("删除经验失败") });
    } finally {
      setLessonBusyId(null);
    }
  }

  async function confirmClearProjectLessons() {
    setClearingAll(true);
    setNotice(null);
    try {
      const res = await apiJson<{ deletedCount: number }>("/production/skills/lessons/clear", { method: "POST" });
      setConfirmClearAll(false);
      await load();
      setNotice({ tone: "info", text: t("已清空本项目的 {n} 条经验", { n: res.deletedCount }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("清空经验失败") });
    } finally {
      setClearingAll(false);
    }
  }

  async function checkUpdatesNow() {
    setCheckingUpdates(true);
    setNotice(null);
    try {
      const res = await apiJson<{
        ok: boolean;
        installed: Array<{ skill: string; version: number }>;
        failures: Array<{ skill: string; version: number; code: string; detail: string }>;
        detail?: string;
        lastCheckError?: string | null;
      }>("/production/skills/check-updates", { method: "POST" });
      await load();
      if (!res.ok) {
        setNotice({ tone: "warning", text: res.lastCheckError || res.detail || t("技能更新检查未通过") });
      } else if (res.installed.length > 0) {
        setNotice({ tone: "success", text: t("已安装 {n} 个技能更新", { n: res.installed.length }) });
      } else {
        setNotice({ tone: "info", text: t("所有技能已是最新版本") });
      }
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("检查更新失败") });
    } finally {
      setCheckingUpdates(false);
    }
  }

  async function toggleTelemetry(enabled: boolean) {
    setSavingTelemetry(true);
    setNotice(null);
    try {
      await apiJson("/production/skills/settings", {
        method: "PATCH",
        body: JSON.stringify({ telemetryEnabled: enabled }),
      });
      await load();
      setNotice({ tone: "success", text: enabled ? t("已开启使用统计上传") : t("已关闭使用统计上传") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("保存设置失败") });
    } finally {
      setSavingTelemetry(false);
    }
  }

  const refreshSharePreview = useCallback(async (ids: string[]) => {
    if (ids.length === 0) {
      setSharePreview("");
      return;
    }
    setSharePreviewBusy(true);
    try {
      const res = await apiJson<{ payload: unknown }>("/production/skills/lessons/share/preview", {
        method: "POST",
        body: JSON.stringify({ lessonIds: ids }),
      });
      setSharePreview(JSON.stringify(res.payload, null, 2));
    } catch (err) {
      setSharePreview(err instanceof Error ? err.message : t("无法生成发送预览"));
    } finally {
      setSharePreviewBusy(false);
    }
  }, [t]);

  function openSharePanel() {
    const initial = supportedLessons.map((l) => l.id);
    setSelectedShareIds(initial);
    setShareOpen(true);
    void refreshSharePreview(initial);
  }

  function toggleShareId(id: string) {
    const next = selectedShareIds.includes(id)
      ? selectedShareIds.filter((x) => x !== id)
      : [...selectedShareIds, id];
    setSelectedShareIds(next);
    void refreshSharePreview(next);
  }

  async function sendSharedLessons() {
    if (selectedShareIds.length === 0 || sharingBusy) return;
    setSharingBusy(true);
    setNotice(null);
    try {
      const res = await apiJson<{ shared: number }>("/production/skills/lessons/share", {
        method: "POST",
        body: JSON.stringify({ lessonIds: selectedShareIds }),
      });
      setShareOpen(false);
      await load();
      setNotice({ tone: "success", text: t("已分享 {n} 条经验供官方审核", { n: res.shared }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : t("分享经验失败") });
    } finally {
      setSharingBusy(false);
    }
  }

  function lessonStateLabel(state: SkillLesson["state"]): string {
    if (state === "supported") return t("已验证");
    if (state === "contradicted") return t("已停用");
    return t("待验证");
  }

  const lastCheckText = settings?.lastCheckAt
    ? formatDate(new Date(settings.lastCheckAt * 1000), { dateStyle: "medium", timeStyle: "short" })
    : t("尚未检查");

  return (
    <div className="sw-pane">
      <PaneHead title={t("Agent 技能")} state={headState} />

      <div className="sw-pane-body">
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

        {settings?.lastCheckError && (
          <SettingsNotice
            tone="warning"
            text={settings.lastCheckError}
          />
        )}

        {/* Section 1: 技能 */}
        <SettingsSection title={t("技能")} count={skills.length}>
          {loading && !data ? (
            <div className="sw-row-help">{t("正在读取…")}</div>
          ) : (
            skills.map((sk) => {
              const isOpen = Boolean(expanded[sk.name]);
              return (
                <div key={sk.name} className="sw-skill-item" data-skill-row={sk.name}>
                  <div className="sw-skill-row">
                    <button
                      type="button"
                      className="sw-skill-toggle"
                      aria-expanded={isOpen}
                      onClick={() => setExpanded((prev) => ({ ...prev, [sk.name]: !prev[sk.name] }))}
                    >
                      {isOpen ? <ChevronDown className="i sm" /> : <ChevronRight className="i sm" />}
                      <span className="sw-skill-info">
                        <span className="sw-skill-name trunc" title={sk.name}>{sk.name}</span>
                        {sk.description && (
                          <span className="sw-skill-desc trunc" title={sk.description}>{sk.description}</span>
                        )}
                      </span>
                    </button>
                    <div className="sw-skill-meta">
                      <span className="mono sw-skill-ver">v{String(sk.version)}</span>
                      <span className="tag">{sk.source === "updated" ? t("已更新") : t("内置")}</span>
                      {sk.modified && <span className="tag sw-skill-mod">{t("已本地修改")}</span>}
                      {sk.chapters.some((ch) => ch.damaged) && <span className="tag sw-skill-upd">{t("本地修改已损坏")}</span>}
                      {sk.updateAvailable && <span className="tag sw-skill-upd">{t("有新官方版本")}</span>}
                    </div>
                  </div>

                  {isOpen && (
                    <div className="sw-skill-chapters">
                      {sk.chapters.map((ch) => {
                        const isResetting = resetTarget?.skill === sk.name && resetTarget.chapter === ch.id;
                        return (
                          <div key={ch.id} className="sw-skill-ch-wrap">
                            <div className="sw-skill-ch-row">
                              <div className="sw-skill-ch-title">
                                <span className="mono">{ch.id === "SKILL" ? "SKILL.md" : `${ch.id}.md`}</span>
                                {ch.modified && <span className="tag sw-skill-mod">{t("已本地修改")}</span>}
                                {ch.damaged && <span className="tag sw-skill-upd">{t("本地修改已损坏")}</span>}
                                {ch.updateAvailable && <span className="tag sw-skill-upd">{t("可对比新版")}</span>}
                              </div>
                              <div className="sw-skill-ch-actions">
                                <button
                                  type="button"
                                  className="btn btn-quiet"
                                  disabled={chapterBusy}
                                  onClick={() => void openChapter(sk.name, ch.id, "view")}
                                >
                                  {t("查看")}
                                </button>
                                <button
                                  type="button"
                                  className="btn btn-quiet"
                                  disabled={chapterBusy}
                                  onClick={() => void openChapter(sk.name, ch.id, "edit")}
                                >
                                  {t("本地修改…")}
                                </button>
                                {ch.modified && (
                                  <button
                                    type="button"
                                    className="btn btn-quiet"
                                    disabled={chapterBusy}
                                    onClick={() => setResetTarget({ skill: sk.name, chapter: ch.id })}
                                  >
                                    {t("恢复官方版本")}
                                  </button>
                                )}
                              </div>
                            </div>
                            {ch.damaged && <div className="sw-err-inline">{ch.damaged}</div>}
                            {isResetting && (
                              <InlineConfirm
                                message={t("放弃「{chapter}」的本地修改并恢复官方版本？", { chapter: ch.id })}
                                confirmLabel={t("恢复官方版本")}
                                busy={chapterBusy}
                                onConfirm={() => void confirmResetChapter(sk.name, ch.id)}
                                onCancel={() => setResetTarget(null)}
                              />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })
          )}

          {activeChapter && (
            <div className="sw-skill-panel" data-testid="skill-chapter-panel">
              <div className="sw-skill-panel-head">
                <span className="mono">
                  {activeChapter.detail.skill}/{activeChapter.detail.chapter}.md
                </span>
                <span className="dim">
                  {activeChapter.detail.modified
                    ? activeChapter.detail.overrideBaseVersion === null
                      ? t("已本地修改")
                      : t("本地修改（基线 v{ver}）", { ver: String(activeChapter.detail.overrideBaseVersion) })
                    : t("官方版本 v{ver}", { ver: String(activeChapter.detail.officialVersion) })}
                </span>
                <div className="sw-skill-panel-acts">
                  {activeChapter.mode === "view" && (
                    <button
                      type="button"
                      className="btn btn-quiet"
                      onClick={() => setActiveChapter({ ...activeChapter, mode: "edit", draft: activeChapter.detail.content })}
                    >
                      {t("本地修改…")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-quiet"
                    onClick={() => setActiveChapter(null)}
                  >
                    {t("关闭")}
                  </button>
                </div>
              </div>

              {activeChapter.detail.updateAvailable && activeChapter.detail.diff && (
                <div className="sw-skill-diff-box">
                  <div className="sw-row-help">
                    {t("已有更新的官方版本 v{ver}（你的本地修改未被覆盖，下方为差异对比）：", {
                      ver: String(activeChapter.detail.officialVersion),
                    })}
                  </div>
                  <pre className="sw-skill-code mono">{activeChapter.detail.diff}</pre>
                </div>
              )}

              {activeChapter.mode === "edit" ? (
                <div className="sw-skill-edit-box">
                  <textarea
                    className="input sw-skill-textarea mono"
                    data-escape-scope="inline"
                    value={activeChapter.draft}
                    aria-label={t("本地章节内容")}
                    onChange={(e) => setActiveChapter({ ...activeChapter, draft: e.target.value })}
                  />
                  <div className="sw-skill-edit-foot">
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={chapterBusy}
                      onClick={() => void saveChapterOverride()}
                    >
                      {t("保存本地修改")}
                    </button>
                    <button
                      type="button"
                      className="btn btn-quiet"
                      disabled={chapterBusy}
                      onClick={() => setActiveChapter(null)}
                    >
                      {t("取消")}
                    </button>
                  </div>
                </div>
              ) : (
                <pre className="sw-skill-code mono">{activeChapter.detail.content}</pre>
              )}
            </div>
          )}
        </SettingsSection>

        {/* Section 2: 经验 */}
        <SettingsSection
          title={t("经验")}
          count={lessons.length}
          actions={
            lessons.length > 0 && !confirmClearAll ? (
              <button
                type="button"
                className="btn btn-quiet"
                onClick={() => setConfirmClearAll(true)}
              >
                {t("清空本项目的经验")}
              </button>
            ) : undefined
          }
        >
          {confirmClearAll && (
            <InlineConfirm
              message={t("清空当前项目的全部 {n} 条本地经验？此操作不可撤销。", { n: lessons.length })}
              confirmLabel={t("清空本项目的经验")}
              busy={clearingAll}
              onConfirm={() => void confirmClearProjectLessons()}
              onCancel={() => setConfirmClearAll(false)}
            />
          )}

          {lessons.length === 0 ? (
            <div className="sw-row-help">
              {t("当前项目暂无本地经验。Agent 在任务中总结的经验会记录在这里，并随对应技能章节一起下发。")}
            </div>
          ) : (
            lessons.map((item) => {
              const isEditing = editingLessonId === item.id;
              const isDeleting = deleteLessonId === item.id;
              const busy = lessonBusyId === item.id;
              return (
                <div key={item.id} className="sw-lesson-row" data-lesson-id={item.id}>
                  {isEditing ? (
                    <div className="sw-lesson-edit">
                      <input
                        type="text"
                        className="input"
                        data-escape-scope="inline"
                        maxLength={200}
                        value={editSituation}
                        aria-label={t("适用情境")}
                        placeholder={t("一句话说明适用情境")}
                        onChange={(e) => setEditSituation(e.target.value)}
                      />
                      <textarea
                        className="input sw-lesson-textarea"
                        data-escape-scope="inline"
                        maxLength={500}
                        value={editLesson}
                        aria-label={t("经验内容")}
                        placeholder={t("最多三句话说明具体经验")}
                        onChange={(e) => setEditLesson(e.target.value)}
                      />
                      <div className="sw-lesson-edit-bar">
                        <label className="check-row">
                          <input
                            type="checkbox"
                            checked={editScope === "user"}
                            disabled={item.state === "unverified"}
                            onChange={(e) => setEditScope(e.target.checked ? "user" : "project")}
                          />
                          <span className="sw" aria-hidden="true" />
                          <span>{t("应用到所有项目")}</span>
                        </label>
                        <div className="sw-lesson-edit-acts">
                          <button
                            type="button"
                            className="btn btn-primary"
                            disabled={busy}
                            onClick={() => void saveLessonEdit(item.id)}
                          >
                            {t("保存")}
                          </button>
                          <button
                            type="button"
                            className="btn btn-quiet"
                            disabled={busy}
                            onClick={() => setEditingLessonId(null)}
                          >
                            {t("取消")}
                          </button>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="sw-lesson-main">
                        <div className="sw-lesson-body">
                          <div className="sw-lesson-sit">{item.situation}</div>
                          <div className="sw-lesson-text">{item.lesson}</div>
                          <div className="sw-lesson-meta">
                            <span className="mono">{item.skill}/{item.chapter}</span>
                            <span className={"tag sw-lesson-state-" + item.state}>
                              {lessonStateLabel(item.state)}
                            </span>
                            {item.scope === "user" && <span className="tag">{t("全局")}</span>}
                            <span className="num">{t("使用 {n} 次", { n: item.deliveredCount })}</span>
                          </div>
                        </div>
                        <div className="sw-lesson-actions">
                          <button
                            type="button"
                            className="btn btn-quiet"
                            disabled={busy}
                            onClick={() => startEditLesson(item)}
                          >
                            {t("编辑")}
                          </button>
                          <button
                            type="button"
                            className="btn btn-quiet"
                            disabled={busy}
                            onClick={() => {
                              setEditingLessonId(null);
                              setDeleteLessonId(item.id);
                            }}
                          >
                            {t("删除")}
                          </button>
                        </div>
                      </div>
                      {isDeleting && (
                        <InlineConfirm
                          message={t("删除这条经验？")}
                          confirmLabel={t("删除")}
                          busy={busy}
                          onConfirm={() => void confirmDeleteLesson(item.id)}
                          onCancel={() => setDeleteLessonId(null)}
                        />
                      )}
                    </>
                  )}
                </div>
              );
            })
          )}
        </SettingsSection>

        {/* Section 3: 更新与参与改进 */}
        <SettingsSection title={t("更新与参与改进")}>
          <SettingsRow label={t("检查更新")}>
            <button
              type="button"
              className="btn btn-secondary has-icon"
              disabled={checkingUpdates}
              onClick={() => void checkUpdatesNow()}
            >
              <RefreshCw className={"i sm" + (checkingUpdates ? " is-spinning" : "")} />
              {checkingUpdates ? t("正在检查更新…") : t("检查更新")}
            </button>
            <span className="sw-row-help">{t("上次检查：{time}", { time: lastCheckText })}</span>
          </SettingsRow>

          {data && data.damagedPackages.length > 0 && (
            <SettingsRow label={t("已损坏的更新包")} help={t("这些更新包的文件不完整、被改动过，或缺少这一版软件要用的章节，已停用，正在使用较早的版本。检查更新会下载可用的版本。")} top>
              <div className="sw-skill-failures">
                {data.damagedPackages.map((f) => (
                  <div key={`${f.skill}-${f.version}`} className="sw-err-inline">
                    <span className="mono">{f.skill} v{String(f.version)}</span> · {f.code}: {f.detail}
                  </div>
                ))}
              </div>
            </SettingsRow>
          )}

          {settings && settings.lastCheckFailures.length > 0 && (
            <SettingsRow label={t("校验失败记录")} top>
              <div className="sw-skill-failures">
                {settings.lastCheckFailures.map((f, idx) => (
                  <div key={`${f.skill}-${f.version}-${idx}`} className="sw-err-inline">
                    <span className="mono">{f.skill} v{String(f.version)}</span> · {f.code}: {f.detail}
                  </div>
                ))}
              </div>
            </SettingsRow>
          )}

          <SettingsRow
            label={t("上传使用统计")}
            help={t("仅发送技能版本号、交付结果、预览次数、检查与评审分数及错误代码；不含图片、文件名或你输入的任何文字。")}
          >
            <label className="check-row">
              <input
                type="checkbox"
                checked={Boolean(settings?.telemetryEnabled)}
                disabled={savingTelemetry}
                onChange={(e) => void toggleTelemetry(e.target.checked)}
              />
              <span className="sw" aria-hidden="true" />
              <span>{settings?.telemetryEnabled ? t("已开启") : t("关闭", { _: "switch" })}</span>
            </label>
          </SettingsRow>

          <SettingsRow
            label={t("分享经验")}
            top={shareOpen}
            help={t("只上传你勾选的已验证经验文字与量化指标，经人工审核后才会进入下一版官方技能。")}
          >
            <button
              type="button"
              className="btn btn-secondary has-icon"
              disabled={supportedLessons.length === 0}
              onClick={openSharePanel}
            >
              <Share2 className="i sm" />
              {t("分享经验…")}
            </button>
            {supportedLessons.length === 0 && (
              <span className="sw-row-help">{t("当前项目暂无已验证的经验可分享")}</span>
            )}
          </SettingsRow>

          {shareOpen && (
            <div className="sw-skill-panel" data-testid="skill-share-panel">
              <div className="sw-skill-panel-head">
                <strong>{t("选择要分享的已验证经验")}</strong>
                <button type="button" className="btn btn-quiet" onClick={() => setShareOpen(false)}>
                  {t("关闭")}
                </button>
              </div>

              {!signedIn && (
                <SettingsNotice
                  tone="info"
                  text={t("分享经验需要先登录账号，以防止滥用。")}
                  action={
                    onGoAccount ? (
                      <button type="button" className="btn btn-quiet" onClick={onGoAccount}>
                        {t("前往登录")}
                      </button>
                    ) : undefined
                  }
                />
              )}

              <div className="sw-share-list">
                {supportedLessons.map((item) => {
                  const checked = selectedShareIds.includes(item.id);
                  return (
                    <label key={item.id} className="sw-share-item">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleShareId(item.id)}
                      />
                      <span className="sw-share-item-body">
                        <span className="sw-lesson-sit">{item.situation}</span>
                        <span className="sw-lesson-text">{item.lesson}</span>
                        <span className="sw-lesson-meta mono">{item.skill}/{item.chapter}</span>
                      </span>
                    </label>
                  );
                })}
              </div>

              <div className="sw-row-help">{t("发送前确认——以下为将发送给官方的全部内容：")}</div>
              <pre className="sw-skill-code mono">
                {sharePreviewBusy ? t("正在生成发送内容…") : sharePreview || t("请至少勾选一条经验")}
              </pre>

              <div className="sw-skill-edit-foot">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!signedIn || selectedShareIds.length === 0 || sharingBusy}
                  onClick={() => void sendSharedLessons()}
                >
                  {sharingBusy ? t("正在发送…") : t("确认分享 ({n})", { n: selectedShareIds.length })}
                </button>
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={sharingBusy}
                  onClick={() => setShareOpen(false)}
                >
                  {t("取消")}
                </button>
              </div>
            </div>
          )}
        </SettingsSection>
      </div>
    </div>
  );
}

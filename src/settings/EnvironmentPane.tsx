import { useCallback, useEffect, useRef, useState } from "react";
import { ChevronDown, Download, ExternalLink, RefreshCw, RotateCcw } from "lucide-react";
import {
  cancelEditorUpdateJob,
  checkEditorUpdates,
  chooseEditorExe,
  configureEditor,
  fetchEditorUpdateJob,
  nativeStudio,
  openExternalUrl,
  openProvider,
  startEditorUpdate,
  type EditorStatus,
  type EditorSupportState,
  type EditorUpdateJob,
  type EditorUpdateStatus,
  type ProductionStatus,
  type ProviderSessionStatus,
  type PublishTarget,
} from "../coreApi";
import { formatFixed, formatNumber, formatPercent, t, useT } from "../i18n";
import {
  InlineConfirm,
  MiddleTruncate,
  PaneHead,
  SettingsNotice,
  SettingsSection,
  type NoticeTone,
} from "./shared";

const SOURCE_LABELS: Record<string, string> = {
  get saved() { return t("手动指定"); },
  get env() { return t("环境变量"); },
  get registry() { return t("注册表自动探测"); },
  get path() { return t("系统 PATH"); },
  get scan() { return t("磁盘自动探测"); },
  get managed() { return t("应用托管安装"); },
  get missing() { return t("未检测到"); },
};

const RUNNING_STATES = new Set(["queued", "resolving", "downloading", "verifying", "extracting", "finalizing"]);

const JOB_STATE_LABELS: Record<string, string> = {
  get queued() { return t("排队中…"); },
  get resolving() { return t("获取官方地址与校验和…"); },
  get downloading() { return t("下载中"); },
  get verifying() { return t("校验完整性…"); },
  get extracting() { return t("解压中"); },
  get finalizing() { return t("安装中…"); },
  get done() { return t("安装完成"); },
  get error() { return t("安装失败"); },
  get cancelled() { return t("已取消"); },
};

function series(v: string | null | undefined) {
  return v ? `${v}.x` : "";
}

function megabytes(n: number) {
  return formatFixed(n / 1024 / 1024, n > 100 * 1024 * 1024 ? 0 : 1);
}

function megabytesUnit(n: number) {
  const digits = n > 100 * 1024 * 1024 ? 0 : 1;
  return formatNumber(n / 1024 / 1024, {
    style: "unit",
    unit: "megabyte",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function supportText(state: EditorSupportState, min: string | null, tested: string | null): string {
  switch (state) {
    case "below_minimum":
      return t("已安装版本低于最低支持版本 {min}，部分功能可能无法使用", { min: min ?? "" });
    case "older_than_tested":
      return t("低于产品实测版本 {tested}（高于最低 {min}，仍可使用）", { tested: series(tested), min: min ?? "" });
    case "newer_than_tested":
      return t("高于产品实测版本 {tested}，兼容性未经验证", { tested: series(tested) });
    case "tested":
      return t("位于产品实测范围内（{tested}）", { tested: series(tested) });
    default:
      return "";
  }
}

function DependencyRow({
  ed,
  update,
  expanded,
  onToggle,
  busy,
  isEditing,
  manualInput,
  onManualInput,
  onLocate,
  onApplyPath,
  onCancelEdit,
  onInstalled,
  onNotice,
}: {
  ed: EditorStatus;
  update?: EditorUpdateStatus;
  expanded: boolean;
  onToggle: () => void;
  busy: boolean;
  isEditing: boolean;
  manualInput: string;
  onManualInput: (v: string) => void;
  onLocate: () => void;
  onApplyPath: (path: string | null) => void;
  onCancelEdit: () => void;
  onInstalled: () => Promise<void>;
  onNotice: (tone: NoticeTone, text: string) => void;
}) {
  const t = useT();
  const [job, setJob] = useState<EditorUpdateJob | null>(null);
  const [installBusy, setInstallBusy] = useState(false);
  const doneFor = useRef("");

  useEffect(() => {
    if (!job && update?.activeJob) setJob(update.activeJob);
  }, [update?.activeJob, job]);

  useEffect(() => {
    if (!job || !RUNNING_STATES.has(job.state)) return;
    const timer = window.setInterval(() => {
      fetchEditorUpdateJob(job.id)
        .then((r) => setJob(r.job))
        .catch((err) => onNotice("error", err instanceof Error ? err.message : String(err)));
    }, 800);
    return () => window.clearInterval(timer);
  }, [job, onNotice]);

  useEffect(() => {
    if (job && job.state === "done" && doneFor.current !== job.id) {
      doneFor.current = job.id;
      void onInstalled();
    }
  }, [job, onInstalled]);

  const running = Boolean(job && RUNNING_STATES.has(job.state));
  const supported = update?.supported ?? ed.supported;
  const check = update?.check;
  const channel = update?.recommendedChannel ?? null;
  const target = channel === "tested" ? check?.tested : check?.latest;
  const latest = check?.latest;
  const tested = check?.tested;
  const beyondTested =
    channel === "tested" && Boolean(update?.newerExists) && Boolean(latest) && Boolean(tested) && latest?.version !== tested?.version;

  const managed = update?.action.type === "managed_install";
  const showInstall =
    Boolean(update) &&
    (update?.action.type === "open_launcher" ||
      Boolean(target && (update?.updateAvailable || update?.state === "not_installed")) ||
      Boolean(!target && update?.action.type === "open_page" && !ed.available && check?.status !== "unknown"));

  let installLabel = update?.action.label ?? "";
  if (update && target) {
    if (update.action.type === "managed_install") {
      installLabel = ed.available
        ? t("更新到 {version}", { version: target.version })
        : t("下载并安装 {version}", { version: target.version });
    } else if (update.action.type === "open_hub") {
      installLabel = t("在 Unity Hub 中安装 {version}", { version: target.version });
    }
  }

  async function triggerInstall(which: "tested" | "latest") {
    setInstallBusy(true);
    try {
      const res = await startEditorUpdate(ed.id, which);
      if (res.kind === "job") {
        setJob(res.job);
      } else {
        if (!res.result.opened && res.result.url) await openExternalUrl(res.result.url);
        if (res.result.message) onNotice("info", res.result.message);
      }
    } catch (err) {
      onNotice("error", err instanceof Error ? err.message : t("启动更新失败"));
    } finally {
      setInstallBusy(false);
    }
  }

  async function cancelJob() {
    if (!job) return;
    try {
      setJob((await cancelEditorUpdateJob(job.id)).job);
    } catch (err) {
      onNotice("error", err instanceof Error ? err.message : String(err));
    }
  }

  const supportLine = supported ? supportText(supported.state, supported.min, supported.tested) : "";
  const dotCls = ed.available ? "ok" : ed.required ? "warn" : "";

  return (
    <div className="sw-dep-item" data-dep={ed.id}>
      <div className="sw-dep-main">
        <button
          type="button"
          className="sw-dep-toggle"
          aria-expanded={expanded}
          aria-label={t("展开或收起 {name} 详情", { name: ed.name })}
          onClick={onToggle}
        >
          <ChevronDown className={"i sm sw-chev" + (expanded ? " is-open" : "")} aria-hidden="true" />
          <span className="sw-dep-name trunc" title={ed.name}>{ed.name}</span>
        </button>

        <span className="sw-dep-state">
          <span className={"dot " + dotCls} aria-hidden="true" />
          <span>{ed.available ? t("已就绪") : t("未检测到")}</span>
          {update?.state === "update_available" && <span className="tag warn">{t("有更新")}</span>}
        </span>

        <span className="sw-dep-ver mono" title={ed.version ?? undefined}>
          {ed.versionNumber || ed.version || "—"}
        </span>

        <div className="sw-dep-path">
          {ed.path ? (
            <MiddleTruncate
              value={ed.path}
              copyLabel={t("复制 {name} 路径", { name: ed.name })}
              onCopied={() => onNotice("success", t("已复制路径"))}
            />
          ) : (
            <span className="dim trunc" title={ed.detail || undefined}>
              {ed.detail || t("未找到可执行文件")}
            </span>
          )}
        </div>

        <div className="sw-dep-actions">
          <button
            type="button"
            className="btn btn-quiet"
            disabled={busy}
            onClick={onLocate}
          >
            {busy ? t("校验中…") : t("定位…")}
          </button>
          <button
            type="button"
            className="btn btn-quiet"
            onClick={() => void openExternalUrl(ed.downloadUrl)}
          >
            {t("下载")}
          </button>
        </div>
      </div>

      {isEditing && (
        <form
          className="sw-dep-manual"
          onSubmit={(e) => {
            e.preventDefault();
            onApplyPath(manualInput.trim());
          }}
        >
          <span className="input fill">
            <input
              type="text"
              placeholder={t("输入 {name} 可执行文件完整路径…", { name: ed.name })}
              value={manualInput}
              aria-label={t("{name} 可执行文件路径", { name: ed.name })}
              onChange={(e) => onManualInput(e.target.value)}
            />
          </span>
          <button type="submit" className="btn btn-secondary" disabled={busy || !manualInput.trim()}>
            {t("保存")}
          </button>
          <button type="button" className="btn btn-quiet" onClick={onCancelEdit}>
            {t("取消")}
          </button>
        </form>
      )}

      {job && (
        <div className="sw-dep-job">
          <div className="sw-dep-job-head">
            <span>
              {JOB_STATE_LABELS[job.state] ?? job.state}
              {job.state === "downloading" && job.percent != null
                ? ` ${t("{percent}（{done} / {total}）", {
                    percent: formatPercent(job.percent),
                    done: megabytes(job.bytesDone),
                    total: megabytesUnit(job.bytesTotal),
                  })}`
                : job.state === "extracting" && job.percent != null
                  ? ` ${formatPercent(job.percent)}`
                  : ""}
              {job.version ? ` · ${ed.name} ${job.version}` : ""}
            </span>
            {running && (
              <button type="button" className="btn btn-quiet" onClick={() => void cancelJob()}>
                {t("取消")}
              </button>
            )}
          </div>
          {running && (
            <div
              className="progress"
              role="progressbar"
              aria-valuenow={job.percent ?? undefined}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <i style={{ width: `${Math.min(100, job.percent ?? 20)}%` }} />
            </div>
          )}
          {(job.state === "error" || job.state === "done" || job.state === "cancelled") && job.message && (
            <div className={"sw-dep-job-msg" + (job.state === "error" ? " is-err" : "")}>{job.message}</div>
          )}
          {job.warning && <div className="sw-dep-job-msg is-err">{job.warning}</div>}
        </div>
      )}

      {expanded && (
        <div className="sw-dep-details">
          <div className="sw-detail-row">
            <span className="sw-detail-k">{t("用途")}</span>
            <span className="sw-detail-v">{ed.purpose}</span>
          </div>
          <div className="sw-detail-row">
            <span className="sw-detail-k">{t("版本要求")}</span>
            <span className="sw-detail-v">
              <span>
                {supported?.tested
                  ? t("实测范围 {tested}", { tested: series(supported.tested) })
                  : ed.recommended
                    ? t("推荐 {version}", { version: ed.recommended })
                    : "—"}
                {supported?.min ? ` · ${t("最低 {min}", { min: supported.min })}` : ""}
              </span>
              {supportLine && (
                <span className={supported?.state === "below_minimum" ? "sw-err-inline" : "dim"}>
                  {supportLine}
                </span>
              )}
            </span>
          </div>
          <div className="sw-detail-row">
            <span className="sw-detail-k">{t("检测来源")}</span>
            <div className="sw-detail-v">
              <div className="sw-inline-pair">
                <span>{SOURCE_LABELS[ed.source] ?? ed.source}</span>
                {ed.managed && <span className="tag">{t("应用托管安装")}</span>}
                {ed.savedPath && (
                  <button
                    type="button"
                    className="btn btn-quiet has-icon"
                    disabled={busy}
                    onClick={() => onApplyPath(null)}
                  >
                    <RotateCcw className="i sm" />
                    {t("恢复自动探测")}
                  </button>
                )}
              </div>
            </div>
          </div>
          {(update || check) && (
            <div className="sw-detail-row">
              <span className="sw-detail-k">{t("最新版本")}</span>
              <div className="sw-detail-v">
                <div className="sw-inline-pair">
                  <span className="mono">
                    {latest?.version ?? (check?.status === "manual" ? t("见启动器") : "—")}
                  </span>
                  {check?.stale && <span className="dim">{t("离线·上次结果")}</span>}
                  {check?.status === "manual" && (
                    <span className="dim">{check.note ?? t("请在 Epic Games Launcher 中检查更新")}</span>
                  )}
                  {check?.status === "unknown" && (
                    <span className="dim">
                      {check.note ?? t("尚未检查")}
                      {check.error ? t("（{error}）", { error: check.error }) : ""}
                    </span>
                  )}
                  {update?.state === "up_to_date" && <span className="dim">{t("已是最新版本")}</span>}
                </div>
                {(showInstall || beyondTested) && (
                  <div className="sw-expand-actions">
                    {showInstall && update && (
                      <button
                        type="button"
                        className="btn btn-secondary has-icon"
                        disabled={installBusy || running}
                        onClick={() => void triggerInstall(channel ?? "tested")}
                      >
                        <Download className="i sm" />
                        {installLabel}
                      </button>
                    )}
                    {beyondTested && latest && update?.action.type !== "open_launcher" && (
                      <button
                        type="button"
                        className="btn btn-quiet"
                        disabled={installBusy || running}
                        onClick={() => void triggerInstall("latest")}
                      >
                        {t("安装 {version}（未实测）", { version: latest.version })}
                      </button>
                    )}
                  </div>
                )}
                {managed && showInstall && !running && !job && (
                  <span className="dim">
                    {t("从官方下载便携包并校验和，安装到应用数据目录，不改动已有安装。")}
                  </span>
                )}
                {update && !managed && update.action.reason && showInstall && (
                  <span className="dim">{update.action.reason}</span>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function EnvironmentPane({
  status,
  loading = false,
  onRefresh,
}: {
  status: ProductionStatus | null;
  loading?: boolean;
  onRefresh: () => Promise<void>;
}) {
  const t = useT();
  const [busyKey, setBusyKey] = useState("");
  const [editingKind, setEditingKind] = useState<PublishTarget | null>(null);
  const [manualInput, setManualInput] = useState("");
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);
  const [updates, setUpdates] = useState<Record<PublishTarget, EditorUpdateStatus> | null>(null);
  const [checking, setChecking] = useState(false);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [webSessions, setWebSessions] = useState<Record<"tripo" | "meshy", ProviderSessionStatus | null>>({
    tripo: null,
    meshy: null,
  });
  const [clearingWeb, setClearingWeb] = useState<"tripo" | "meshy" | null>(null);
  const [confirmClearWeb, setConfirmClearWeb] = useState<"tripo" | "meshy" | null>(null);

  const refreshWebSessions = useCallback(async () => {
    const getSession = nativeStudio()?.getProviderSession;
    if (!getSession) {
      setWebSessions({ tripo: null, meshy: null });
      return;
    }
    const [tripo, meshy] = await Promise.all([
      getSession("tripo").catch(() => null),
      getSession("meshy").catch(() => null),
    ]);
    setWebSessions({ tripo, meshy });
  }, []);

  useEffect(() => {
    void refreshWebSessions();
    const onFocus = () => void refreshWebSessions();
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [refreshWebSessions]);

  async function handleOpenWebLogin(kind: "tripo" | "meshy") {
    try {
      await openProvider(kind);
      void refreshWebSessions();
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    }
  }

  async function handleClearWebSession(kind: "tripo" | "meshy", label: string) {
    const clearFn = nativeStudio()?.clearProviderSession;
    if (!clearFn) return;
    setClearingWeb(kind);
    setNotice(null);
    try {
      const next = await clearFn(kind);
      setWebSessions((prev) => ({ ...prev, [kind]: next }));
      setConfirmClearWeb(null);
      setNotice({ tone: "success", text: t("已清除 {provider} 网页登录状态", { provider: label }) });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setClearingWeb(null);
    }
  }

  const loadUpdates = useCallback(async (refresh: boolean) => {
    setChecking(true);
    try {
      setUpdates((await checkEditorUpdates(refresh)).editors);
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    void loadUpdates(false);
  }, [loadUpdates]);

  const afterInstall = useCallback(async () => {
    await onRefresh();
    await loadUpdates(false);
  }, [onRefresh, loadUpdates]);

  async function handlePickExe(kind: PublishTarget) {
    setNotice(null);
    const picked = await chooseEditorExe(kind);
    if (picked) {
      await applyPath(kind, picked);
      return;
    }
    setEditingKind(kind);
    setManualInput(status?.editors?.[kind]?.path ?? "");
  }

  async function applyPath(kind: PublishTarget, nextPath: string | null) {
    setBusyKey(kind);
    setNotice(null);
    try {
      await configureEditor(kind, nextPath);
      await onRefresh();
      setEditingKind(null);
      setManualInput("");
      setNotice({
        tone: "success",
        text: nextPath
          ? t("已保存 {editor} 路径并验证可用", { editor: kind.toUpperCase() })
          : t("已清除手动路径，恢复 {editor} 自动探测", { editor: kind.toUpperCase() }),
      });
    } catch (err) {
      setNotice({
        tone: "error",
        text: err instanceof Error ? err.message : t("保存编辑器路径失败"),
      });
    } finally {
      setBusyKey("");
    }
  }

  const editors = status?.editors;
  const blender = editors?.blender;
  const optionalEditors: EditorStatus[] = editors
    ? [editors.godot, editors.unity, editors.unreal].filter(Boolean)
    : [];
  const optionalReady = optionalEditors.filter((e) => e.available).length;

  const headState = !status
    ? t("检测中…")
    : [
        blender?.available
          ? t("Blender {version} 已就绪", { version: blender.versionNumber || blender.version || "" }).trim()
          : t("缺少 Blender"),
        optionalEditors.length > 0
          ? t("可选引擎 {ready}/{total}", { ready: optionalReady, total: optionalEditors.length })
          : "",
      ]
        .filter(Boolean)
        .join(" · ");

  const toggleRow = (id: string) => setExpanded((prev) => ({ ...prev, [id]: !prev[id] }));

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("运行环境")}
        state={headState}
        actions={
          <>
            <button
              type="button"
              className="btn btn-quiet"
              disabled={checking}
              title={t("从官方来源查询 Blender / Godot / Unity 最新版本")}
              onClick={() => void loadUpdates(true)}
            >
              {checking ? t("检查中…") : t("检查版本")}
            </button>
            <button
              type="button"
              className="btn btn-quiet has-icon"
              disabled={loading}
              onClick={() => {
                void onRefresh();
                void refreshWebSessions();
              }}
            >
              <RefreshCw className="i sm" />
              {loading ? t("检测中…") : t("重新检测")}
            </button>
          </>
        }
      />

      <div className="sw-pane-body">
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

        {blender && (
          <SettingsSection title={t("必需依赖")}>
            <div className="sw-list">
              <DependencyRow
                ed={blender}
                update={updates?.[blender.id]}
                expanded={Boolean(expanded[blender.id])}
                onToggle={() => toggleRow(blender.id)}
                busy={busyKey === blender.id}
                isEditing={editingKind === blender.id}
                manualInput={manualInput}
                onManualInput={setManualInput}
                onLocate={() => void handlePickExe(blender.id)}
                onApplyPath={(p) => void applyPath(blender.id, p)}
                onCancelEdit={() => setEditingKind(null)}
                onInstalled={afterInstall}
                onNotice={(tone, text) => setNotice({ tone, text })}
              />
            </div>
          </SettingsSection>
        )}

        {optionalEditors.length > 0 && (
          <SettingsSection title={t("可选依赖")}>
            <div className="sw-list">
              {optionalEditors.map((ed) => (
                <DependencyRow
                  key={ed.id}
                  ed={ed}
                  update={updates?.[ed.id]}
                  expanded={Boolean(expanded[ed.id])}
                  onToggle={() => toggleRow(ed.id)}
                  busy={busyKey === ed.id}
                  isEditing={editingKind === ed.id}
                  manualInput={manualInput}
                  onManualInput={setManualInput}
                  onLocate={() => void handlePickExe(ed.id)}
                  onApplyPath={(p) => void applyPath(ed.id, p)}
                  onCancelEdit={() => setEditingKind(null)}
                  onInstalled={afterInstall}
                  onNotice={(tone, text) => setNotice({ tone, text })}
                />
              ))}
            </div>
          </SettingsSection>
        )}

        <SettingsSection title={t("网页登录")}>
          <div className="sw-list">
            {(
              [
                { kind: "tripo", label: "Tripo" },
                { kind: "meshy", label: "Meshy" },
              ] as const
            ).map(({ kind, label }) => {
              const session = webSessions[kind];
              const isDesktop = Boolean(nativeStudio()?.getProviderSession);
              const canClear = Boolean(session?.hasSession && nativeStudio()?.clearProviderSession);
              const stateTitle = session ? session.storageDir || session.partition : undefined;
              return (
                <div key={kind} className="sw-list-row sw-weblogin-row" data-web-provider={kind}>
                  <div className="sw-list-main">
                    <div className="sw-weblogin-top">
                      <span className="sw-weblogin-name">{label}</span>
                      <span className="sw-status-inline" title={stateTitle}>
                        <span className={"dot " + (session?.hasSession ? "ok" : "")} aria-hidden="true" />
                        <span className="dim">
                          {session
                            ? session.hasSession
                              ? t("Cookie 已持久化（重启保留 · {count} 项）", { count: session.cookieCount })
                              : t("未登录（登录后自动持久化 Cookie）")
                            : isDesktop
                              ? t("检测中…")
                              : t("浏览器模式")}
                        </span>
                      </span>
                    </div>
                    {!isDesktop && (
                      <span className="sw-list-meta">
                        {t("点右侧按钮可打开官网手动导出 GLB；AI 自动驱动与持久化 Cookie 需在桌面客户端运行。")}
                      </span>
                    )}
                  </div>
                  <div className="sw-list-trail sw-weblogin-actions">
                    {confirmClearWeb === kind ? (
                      <InlineConfirm
                        message={t("清除后需重新登录 {provider} 网页。", { provider: label })}
                        confirmLabel={t("确认清除")}
                        busy={clearingWeb === kind}
                        onConfirm={() => void handleClearWebSession(kind, label)}
                        onCancel={() => setConfirmClearWeb(null)}
                      />
                    ) : (
                      <>
                        <button
                          type="button"
                          className="btn btn-quiet has-icon"
                          onClick={() => void handleOpenWebLogin(kind)}
                        >
                          <ExternalLink className="i sm" />
                          {session?.hasSession
                            ? t("重新登录")
                            : isDesktop
                              ? t("网页登录")
                              : t("打开网页")}
                        </button>
                        {canClear && (
                          <button
                            type="button"
                            className="btn sw-btn-danger-quiet"
                            disabled={clearingWeb === kind}
                            onClick={() => setConfirmClearWeb(kind)}
                          >
                            {clearingWeb === kind ? t("清除中…") : t("清除登录")}
                          </button>
                        )}
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </SettingsSection>

        <SettingsSection title={t("内置组件")}>
          <div className="sw-list">
            <div className="sw-list-row">
              <span className="sw-list-main">
                <span>{t("MediaPipe 姿态动捕与五官识别")}</span>
                {status?.videoMotion?.detail && (
                  <span className="sw-list-meta">{status.videoMotion.detail}</span>
                )}
              </span>
              <span className="sw-list-trail">
                <span className="sw-status-inline">
                  <span className={"dot " + (status?.videoMotion?.available === false ? "warn" : "ok")} aria-hidden="true" />
                  <span className="dim">{status?.videoMotion?.available === false ? t("未就绪") : t("已内置")}</span>
                </span>
              </span>
            </div>
            <div className="sw-list-row">
              <span className="sw-list-main">
                <span>{t("OpenCV 视频编码")}</span>
              </span>
              <span className="sw-list-trail">
                <span className="sw-status-inline">
                  <span className="dot ok" aria-hidden="true" />
                  <span className="dim">{t("已内置")}</span>
                </span>
              </span>
            </div>
            <div className="sw-list-row">
              <span className="sw-list-main">
                <span>{t("内置 Tripo / Meshy 浏览器")}</span>
              </span>
              <span className="sw-list-trail">
                <span className="sw-status-inline">
                  <span className="dot ok" aria-hidden="true" />
                  <span className="dim">{t("已内置")}</span>
                </span>
              </span>
            </div>
          </div>
        </SettingsSection>

        {status && status.damagedRecords.length > 0 && (
          <SettingsSection title={t("已损坏的本地记录")}>
            <p className="sw-row-help">{t("这些文件无法读取，对应的记录没有出现在列表里，其他内容不受影响。修好或删除文件后点「重新检测」。")}</p>
            <div className="sw-skill-failures">
              {status.damagedRecords.map((record) => (
                <div key={record.path} className="sw-err-inline">
                  <span className="mono">{record.path}</span>
                  <br />
                  {record.detail}
                </div>
              ))}
            </div>
          </SettingsSection>
        )}
      </div>
    </div>
  );
}

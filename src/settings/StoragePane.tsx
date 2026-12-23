import { useCallback, useEffect, useState } from "react";
import { FolderOpen, RefreshCw, Trash2 } from "lucide-react";
import {
  clearStorageCache,
  fetchStorageInfo,
  nativeStudio,
  type StorageConsumer,
  type StorageInfo,
  type StorageMoveProgress,
  type StorageTask,
} from "../coreApi";
import { formatNumber, useT } from "../i18n";
import {
  MiddleTruncate,
  PaneHead,
  SettingsNotice,
  SettingsRow,
  SettingsSection,
  type NoticeTone,
} from "./shared";

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  const digits = idx <= 1 ? 0 : 1;
  return `${formatNumber(value, { maximumFractionDigits: digits, minimumFractionDigits: digits > 0 && value < 10 ? 1 : 0 })} ${units[idx]}`;
}

export default function StoragePane({
  onBlockingChange,
}: {
  onBlockingChange?: (blocking: boolean) => void;
}) {
  const t = useT();
  const [info, setInfo] = useState<StorageInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [clearing, setClearing] = useState(false);
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);
  const [blockedTasks, setBlockedTasks] = useState<StorageTask[]>([]);
  const [pendingTarget, setPendingTarget] = useState<{ path: string; freeBytes: number | null } | null>(null);
  const [moveProgress, setMoveProgress] = useState<StorageMoveProgress | null>(null);
  const [cancelling, setCancelling] = useState(false);

  const storageBridge = nativeStudio()?.storage;

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const next = await fetchStorageInfo();
      setInfo(next);
      setBlockedTasks(next.activeTasks ?? []);
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    const blocking = Boolean(moveProgress && !["done", "error"].includes(moveProgress.phase));
    onBlockingChange?.(blocking);
    return () => onBlockingChange?.(false);
  }, [moveProgress, onBlockingChange]);

  useEffect(() => {
    if (!storageBridge?.onMoveProgress) return;
    return storageBridge.onMoveProgress((ev) => {
      setMoveProgress(ev);
    });
  }, [storageBridge]);

  async function openFolder() {
    if (!storageBridge?.openFolder) return;
    try {
      await storageBridge.openFolder();
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    }
  }

  async function chooseNewLocation() {
    if (!storageBridge?.chooseFolder) return;
    setNotice(null);
    setPendingTarget(null);
    try {
      const result = await storageBridge.chooseFolder();
      if (result.blocked) {
        setBlockedTasks(result.activeTasks ?? []);
        setNotice({
          tone: "warning",
          text: result.message || t("当前有任务正在运行，请等待或停止后再更改资产库位置。"),
        });
        return;
      }
      setBlockedTasks([]);
      if (result.canceled) return;
      if (!result.validation?.ok || !result.path) {
        setNotice({
          tone: "error",
          text: result.validation?.message || result.message || t("所选文件夹不可用。"),
        });
        return;
      }
      setPendingTarget({
        path: result.path,
        freeBytes: result.validation.freeBytes ?? null,
      });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    }
  }

  async function confirmMove() {
    if (!storageBridge?.move || !pendingTarget) return;
    setNotice(null);
    setCancelling(false);
    setMoveProgress({
      phase: "stopping",
      copiedBytes: 0,
      totalBytes: info?.totalBytes ?? 0,
      copiedFiles: 0,
      totalFiles: 0,
      currentFile: "",
      canCancel: true,
    });
    try {
      const res = await storageBridge.move(pendingTarget.path);
      if (res.ok) {
        setPendingTarget(null);
        setMoveProgress(null);
        setNotice({
          tone: res.warning ? "warning" : "success",
          text: res.warning || t("资产库已迁移至新位置并恢复本地服务。"),
        });
        await refresh();
      } else {
        setMoveProgress(null);
        if (res.activeTasks?.length) setBlockedTasks(res.activeTasks);
        setNotice({
          tone: res.code === "MOVE_CANCELLED" ? "info" : "error",
          text: res.message || t("更改资产库位置失败，原资产库保持不变。"),
        });
        await refresh();
      }
    } catch (err) {
      setMoveProgress(null);
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
      await refresh();
    } finally {
      setCancelling(false);
    }
  }

  async function cancelMove() {
    if (!storageBridge?.cancelMove || !moveProgress?.canCancel) return;
    setCancelling(true);
    try {
      await storageBridge.cancelMove();
    } catch (err) {
      setCancelling(false);
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    }
  }

  async function handleClearCache() {
    setClearing(true);
    setNotice(null);
    try {
      const res = await clearStorageCache();
      setInfo(res.storage);
      setBlockedTasks(res.storage.activeTasks ?? []);
      if (res.errors) {
        setNotice({
          tone: "error",
          text: t("已释放 {size}，有 {n} 处没有清理：{details}", { size: formatBytes(res.freedBytes), n: res.errors.length, details: res.errors.join("; ") }),
        });
      } else if (res.skipped.length > 0) {
        setNotice({
          tone: "info",
          text: t("已清理缓存，释放 {size}（有任务运行，已跳过暂存目录）。", { size: formatBytes(res.freedBytes) }),
        });
      } else {
        setNotice({
          tone: "success",
          text: t("已清理缓存，释放 {size}。", { size: formatBytes(res.freedBytes) }),
        });
      }
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setClearing(false);
    }
  }

  function consumerLabel(id: StorageConsumer["id"]): string {
    switch (id) {
      case "assets":
        return t("资产文件");
      case "exports":
        return t("导出与交付");
      case "presets":
        return t("已下载预设");
      case "editors":
        return t("托管编辑器");
      case "caches":
        return t("缓存");
    }
  }

  function phaseLabel(phase: StorageMoveProgress["phase"]): string {
    switch (phase) {
      case "stopping":
        return t("正在停止本地服务…");
      case "copying":
        return t("正在复制资产库文件…");
      case "verifying":
        return t("正在校验文件数量、大小与 SQLite 数据库…");
      case "deleting":
        return t("正在移除原资产库目录…");
      case "starting":
        return t("正在新位置启动本地服务…");
      case "done":
        return t("迁移完成");
      case "error":
        return t("迁移失败");
    }
  }

  const sortedConsumers = [...(info?.consumers ?? [])].sort((a, b) => b.bytes - a.bytes);
  const maxConsumerBytes = Math.max(1, ...sortedConsumers.map((c) => c.bytes));
  const cacheConsumer = info?.consumers.find((c) => c.id === "caches");
  const headState = info
    ? t("已用 {used} · 磁盘可用 {free}", { used: formatBytes(info.totalBytes), free: formatBytes(info.freeBytes) })
    : loading
      ? t("正在统计存储空间…")
      : undefined;

  const isMoving = Boolean(moveProgress && !["done", "error"].includes(moveProgress.phase));
  const movePercent =
    moveProgress && moveProgress.totalBytes > 0
      ? Math.min(100, Math.round((moveProgress.copiedBytes / moveProgress.totalBytes) * 100))
      : moveProgress?.phase === "deleting" || moveProgress?.phase === "starting" || moveProgress?.phase === "verifying"
        ? 100
        : 0;

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("存储")}
        state={headState}
        actions={
          <button
            type="button"
            className="btn btn-quiet has-icon"
            disabled={loading || isMoving}
            onClick={() => void refresh()}
          >
            <RefreshCw className="i sm" />
            {t("刷新")}
          </button>
        }
      />

      <div className="sw-pane-body">
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

        {blockedTasks.length > 0 && (
          <div className="sw-storage-blocked" role="status">
            <div className="sw-storage-blocked-title">
              {t("以下任务正在运行，完成后才可更改资产库位置：")}
            </div>
            <ul className="sw-storage-task-list">
              {blockedTasks.map((task) => (
                <li key={`${task.kind}-${task.id}`} className="sw-storage-task-item">
                  <span>{task.label}</span>
                  <span className="mono dim">{task.id}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <SettingsSection title={t("资产库")}>
          <SettingsRow label={t("位置")} top>
            {info ? (
              <div className="sw-storage-path-line">
                <MiddleTruncate
                  value={info.path}
                  copyLabel={t("复制路径")}
                  onCopied={() => setNotice({ tone: "success", text: t("已复制资产库路径") })}
                  className="sw-storage-path"
                />
                {storageBridge && (
                  <button
                    type="button"
                    className="btn btn-quiet has-icon"
                    disabled={isMoving}
                    onClick={() => void openFolder()}
                  >
                    <FolderOpen className="i sm" />
                    {t("在文件管理器中打开")}
                  </button>
                )}
              </div>
            ) : (
              <span className="dim">{t("加载中…")}</span>
            )}
          </SettingsRow>

          <SettingsRow label={t("资产库大小")}>
            <span className="num">{info ? formatBytes(info.totalBytes) : "—"}</span>
          </SettingsRow>

          <SettingsRow label={t("磁盘可用空间")}>
            <span className="num">{info ? formatBytes(info.freeBytes) : "—"}</span>
          </SettingsRow>

          <SettingsRow
            label={t("更改位置")}
            top={Boolean(pendingTarget)}
            help={
              !storageBridge
                ? t("仅桌面版支持迁移资产库；开发模式下使用环境变量或项目缓存目录。")
                : t("同盘迁移会直接重命名目录；跨盘迁移会先复制并校验文件与数据库，确认无误后再移除旧目录。")
            }
          >
            {!pendingTarget ? (
              <button
                type="button"
                className="btn btn-secondary"
                disabled={!storageBridge || isMoving || loading}
                onClick={() => void chooseNewLocation()}
              >
                {t("更改位置…")}
              </button>
            ) : (
              <div className="sw-storage-confirm-row" role="group" aria-label={t("确认迁移资产库")}>
                <div className="sw-storage-confirm-text">
                  <div>
                    {t("将迁移 {size} 数据，迁移期间应用将暂时不可用。", {
                      size: formatBytes(info?.totalBytes ?? 0),
                    })}
                  </div>
                  <div className="sw-storage-confirm-paths">
                    <span className="dim">{t("从")}</span>
                    <span className="mono sw-storage-confirm-path" title={info?.path}>
                      {info?.path}
                    </span>
                    <span className="dim">{t("到")}</span>
                    <span className="mono sw-storage-confirm-path" title={pendingTarget.path}>
                      {pendingTarget.path}
                    </span>
                  </div>
                </div>
                <div className="sw-storage-confirm-actions">
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={isMoving}
                    onClick={() => void confirmMove()}
                  >
                    {t("开始迁移")}
                  </button>
                  <button
                    type="button"
                    className="btn btn-quiet"
                    disabled={isMoving}
                    onClick={() => setPendingTarget(null)}
                  >
                    {t("取消")}
                  </button>
                </div>
              </div>
            )}
          </SettingsRow>
        </SettingsSection>

        <SettingsSection
          title={t("空间占用")}
          actions={
            <button
              type="button"
              className="btn btn-quiet has-icon"
              disabled={clearing || isMoving || !cacheConsumer || cacheConsumer.bytes === 0}
              onClick={() => void handleClearCache()}
            >
              <Trash2 className="i sm" />
              {clearing ? t("正在清理…") : t("清理缓存")}
            </button>
          }
        >
          {sortedConsumers.map((item) => {
            const pct = item.bytes > 0 ? Math.max(2, Math.round((item.bytes / maxConsumerBytes) * 100)) : 0;
            const isCache = item.id === "caches";
            return (
              <SettingsRow
                key={item.id}
                label={consumerLabel(item.id)}
                top={isCache}
                help={
                  isCache
                    ? t("仅清理可重建缓存与临时目录（{folders}），不会删除任何已入库资产、场景、导出文件或已下载预设。", {
                        folders: (info?.cacheFolders ?? []).join(" / "),
                      })
                    : undefined
                }
              >
                <div className="sw-storage-bar-row">
                  <div className="sw-storage-bar" aria-hidden="true">
                    <i style={{ width: `${pct}%` }} />
                  </div>
                  <span className="num sw-storage-size">{formatBytes(item.bytes)}</span>
                </div>
              </SettingsRow>
            );
          })}
        </SettingsSection>
      </div>

      {isMoving && moveProgress && (
        <div className="sw-storage-sheet-layer" role="alertdialog" aria-modal="true" aria-label={t("正在更改资产库位置")}>
          <div className="sw-storage-sheet-scrim" aria-hidden="true" />
          <div className="sw-storage-sheet">
            <h3 className="sw-storage-sheet-title">{t("正在更改资产库位置")}</h3>
            <p className="sw-storage-sheet-phase">{phaseLabel(moveProgress.phase)}</p>
            <div
              className="progress sw-storage-progress"
              role="progressbar"
              aria-valuenow={movePercent}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <i style={{ width: `${movePercent}%` }} />
            </div>
            <div className="sw-storage-sheet-stats">
              <span className="num">
                {moveProgress.totalBytes > 0
                  ? `${formatBytes(moveProgress.copiedBytes)} / ${formatBytes(moveProgress.totalBytes)}`
                  : "—"}
              </span>
              {moveProgress.totalFiles > 0 && (
                <span className="num dim">
                  {t("{copied} / {total} 个文件", {
                    copied: moveProgress.copiedFiles,
                    total: moveProgress.totalFiles,
                  })}
                </span>
              )}
            </div>
            <div className="sw-storage-sheet-file mono trunc" title={moveProgress.currentFile}>
              {moveProgress.currentFile || "\u00A0"}
            </div>
            <div className="sw-storage-sheet-foot">
              {moveProgress.canCancel ? (
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={cancelling}
                  onClick={() => void cancelMove()}
                >
                  {cancelling ? t("正在取消…") : t("取消迁移")}
                </button>
              ) : (
                <span className="sw-storage-sheet-lock">
                  {t("新资产库已校验并生效，正在收尾，此阶段不可取消。")}
                </span>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

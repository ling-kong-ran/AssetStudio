import { useEffect, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import { nativeStudio, type UpdateState } from "../coreApi";
import { formatDate, formatPercent, t, useT } from "../i18n";
import {
  PaneHead,
  SettingsNotice,
  SettingsRow,
  SettingsSection,
  type NoticeTone,
} from "./shared";

const STATUS_TEXT: Record<string, string> = {
  get development() { return t("开发模式（打包为桌面安装包后启用自动更新）"); },
  get unconfigured() { return t("未配置更新源地址"); },
  get "up-to-date"() { return t("已是最新版本"); },
  get checking() { return t("正在检查更新…"); },
  get available() { return t("发现新版本，正在准备下载…"); },
  get downloading() { return t("正在下载安装包…"); },
  get ready() { return t("新版本已就绪，点击重启安装"); },
  get error() { return t("更新检查失败"); },
};

export default function UpdatesPane({
  updateState,
  onUpdateState,
}: {
  updateState: UpdateState | null;
  onUpdateState: (s: UpdateState | null) => void;
}) {
  const t = useT();
  const [feedUrl, setFeedUrl] = useState(updateState?.url ?? "");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);

  useEffect(() => {
    setFeedUrl(updateState?.url ?? "");
  }, [updateState?.url]);

  async function saveFeed(e: React.FormEvent) {
    e.preventDefault();
    const updates = nativeStudio()?.updates;
    if (!updates) return;
    setBusy(true);
    setNotice(null);
    try {
      const next = await updates.configure(feedUrl.trim() || null);
      onUpdateState(next);
      setNotice({ tone: "success", text: t("更新地址已保存") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  }

  async function checkNow() {
    const updates = nativeStudio()?.updates;
    if (!updates) return;
    setBusy(true);
    setNotice(null);
    try {
      const next = await updates.check();
      onUpdateState(next);
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  }

  async function installNow() {
    const updates = nativeStudio()?.updates;
    if (!updates) return;
    try {
      await updates.install();
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    }
  }

  const dotClass =
    updateState?.status === "up-to-date"
      ? "ok"
      : updateState?.status === "error"
        ? "bad"
        : updateState?.status === "available" || updateState?.status === "ready" || updateState?.status === "downloading"
          ? "tally"
          : "";

  const headState = updateState
    ? `v${updateState.installedVersion} · ${STATUS_TEXT[updateState.status] || updateState.status}`
    : t("浏览器模式");

  const hasInstallable = updateState?.status === "ready";
  const lastChecked = updateState?.lastCheckedAt
    ? formatDate(new Date(updateState.lastCheckedAt), { dateStyle: "medium", timeStyle: "short" })
    : t("尚未检查");

  return (
    <div className="sw-pane">
      <PaneHead title={t("更新")} state={headState} />

      <div className="sw-pane-body">
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

        {updateState ? (
          <SettingsSection title={t("应用版本")}>
            <SettingsRow label={t("当前版本")}>
              <span className="mono">v{updateState.installedVersion}</span>
            </SettingsRow>

            <SettingsRow label={t("更新状态")} top={updateState.status === "downloading" || Boolean(updateState.error)}>
              <div className="sw-update-state">
                <span className="sw-status-inline">
                  <span className={"dot " + dotClass} aria-hidden="true" />
                  <span>{STATUS_TEXT[updateState.status] || updateState.status}</span>
                  {updateState.version && (
                    <span className="mono dim">v{updateState.version}</span>
                  )}
                  {typeof updateState.percent === "number" && (
                    <span className="num dim">{formatPercent(updateState.percent)}</span>
                  )}
                </span>
                {updateState.status === "downloading" && (
                  <div
                    className="progress"
                    role="progressbar"
                    aria-valuenow={updateState.percent ?? undefined}
                    aria-valuemin={0}
                    aria-valuemax={100}
                  >
                    <i style={{ width: `${Math.min(100, updateState.percent ?? 0)}%` }} />
                  </div>
                )}
                {updateState.error && <div className="sw-err-inline">{updateState.error}</div>}
              </div>
            </SettingsRow>

            <SettingsRow label={t("上次检查")}>
              <span className="dim">{lastChecked}</span>
            </SettingsRow>

            <SettingsRow label={t("更新渠道")} top>
              <form className="sw-expand-line fill" onSubmit={saveFeed}>
                <span className="input fill">
                  <input
                    type="text"
                    aria-label={t("更新源 HTTPS 地址")}
                    placeholder="https://your-release-host.example/assetstudio"
                    value={feedUrl}
                    spellCheck={false}
                    onChange={(e) => setFeedUrl(e.target.value)}
                  />
                </span>
                <button type="submit" className="btn btn-quiet" disabled={busy}>
                  {t("保存")}
                </button>
              </form>
            </SettingsRow>

            <SettingsRow
              label={t("检查更新")}
              help={t("支持 Windows 安装包、macOS 已签名版与 Linux AppImage，更新时保留全部用户资产与版本记录。")}
            >
              <button
                type="button"
                className="btn btn-quiet has-icon"
                disabled={busy || updateState.status === "checking" || !updateState.supported || !updateState.url}
                onClick={() => void checkNow()}
              >
                <RefreshCw className="i sm" />
                {updateState.status === "checking" ? t("正在检查更新…") : t("检查更新")}
              </button>
            </SettingsRow>
          </SettingsSection>
        ) : (
          <SettingsSection title={t("应用版本")}>
            <SettingsRow label={t("运行模式")}>
              <span>{t("浏览器开发模式")}</span>
            </SettingsRow>
            <SettingsRow
              label={t("自动更新")}
              help={t("支持 Windows 安装包、macOS 已签名版与 Linux AppImage：桌面安装版可配置 HTTPS 更新源、自动检查下载并一键重启安装，保留全部用户资产与版本记录。")}
            >
              <span className="dim">{t("仅打包桌面版可用")}</span>
            </SettingsRow>
          </SettingsSection>
        )}
      </div>

      {hasInstallable && (
        <div className="sw-pane-foot">
          <button
            type="button"
            className="btn btn-primary has-icon"
            onClick={() => void installNow()}
          >
            <Download className="i sm" />
            {t("重启并安装更新")}
          </button>
        </div>
      )}
    </div>
  );
}

import { useCallback, useEffect, useState } from "react";
import { FolderOpen } from "lucide-react";
import { apiJson, post } from "../coreApi";
import { formatDate, useT } from "../i18n";
import { MiddleTruncate, SettingsNotice, SettingsSection } from "./shared";

type EngineFolder = { path: string; lastUsed: number };
type FolderList = { folders: EngineFolder[] };

// The daemon keeps up to 64; the page it sits on has other content, so only the latest few show at first.
const COLLAPSED_ROWS = 4;

/** Engine project folders an agent may publish into: the ones the user picked in the model studio. */
export default function EngineFoldersSection() {
  const t = useT();
  const [folders, setFolders] = useState<EngineFolder[] | null>(null);
  const [busy, setBusy] = useState("");
  const [failed, setFailed] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const load = useCallback(() => {
    apiJson<FolderList>("/production/agent-model/engine-folders")
      .then((res) => {
        setFolders(res.folders);
        setFailed(false);
      })
      .catch(() => setFailed(true));
  }, []);

  useEffect(load, [load]);

  async function remove(path: string) {
    setBusy(path);
    try {
      const res = await apiJson<FolderList>("/production/agent-model/engine-folders/remove", post({ path }));
      setFolders(res.folders);
      setFailed(false);
    } catch {
      setFailed(true);
    } finally {
      setBusy("");
    }
  }

  return (
    <SettingsSection title={t("Agent 可发布的引擎工程目录")} count={folders ? folders.length : undefined}>
      <p className="sw-sec-note">
        {t("这里是你在模型工作台选过的引擎工程目录，Agent 只能把模型发布到其中；移除后，Agent 再往该目录发布会被拒绝。")}
      </p>
      {failed && <SettingsNotice tone="error" text={t("无法读取或更新工程目录列表")} />}
      <div className="sw-list" data-testid="engine-folders" aria-label={t("Agent 可发布的引擎工程目录")}>
        {folders !== null && folders.length === 0 && (
          <div className="sw-empty-line" data-testid="engine-folders-empty">{t("还没有记住任何工程目录")}</div>
        )}
        {(expanded ? folders ?? [] : (folders ?? []).slice(0, COLLAPSED_ROWS)).map((f) => (
          <div key={f.path} className="sw-list-row" data-testid="engine-folder-row">
            <FolderOpen className="i sm sw-row-ico" aria-hidden="true" />
            <span className="sw-list-main sw-folder-main">
              <MiddleTruncate value={f.path} />
              <span className="sw-list-meta">
                {t("最近使用 {date}", { date: formatDate(f.lastUsed * 1000, { dateStyle: "medium", timeStyle: "short" }) })}
              </span>
            </span>
            <span className="sw-list-trail">
              <button
                type="button"
                className="btn sw-btn-danger-quiet"
                disabled={busy === f.path}
                aria-label={t("移除目录 {path}", { path: f.path })}
                onClick={() => void remove(f.path)}
              >
                {t("移除")}
              </button>
            </span>
          </div>
        ))}
      </div>
      {folders !== null && folders.length > COLLAPSED_ROWS && (
        <button
          type="button"
          className="btn btn-quiet sw-folder-toggle"
          aria-expanded={expanded}
          data-testid="engine-folders-toggle"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? t("收起") : t("显示全部 {count} 个目录", { count: String(folders.length) })}
        </button>
      )}
    </SettingsSection>
  );
}

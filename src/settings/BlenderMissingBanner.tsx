import { useState } from "react";
import { AlertTriangle, Download, FolderSearch, RefreshCw } from "lucide-react";
import {
  chooseEditorExe,
  configureEditor,
  openExternalUrl,
  type ProductionStatus,
} from "../coreApi";
import { useT } from "../i18n";

export interface BlenderMissingBannerProps {
  status: ProductionStatus | null;
  onRefresh: () => Promise<void>;
  onOpenModal: () => void;
}

export function BlenderMissingBanner({
  status,
  onRefresh,
  onOpenModal,
}: BlenderMissingBannerProps) {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const blender = status?.editors?.blender;
  if (!blender || blender.available) return null;

  async function quickLocate() {
    const picked = await chooseEditorExe("blender");
    if (!picked) {
      onOpenModal();
      return;
    }
    setBusy(true);
    setErrorText(null);
    try {
      await configureEditor("blender", picked);
      await onRefresh();
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="env-missing-banner" role="alert">
      <div className="env-missing-text">
        <AlertTriangle size={14} />
        <span>
          <strong>{t("未检测到本地 Blender")}</strong>
          {t("：四边面重拓扑、AI 五官布线、PBR 烘焙、减面 LOD 与骨架体检需要 Blender 4.2+（免费开源，装完即用）。")}
          {errorText ? ` ${errorText}` : ""}
        </span>
      </div>
      <div className="env-missing-actions">
        <button
          type="button"
          className="primary"
          onClick={() => void openExternalUrl(blender.downloadUrl)}
        >
          <Download size={12} /> {t("免费下载 Blender")}
        </button>
        <button type="button" disabled={busy} onClick={() => void quickLocate()}>
          <FolderSearch size={12} /> {busy ? t("校验中…") : t("定位 {file}", { file: "blender.exe" })}
        </button>
        <button type="button" onClick={() => void onRefresh()}>
          <RefreshCw size={12} /> {t("重新检测")}
        </button>
        <button type="button" onClick={onOpenModal}>
          {t("环境详情")}
        </button>
      </div>
    </div>
  );
}

import { formatList, t, useT } from "../i18n";
import { openAccountDialog } from "../presets";
import type { SettingsPaneId } from "../settings/SettingsWindow";

const openSettings = (pane: SettingsPaneId) => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane } }));

/** What has to be set up before a workflow can run, by the names of core_daemon/mcp_workflows.py (`environment`), and where that is done. */
const NEEDS: Record<string, { label: () => string; open?: () => void }> = {
  agentCli: { label: () => t("一个 Agent 程序"), open: () => openSettings("ai") },
  dialogueModel: { label: () => t("对话模型"), open: () => openSettings("ai") },
  imageChannel: { label: () => t("生图渠道"), open: () => openSettings("ai") },
  imageChannelShape: { label: () => t("能画指定画幅的生图渠道"), open: () => openSettings("ai") },
  imageChannelClear: { label: () => t("能画透明背景的生图渠道"), open: () => openSettings("ai") },
  modelWebsites: { label: () => t("登录好的建模网站"), open: () => openSettings("approvals") },
  blender: { label: () => t("Blender"), open: () => openSettings("env") },
  appWindow: { label: () => t("开着的 AssetStudio 窗口") },
  signedIn: { label: () => t("登录账号"), open: openAccountDialog },
};

/** One thing of a group of which any one will do is enough. A name the page does not know is shown as it is. */
export const needLabel = (group: string[]): string => formatList(group.map((name) => NEEDS[name]?.label() ?? name), "disjunction");

export interface Gap { anyOf: string[]; detail: string }

/** What is missing for a start, each with the way to its setting. */
export function GapList({ gaps }: { gaps: Gap[] }) {
  const t = useT();
  return (
    <ul className="wf-gaps">
      {gaps.map((gap) => {
        const open = gap.anyOf.map((name) => NEEDS[name]?.open).find(Boolean);
        return (
          <li key={gap.anyOf.join()} title={gap.detail}>
            <span>{needLabel(gap.anyOf)}</span>
            {open && <button type="button" className="btn btn-secondary" onClick={open}>{t("去设置")}</button>}
          </li>
        );
      })}
    </ul>
  );
}

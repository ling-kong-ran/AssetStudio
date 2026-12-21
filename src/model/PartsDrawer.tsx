import type { ReactNode } from "react";
import { useT } from "../i18n";

/**
 * The Agent tasks tab inside the unified 建模任务 drawer:
 * shows active concept draft reviews and running/historical Agent modeling & part-splitting jobs.
 * Concept image upload and modeling triggers live exclusively in the bottom Composer.
 */
export default function PartsDrawerBody({
  agentAvailable,
  review,
  jobs,
}: {
  agentAvailable: boolean;
  review: ReactNode;
  jobs: ReactNode;
}) {
  const t = useT();
  return (
    <div className="drawer-body parts-drawer">
      {!agentAvailable && (
        <p className="drawer-note">{t("需要本机安装主流 Agent 命令行或配置自定义 CLI，也可直接调用 MCP。")}</p>
      )}
      {review}
      {jobs}
    </div>
  );
}

import { createContext, useContext } from "react";
import { useT } from "./i18n";

export interface LicenceContextValue {
  commercial: boolean;
  openPlans: () => void;
}

export const LicenceContext = createContext<LicenceContextValue>({
  commercial: false,
  openPlans: () => {
    window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "plans" } }));
  },
});

export function useLicence(): LicenceContextValue {
  return useContext(LicenceContext);
}

export function LicenceNoticeLine({
  commercial,
  onOpenPlans,
  className,
}: {
  commercial?: boolean;
  onOpenPlans?: () => void;
  className?: string;
}) {
  const t = useT();
  const ctx = useLicence();
  const isCommercial = commercial ?? ctx.commercial;
  const openPlans = onOpenPlans ?? ctx.openPlans;
  if (isCommercial) return null;
  return (
    <div
      className={"as-licence-line" + (className ? " " + className : "")}
      title={t("购买商业授权后重新导出，导出文件将写入商业授权标记。")}
    >
      <span>{t("免费版导出仅限非商业使用")}</span>
      <button type="button" className="as-licence-link" onClick={openPlans}>
        {t("查看方案")}
      </button>
    </div>
  );
}

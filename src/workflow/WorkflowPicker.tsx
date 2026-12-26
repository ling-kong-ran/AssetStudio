import { ChevronDown } from "lucide-react";
import { useT } from "../i18n";
import type { WorkflowChoice, WorkflowOffer } from "./definitions";

/** Which workflow a workshop's box starts. There is nothing to pick while the workshop has only one. */
export default function WorkflowPicker({ choice, disabled }: { choice: WorkflowChoice; disabled?: boolean }) {
  const t = useT();
  const { offered, chosen, error } = choice;
  const shown = offered.find((o) => o.id === chosen);
  const named = (o: WorkflowOffer) => (o.paid ? t("{name} · {price} 点", { name: o.label, price: o.paid.price }) : o.label);
  const pick = offered.length > 1 || (offered.length > 0 && !shown);
  if (!pick && !error) return null;
  return (
    <span className="wf-flow">
      {pick && (
        <label className={"input select" + (disabled ? " is-disabled" : "")} title={shown?.summary || t("用哪种工作流来做")}>
          <span className="sel-val" title={shown?.label}>{shown?.label ?? t("选择工作流")}</span>
          {shown?.paid && <span className="wf-flow-price">{t("{price} 点", { price: shown.paid.price })}</span>}
          <ChevronDown className="i chev" aria-hidden="true" />
          <select aria-label={t("工作流")} value={chosen ?? ""} disabled={disabled} onChange={(e) => choice.choose(e.target.value)}>
            {!shown && <option value="" disabled>{t("选择工作流")}</option>}
            {offered.map((o) => <option key={o.id} value={o.id}>{named(o)}</option>)}
          </select>
        </label>
      )}
      {error && <span className="tag bad" role="alert" title={error}>{t("工作流没有读到")}</span>}
    </span>
  );
}

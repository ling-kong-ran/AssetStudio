import { ChevronDown } from "lucide-react";
import { useT } from "../i18n";
import { paidBlock, useWorkflowChoice, type WorkflowChoice } from "./definitions";
import { requestWorkflowChart } from "./open";
import type { WorkflowDomain, WorkflowStarts } from "./types";

/** Which workflow a workshop's box or button starts. There is nothing to pick while there is only one. */
export function WorkflowSelect({ choice, disabled }: { choice: WorkflowChoice; disabled?: boolean }) {
  const t = useT();
  const { offered, chosen, error } = choice;
  const shown = offered.find((o) => o.id === chosen);
  const block = shown?.paid && paidBlock(shown.paid);
  const pick = offered.length > 1 || (offered.length > 0 && !shown);
  if (!pick && !error && !block) return null;
  return (
    <span className="wf-flow">
      {pick && (
        <label className={"input select" + (disabled ? " is-disabled" : "")} title={shown?.summary || t("用哪种工作流来做")}>
          <span className="sel-val">{shown?.label ?? t("选择工作流")}</span>
          <ChevronDown className="i chev" aria-hidden="true" />
          <select aria-label={t("工作流")} value={chosen ?? ""} disabled={disabled} onChange={(e) => choice.choose(e.target.value)}>
            {!shown && <option value="" disabled>{t("选择工作流")}</option>}
            {offered.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
        </label>
      )}
      {error && <span className="tag bad" role="alert" title={error}>{t("工作流没有读到")}</span>}
      {block && <button type="button" className="tag warn wf-blocked" title={block.hint} onClick={() => requestWorkflowChart({ domain: shown.domain, workflow: shown.id })}>{block.label}</button>}
    </span>
  );
}

/** The picker by itself, beside a button that starts through `chosenWorkflow(domain, starts)`. */
export default function WorkflowPicker({ domain, starts, disabled }: { domain: WorkflowDomain; starts: WorkflowStarts; disabled?: boolean }) {
  return <WorkflowSelect choice={useWorkflowChoice(domain, starts)} disabled={disabled} />;
}

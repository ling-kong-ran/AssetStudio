import { useCallback, useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { useT } from "../i18n";
import { openAccountDialog, openPlansDialog, presetErrorText, PresetPrice, unlockPreset } from "../presets";
import { loadPaid, paidBlock, TO_AGENT, useWorkflowChoice, type WorkflowChoice, type WorkflowOffer } from "./definitions";
import { Popover } from "./Popover";
import type { PaidWorkflow, WorkflowDomain, WorkflowStarts } from "./types";

/** Which workflow a workshop's box or button starts. Shows nothing while there is nothing to choose between. */
export function WorkflowSelect({ choice, agent = false, disabled }: { choice: WorkflowChoice; agent?: boolean; disabled?: boolean }) {
  const t = useT();
  const host = useRef<HTMLSpanElement>(null);
  const [about, setAbout] = useState<{ id: string; anchor: DOMRect } | null>(null);
  const close = useCallback(() => setAbout(null), []);
  const options: WorkflowOffer[] = [
    ...(agent ? [{ id: TO_AGENT, label: t("交给 Agent"), summary: "", default: false }] : []),
    ...choice.offered,
  ];
  if (choice.error) return <span className="tag bad" role="alert" title={choice.error}>{t("工作流没有读到")}</span>;
  const paidFailed = choice.paidError && <span className="tag warn" role="alert" title={choice.paidError}>{t("付费工作流没有读到")}</span>;
  if (options.length < 2) return paidFailed || null;
  const shown = options.find((o) => o.id === choice.chosen);
  const block = shown?.paid && paidBlock(shown.paid);
  const open = (id: string) => { if (host.current) setAbout({ id, anchor: host.current.getBoundingClientRect() }); };
  const told = about && options.find((o) => o.id === about.id);
  return (
    <span className="wf-flow" ref={host}>
      <label className={"input select" + (disabled ? " is-disabled" : "")} title={shown?.summary || t("用哪种工作流来做")}>
        <span className="sel-val">{shown?.label ?? t("选择工作流")}</span>
        <ChevronDown className="i chev" aria-hidden="true" />
        <select aria-label={t("工作流")} value={choice.chosen ?? ""} disabled={disabled} onChange={(e) => {
          const next = options.find((o) => o.id === e.target.value)!;
          // One that cannot be used yet is described, with the way to get it; what was picked before stays.
          if (next.paid && paidBlock(next.paid)) open(next.id);
          else { choice.choose(next.id); close(); }
        }}>
          {!shown && <option value="" disabled>{t("选择工作流")}</option>}
          {options.map((o) => (
            <option key={o.id} value={o.id}>{[o.label, o.paid && t("付费"), o.paid && paidBlock(o.paid)?.label].filter(Boolean).join(" · ")}</option>
          ))}
        </select>
      </label>
      {shown?.paid && (
        <button type="button" className={"tag wf-paid" + (block ? " warn" : "")} aria-haspopup="dialog" aria-expanded={about?.id === shown.id}
          onClick={() => (about ? close() : open(shown.id))}>{block?.label ?? t("付费")}</button>
      )}
      {paidFailed}
      {about && told?.paid && (
        <Popover anchor={about.anchor} label={told.label} onClose={close} keep=".wf-flow">
          <AboutPaid offer={told} paid={told.paid} onUnlocked={() => { choice.choose(told.id); close(); }} />
        </Popover>
      )}
    </span>
  );
}

/** What a paid workflow is, whether this account can use it, and if not what to do about it. */
function AboutPaid({ offer, paid, onUnlocked }: { offer: WorkflowOffer; paid: PaidWorkflow; onUnlocked: () => void }) {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const block = paidBlock(paid);
  const run = (work: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    void work().catch((err) => setError(presetErrorText(err))).finally(() => setBusy(false));
  };
  const act = !block || paid.fits !== "ok" ? null
    : paid.access === "login" ? <button type="button" className="btn btn-primary" onClick={openAccountDialog}>{t("登录")}</button>
    : paid.state === "locked" && paid.access === "credits"
      ? <button type="button" className="btn btn-primary" disabled={busy} onClick={() => run(async () => {
          if (await unlockPreset({ ...paid, access: "credits" })) onUnlocked();
        })}>{t("解锁")}</button>
    : paid.state === "locked" || paid.state === "expired" ? <button type="button" className="btn btn-primary" onClick={openPlansDialog}>{t("查看方案")}</button>
    : <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => run(async () => {
        await loadPaid(true);
        window.dispatchEvent(new CustomEvent("studio-presets-changed"));
      })}>{t("重试")}</button>;
  return (
    <>
      <div className="wf-pop-head">{offer.label}<span className="spacer" />
        {paid.access === "credits" ? <PresetPrice price={paid.price} yourPrice={paid.yourPrice} /> : <span className="tag">{t("付费")}</span>}</div>
      {offer.summary && <p>{offer.summary}</p>}
      {block && <p className="wf-fine">{block.hint}</p>}
      {error && <p className="wf-raw-msg" role="alert">{error}</p>}
      {act && <div className="wf-pop-acts">{act}</div>}
    </>
  );
}

/** The picker by itself, beside a button that starts through `chosenWorkflow(domain, starts)`. */
export default function WorkflowPicker({ domain, starts, disabled }: { domain: WorkflowDomain; starts: WorkflowStarts; disabled?: boolean }) {
  return <WorkflowSelect choice={useWorkflowChoice(domain, starts)} disabled={disabled} />;
}

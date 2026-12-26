import { Loader2, Play, X } from "lucide-react";
import { errorCode, errorPayload } from "../coreApi";
import { t, useT } from "../i18n";
import { openAccountDialog, openPlansDialog } from "../presets";
import { messageOf } from "../useProduction";
import type { useCredits } from "./credits";
import { readPaidAgain } from "./definitions";
import { GapList, type Gap } from "./needs";
import type { PaidWorkflow } from "./types";

/** Why a start of a paid workflow was refused, as it is shown where it was asked for. */
export interface Refusal { text: string; gaps?: Gap[]; warning?: boolean }

/** What a refused start of a paid workflow is told. What has changed since the list was read is read again, so that the
 *  price and the button follow; a new start needs a new press. */
export async function refusalOf(err: unknown, paid: PaidWorkflow, credits: ReturnType<typeof useCredits>): Promise<Refusal> {
  const text = messageOf(err), told = errorPayload(err) ?? {};
  const again = async (refusal: Refusal): Promise<Refusal> => {
    try { await readPaidAgain(); return refusal; }
    catch (failed) { return { ...refusal, text: `${refusal.text} ${t("列表没有重新读到：{message}", { message: messageOf(failed) })}` }; }
  };
  switch (errorCode(err)) {
    case "WORKFLOW_NOT_READY":
      return { text: t("开始之前还要准备好："), gaps: told.missing as Gap[] };
    case "PRICE_CHANGED":
      return again({ text: t("价格从 {before} 点变成了 {now} 点，还没有开始。同意新价格就再点一次开始。", { before: paid.price, now: told.cost as number }), warning: true });
    case "VERSION_CHANGED":
      return again({ text: t("这个工作流刚更新过，列表已经重新读取，还没有开始。请看一眼表单再开始。"), warning: true });
    case "AUTH_REQUIRED": case "NOT_ENTITLED": case "INSUFFICIENT_CREDITS":
      credits.read();
      return again({ text });
    default:
      return { text };
  }
}

export function RefusalBanner({ refusal, more, onClose }: { refusal: Refusal | null; more?: string; onClose: () => void }) {
  const t = useT();
  if (!refusal && !more) return null;
  return (
    <div className={"banner " + (refusal?.warning && !more ? "warning" : "error")} role="alert">
      <div className="fill"><div className="b">{refusal?.text}{more}</div>{refusal?.gaps && <GapList gaps={refusal.gaps} />}</div>
      <button type="button" className="ibtn" aria-label={t("关闭提示")} title={t("关闭提示")} onClick={onClose}><X className="i sm" /></button>
    </div>
  );
}

/** How many credits are missing for one start; none while the balance is not known. */
export const shortOf = (paid: PaidWorkflow, credits: number | null): number => (credits === null ? 0 : Math.max(0, paid.price - credits));

/** Starts for the price that stands on it, or leads to what is missing for that, one thing at a time. Without `onStart`
 *  it sends the form it stands in. */
export function PaidStart({ paid, credits, starting, disabled, onStart }: { paid: PaidWorkflow; credits: number | null; starting: boolean; disabled?: boolean; onStart?: () => void }) {
  const t = useT();
  if (paid.access === "login") return <button type="button" className="btn btn-primary" onClick={openAccountDialog}>{t("登录")}</button>;
  if (paid.access === "plan") return <button type="button" className="btn btn-primary" onClick={openPlansDialog}>{t("查看方案")}</button>;
  const short = shortOf(paid, credits);
  return (
    <span className="wf-start-go">
      {short > 0 && <span className="wf-short">{t("还差 {n} 点", { n: short })}</span>}
      {short > 0 && <button type="button" className="btn btn-secondary" onClick={openPlansDialog}>{t("获取点数")}</button>}
      <button type={onStart ? "button" : "submit"} className="btn btn-primary has-icon" disabled={disabled || starting || short > 0} onClick={onStart}>
        {starting ? <Loader2 className="i spin" aria-hidden="true" /> : <Play className="i" />}
        {starting ? <span role="status">{t("提交中")}</span> : t("开始 · {price} 点", { price: paid.price })}
      </button>
    </span>
  );
}

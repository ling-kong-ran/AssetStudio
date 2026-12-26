import { useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { formatDate, useT } from "../i18n";
import { messageOf } from "../useProduction";
import { useCredits } from "./credits";
import { useWorkflows } from "./definitions";
import { priceRule, refundRule } from "./PaidFacts";
import { PaidStart, RefusalBanner, refusalOf, type Refusal } from "./PaidStart";
import { Popover } from "./Popover";
import type { RunUse } from "./types";
import type { WorkflowController } from "./useWorkflow";

type Paid = Exclude<RunUse, { state: "unpaid" }>;
const steps = (wf: WorkflowController) => wf.run!.nodes.filter((n) => wf.run!.refundUntil.includes(n.id)).map((n) => n.label);

/** Beside the stages of a paid run: what it has cost, and whether that can still come back. */
export function UseChip({ wf }: { wf: WorkflowController }) {
  const t = useT();
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  const { run, use, useError } = wf;
  if (!run?.paid) return null;
  if (!use) return useError ? <button type="button" className="tag bad wf-use" title={useError} onClick={wf.readUse}>{t("点数状态没有读到")}</button> : null;
  if (use.state === "unpaid") return null;
  const label = wf.exported && use.state !== "refunded" ? t("{price} 点 · 已导出", { price: use.price }) : {
    paid: () => t("{price} 点 · 可退回", { price: use.price }), computing: () => t("{price} 点 · 正在计算", { price: use.price }),
    used: () => t("{price} 点 · 已使用", { price: use.price }), refunded: () => t("点数已退回"),
  }[use.state]();
  return (
    <>
      <button type="button" className="tag outline wf-use" data-use={use.state} aria-haspopup="dialog" aria-expanded={!!anchor}
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget.getBoundingClientRect())}>{label}</button>
      {anchor && (
        <Popover keep="[data-use]" anchor={anchor} onClose={() => setAnchor(null)} label={label}>
          <div className="wf-pop-head">{label}</div>
          <UseSays wf={wf} use={use} />
          {useError && <div className="wf-fine" role="alert">{t("点数状态没有读到")}{" "}{useError}</div>}
          {use.state === "paid" && !wf.exported && <EndRun wf={wf} price={use.price} />}
        </Popover>
      )}
    </>
  );
}

function UseSays({ wf, use }: { wf: WorkflowController; use: Paid }) {
  const t = useT();
  const kept = <p>{t("中途重试、重画不另收。")}</p>;
  if (wf.exported && use.state !== "refunded") {
    return <>{use.exportedAt !== null && <p>{t("结果在 {date} 导出，点数不再退回。", { date: formatDate(use.exportedAt * 1000, { dateStyle: "long", timeStyle: "short" }) })}</p>}<ExportedNote /></>;
  }
  switch (use.state) {
    case "paid":
      return <>
        <p>{refundRule(steps(wf), t)}</p>
        {use.closesAt !== null && <p>{t("到 {date} 还没有接着做，它会自动结束，点数也会退回。", { date: formatDate(use.closesAt * 1000, { dateStyle: "long" }) })}</p>}
        {kept}
      </>;
    case "computing":
      return <><p>{t("我们的服务器正在计算。算出来以后点数不再退回；没有算出来，就还能退回。")}</p>{kept}</>;
    case "used":
      return <><p>{t("我们的服务器已经算出了结果，点数不再退回。")}</p>{kept}</>;
    case "refunded":
      return <p>{t("这次制作已经结束，{price} 点已经回到账号。它不能再接着做，可以重新开始。", { price: use.price })}</p>;
  }
}

/** Stands where a step or a part of the run could be done again, once its result was exported. */
export function ExportedNote() {
  const t = useT();
  return <p className="wf-fine" role="note">{t("已导出，这次制作结束。导出的文件可以用别的工具修改；要重新做请再开始一次")}</p>;
}

/** Ends the run and brings the credits back, after asking once in its place. */
export function EndRun({ wf, price, asked = false, onBack }: { wf: WorkflowController; price: number; asked?: boolean; onBack?: () => void }) {
  const t = useT();
  const [asking, setAsking] = useState(asked);
  const [ending, setEnding] = useState(false);
  const [error, setError] = useState("");
  const end = async () => {
    setEnding(true);
    setError("");
    try { await wf.refund(); onBack?.(); }
    catch (err) { setError(messageOf(err)); }
    finally { setEnding(false); }
  };
  return (
    <>
      {asking && <p className="wf-ask">{t("结束以后，这次制作不能再接着做。{price} 点会回到账号。", { price })}</p>}
      {error && <div className="wf-audit bad" role="alert">{error}</div>}
      {asking ? (
        <div className="wf-do">
          <button type="button" className="btn btn-secondary" disabled={ending} onClick={() => { setAsking(false); onBack?.(); }}>{t("不结束")}</button>
          <button type="button" className="btn btn-danger" disabled={ending} onClick={() => void end()}>{ending ? t("正在结束…") : t("结束这次制作")}</button>
        </div>
      ) : <button type="button" className="btn btn-secondary" onClick={() => setAsking(true)}>{t("结束并退回点数")}</button>}
    </>
  );
}

/** The same, from the bar of a run that has stopped. */
export function EndRunButton({ wf }: { wf: WorkflowController }) {
  const t = useT();
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  const price = useRef(0);
  if (wf.use?.state === "paid" && !wf.exported) price.current = wf.use.price;
  // Refused, because it was too late: the reason stays until it was read.
  else if (!anchor) return null;
  const label = t("结束并退回点数");
  return (
    <>
      <button type="button" className="btn btn-quiet" data-end aria-haspopup="dialog" aria-expanded={!!anchor}
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget.getBoundingClientRect())}>{label}</button>
      {anchor && (
        <Popover keep="[data-end]" anchor={anchor} onClose={() => setAnchor(null)} label={label}>
          <div className="wf-pop-head">{label}</div>
          <EndRun wf={wf} price={price.current} asked onBack={() => setAnchor(null)} />
        </Popover>
      )}
    </>
  );
}

/** Starts a paid workflow over with the input of the followed run. That is a new use: the price stands there first. */
export function RestartPaid({ wf, label, primary }: { wf: WorkflowController; label: string; primary?: boolean }) {
  const t = useT();
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  return (
    <>
      <button type="button" className={"btn has-icon " + (primary ? "btn-primary" : "btn-quiet")} data-restart disabled={wf.busy || !wf.run!.restartable} aria-haspopup="dialog" aria-expanded={!!anchor}
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget.getBoundingClientRect())}><RotateCcw className="i" />{label}</button>
      {anchor && (
        <Popover keep="[data-restart]" anchor={anchor} onClose={() => setAnchor(null)} label={label}>
          <div className="wf-pop-head">{label}</div>
          <Restart wf={wf} />
        </Popover>
      )}
    </>
  );
}

function Restart({ wf }: { wf: WorkflowController }) {
  const t = useT();
  const { paid: all, paidError } = useWorkflows();
  const paid = all?.find((one) => one.id === wf.run!.workflow) ?? null;
  const credits = useCredits(!!paid && paid.access !== "login");
  const [starting, setStarting] = useState(false);
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  if (!paid) return <p role="status">{paidError ? t("账号里的工作流没有读到：{message}", { message: paidError }) : all ? t("这个工作流现在不提供了，不能再开始新的制作。") : t("正在读取…")}</p>;
  const start = async () => {
    setStarting(true);
    setRefusal(null);
    try { await wf.restartPaid(paid.price); }
    catch (err) { setRefusal(await refusalOf(err, paid, credits)); }
    finally { setStarting(false); }
  };
  return (
    <>
      <p>{t("用同样的输入重新做一次。这是新的一次制作。")}</p>
      <p>{priceRule(paid, t)}</p>
      <RefusalBanner refusal={refusal} onClose={() => setRefusal(null)} />
      <div className="wf-do">
        {credits.credits !== null && <span className="wf-start-balance num">{t("余额 {n} 点", { n: credits.credits })}</span>}
        <span className="spacer" />
        <PaidStart paid={paid} credits={credits.credits} starting={starting} onStart={() => void start()} />
      </div>
    </>
  );
}

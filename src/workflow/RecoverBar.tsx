import type { StartInput } from "./api";
import { CircleAlert, Play, RotateCcw } from "lucide-react";
import { useT } from "../i18n";
import { GateBar } from "./StageApprovalBar";
import type { WorkflowController } from "./useWorkflow";

/** A run that stopped without finishing: interrupted by a restart, failed, or cancelled. Progress is kept. */
export default function RecoverBar({ wf }: { wf: WorkflowController }) {
  const t = useT();
  const run = wf.run!;
  const failed = run.status === "failed";
  const cancelled = run.status === "cancelled";
  const title = failed ? t("没有做完，出了问题") : cancelled ? t("已停止，进度都在") : t("上次运行中断了，进度都在");
  const stuck = run.children.filter((c) => run.status === "interrupted" ? c.status === "interrupted" : c.status !== "completed");
  const shown = stuck.slice(0, 4);
  return (
    <GateBar tone={failed ? "bad" : undefined} mark={failed ? <CircleAlert className="i bad" /> : undefined} title={title}
      sub={<>
        {failed && run.error ? <span className="wf-raw-msg">{run.error} </span> : null}
        {shown.length > 0
          ? <span className="wf-list-line">{shown.map((c) => <span key={c.id}>{c.title}{c.currentLabel ? ` · ${c.currentLabel}` : ""}</span>)}{stuck.length > shown.length && <span>{t("等 {n} 件", { n: stuck.length })}</span>}</span>
          : run.currentLabel && <span>{t("停在：{step}", { step: run.currentLabel })}</span>}
      </>}>
      <button type="button" className="btn btn-quiet has-icon" disabled={wf.busy}
        onClick={() => void wf.start(run.input as unknown as StartInput, run.title)}><RotateCcw className="i" />{t("从头重建")}</button>
      <button type="button" className="btn btn-primary has-icon" disabled={wf.busy || !run.recoverable} onClick={() => void wf.recover()}>
        <Play className="i" />{failed ? t("重试") : t("接着做")}
      </button>
    </GateBar>
  );
}

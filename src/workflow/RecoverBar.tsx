import { CircleAlert, Play, RotateCcw } from "lucide-react";
import { useT } from "../i18n";
import { EndRunButton, RestartPaid } from "./RunControls";
import { GateBar } from "./StageApprovalBar";
import type { WorkflowController } from "./useWorkflow";

/** A run that stopped without finishing: interrupted by a restart, failed, or cancelled. Progress is kept. */
export default function RecoverBar({ wf }: { wf: WorkflowController }) {
  const t = useT();
  const run = wf.run!;
  const failed = run.status === "failed";
  const cancelled = run.status === "cancelled";
  const title = run.ended ? t("已结束，点数已退回") : run.stopping ? t("正在停止…") : failed ? t("没有做完，出了问题") : cancelled ? t("已停止，进度都在") : t("上次运行中断了，进度都在");
  const stuck = run.children.filter((c) => run.status === "interrupted" ? c.status === "interrupted" : c.status !== "completed");
  const shown = stuck.slice(0, 4);
  return (
    <GateBar tone={failed ? "bad" : undefined} mark={run.stopping ? <span className="spinner sm is-spinning" aria-hidden="true" /> : failed ? <CircleAlert className="i bad" /> : undefined} title={title}
      sub={<>
        {run.error ? <span className="wf-raw-msg wf-list-line">{run.error}</span> : null}
        {shown.length > 0
          ? <span className="wf-list-line">{shown.map((c) => <span key={c.id} className="wf-raw-msg">{[c.title, c.currentLabel, (failed || cancelled) && c.error].filter(Boolean).join(" · ")}</span>)}{stuck.length > shown.length && <span>{t("等 {n} 件", { n: stuck.length })}</span>}</span>
          : run.currentLabel && <span>{t("停在：{step}", { step: run.currentLabel })}</span>}
        {!run.fits && <span>{run.workflowLabel === null
          ? t("这个版本的客户端没有它用的工作流（{workflow}），只能查看", { workflow: run.workflow })
          : run.restartable ? t("它是用另一个版本的工作流做的，不能接着做，可以从头重建")
          : t("它是用另一个版本的工作流做的，它的输入在这个版本里用不上，不能接着做，也不能从头重建。请在输入框里重新开始一次")}</span>}
      </>}>
      <EndRunButton wf={wf} />
      {run.paid ? <RestartPaid wf={wf} label={run.ended ? t("重新开始") : t("从头重建")} primary={run.ended} />
        : <button type="button" className="btn btn-quiet has-icon" disabled={wf.busy || !run.restartable}
          onClick={() => void wf.restart()}><RotateCcw className="i" />{t("从头重建")}</button>}
      {!run.ended && <button type="button" className="btn btn-primary has-icon" disabled={wf.busy || !run.recoverable} onClick={() => void wf.recover()}>
        <Play className="i" />{failed ? t("重试") : t("接着做")}
      </button>}
    </GateBar>
  );
}

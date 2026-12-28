import { useState } from "react";
import { CircleAlert, Play, RotateCcw, Square } from "lucide-react";
import { useT } from "../i18n";
import { EndRunButton, RestartPaid } from "./RunControls";
import { Modal } from "./ui";
import { GateBar } from "./StageApprovalBar";
import { isActiveStatus, type WorkflowController } from "./useWorkflow";

/** A run that stopped without finishing: interrupted by a restart, failed, cancelled, or one this app cannot go on with.
 *  Progress is kept. */
export default function RecoverBar({ wf }: { wf: WorkflowController }) {
  const t = useT();
  const run = wf.run!;
  const [confirm, ask] = useState<string>();
  const failed = run.status === "failed";
  const cancelled = run.status === "cancelled";
  const title = run.ended ? t("已结束，点数已退回") : run.stopping ? t("正在停止…") : run.unfit ? t("这次任务不能接着做")
    : failed ? t("没有做完，出了问题") : cancelled ? t("已停止，进度都在") : t("上次运行中断了，进度都在");
  const stuck = run.children.filter((c) => run.status === "interrupted" ? c.status === "interrupted" : c.status !== "completed");
  const active = isActiveStatus(run.status);
  const stoppedPart = failed && stuck.length > 0 && stuck.every(c => c.status === "cancelled");
  const showReason = !stoppedPart && !!run.error;
  return (
    <GateBar tone={failed && !stoppedPart ? "bad" : undefined}
      mark={run.stopping ? <span className="spinner sm is-spinning" aria-hidden="true" /> : failed && !stoppedPart ? <CircleAlert className="i bad" /> : undefined}
      title={stoppedPart && !run.unfit && !run.ended ? t("已停止，进度都在") : title}
      sub={<div className="wf-recovery">
        {stoppedPart && <span>{t("子任务已停止。重试会保留已完成的部分。")}</span>}
        {!stuck.length && run.currentLabel && <span>{t("停在：{step}", { step: run.currentLabel })}</span>}
        {stuck.length > 0 && <div className="wf-part-summary">{stuck.map(c =>
          <span key={c.id} title={c.title}>{[c.graph === "component" && c.componentId ? c.componentId : c.title, c.currentLabel].filter(Boolean).join(" · ")}</span>)}</div>}
        {run.unfit && <span>{run.unfit}</span>}
        {(run.error || stuck.length > 0) && <details key={run.id} className="wf-reason">
          <summary>{showReason && <span>{run.error}</span>}<b>{t("查看详情")}</b></summary>
          {stoppedPart && run.error && <p>{run.error}</p>}
          {stuck.map(c => <p key={c.id}>{[c.title, c.currentLabel, c.error].filter(Boolean).join(" · ")}</p>)}
        </details>}
      </div>}>
      <EndRunButton wf={wf} />
      {!active && !run.stopping && <button type="button" className="btn btn-secondary" disabled={wf.busy}
        onClick={wf.dismiss}>{t("收起任务")}</button>}
      {active && <button type="button" className="btn btn-quiet has-icon" disabled={wf.busy} title={t("停下来，不再留在进行中的任务里")}
        onClick={() => void wf.cancel()}><Square className="i" />{t("停止")}</button>}
      {run.paid ? <RestartPaid wf={wf} label={run.ended ? t("重新开始") : t("从头重建")} primary={run.ended} />
        : <button type="button" className="btn btn-quiet has-icon" disabled={wf.busy || !run.restartable}
          aria-haspopup="dialog" onClick={() => ask(run.id)}><RotateCcw className="i" />{t("从头重建")}</button>}
      {confirm === run.id && !run.paid && <Modal label={t("从头重建")} onClose={() => ask(undefined)}>
        <p>{t("将按原始输入新建并立即运行，可能再次消耗模型额度。原任务和进度会保留。")}</p>
        <div className="wf-do">
          <button type="button" className="btn btn-secondary" onClick={() => ask(undefined)}>{t("取消")}</button>
          <button type="button" className="btn btn-primary" disabled={wf.busy || !run.restartable}
            onClick={() => { ask(undefined); void wf.restart(); }}>{t("确认重建")}</button>
        </div>
      </Modal>}
      {!run.ended && <button type="button" className="btn btn-primary has-icon" disabled={wf.busy || !run.recoverable} onClick={() => void wf.recover()}>
        <Play className="i" />{failed ? t("重试") : t("接着做")}
      </button>}
    </GateBar>
  );
}

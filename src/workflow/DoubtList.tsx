import { useT } from "../i18n";
import { GateBar } from "./StageApprovalBar";
import type { Doubt } from "./types";

/** What the AI could not settle by itself, shown once the run is done. Each line opens that place. */
export default function DoubtList({ doubts, label, onOpen, onTouchUp }: { doubts: Doubt[]; label: (id: string) => string; onOpen?: (d: Doubt) => void; onTouchUp?: (d: Doubt) => void }) {
  const t = useT();
  const priority = (d: Doubt) => d.nodeId === "qa" ? 0 : d.nodeId === "retopo" ? 1 : 2;
  const ordered = [...doubts].sort((a, b) => priority(a) - priority(b));
  const partDoubts = ordered.filter((d): d is Doubt & { componentId: string } =>
    typeof d.componentId === "string" && !!d.componentId.trim());
  const actions = partDoubts.filter((d, i) => partDoubts.findIndex((p) => p.componentId === d.componentId) === i).slice(0, 3);
  const lines = <ul className="wf-list-line wf-doubts">
    {ordered.map((d, i) => <li key={i}>{typeof d.componentId === "string" && d.componentId.trim()
      ? t("{part}：{what}", { part: label(d.componentId), what: d.what }) : d.what}</li>)}
  </ul>;
  return (
    <GateBar title={t("做完了，有 {n} 处 AI 没把握", { n: doubts.length })}
      sub={ordered.length <= 6 ? lines : (
        <details className="wf-doubt-details">
          <summary>{t("全部")} · {ordered.length}</summary>
          {lines}
        </details>
      )}>
      {onOpen && actions.map((d, i) => (
        <button key={d.componentId + i} type="button" className="btn btn-secondary" onClick={() => onOpen(d)}>{t("查看{name}", { name: label(d.componentId) })}</button>
      ))}
      {onTouchUp && actions.filter((d) => d.tool === "part" || d.tool === "uv" || d.tool === "texture" || d.tool === "joint").map((d, i) => (
        <button key={"tu" + d.componentId + i} type="button" className="btn btn-secondary" onClick={() => onTouchUp(d)}>{t("微调{name}", { name: label(d.componentId) })}</button>
      ))}
    </GateBar>
  );
}

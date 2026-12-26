import { useState } from "react";
import { Check, RotateCcw } from "lucide-react";
import { useT } from "../i18n";
import type { SaidBack, WorkflowNode } from "./types";
import type { WorkflowController } from "./useWorkflow";

/** Whether a step asks what should be different before the run goes back to it. */
export const hearsAnything = (node: WorkflowNode | undefined): boolean => !!node && (node.hears.includes("note") || node.entries.length > 0);

/** What is said on the way back to a step that hears it: what should be different, and which entries of what it made are to
 *  be made again. With `part` the run of that part goes back. */
export default function GoBack({ wf, node, part, disabled, onSent }: { wf: WorkflowController; node: WorkflowNode; part?: string; disabled?: boolean; onSent: () => void }) {
  const t = useT();
  const [note, setNote] = useState("");
  const [chosen, setChosen] = useState<Record<string, string>>({});
  // The entries are those of the run itself; inside a part only the note is heard.
  const entries = part || !node.hears.includes("items") ? [] : node.entries;
  const items = entries.filter((entry) => entry.key in chosen);
  const send = () => {
    const said: SaidBack = {
      ...(note.trim() ? { note: note.trim() } : {}),
      ...(items.length ? { items: items.map(({ key }) => ({ key, ...(chosen[key].trim() ? { note: chosen[key].trim() } : {}) })) } : {}),
    };
    onSent();
    void wf.rollback(node.id, part, Object.keys(said).length ? said : undefined);
  };
  return (
    <div className="wf-back">
      {entries.length > 0 && (
        <>
          <p>{t("选要重做的，其他的保留。一个都不选就全部重做。")}</p>
          <ul className="wf-back-list">
            {entries.map(({ key, title }) => (
              <li key={key}>
                <label className="check-row">
                  <input type="checkbox" aria-label={title} checked={key in chosen}
                    onChange={(e) => setChosen(({ [key]: old = "", ...rest }) => (e.target.checked ? { ...rest, [key]: old } : rest))} />
                  <span className="cb" aria-hidden="true"><Check className="i" /></span><span className="trunc" title={title}>{title}</span></label>
                {key in chosen && <label className="input"><input autoFocus aria-label={t("{name} 的修改意见", { name: title })} placeholder={t("说明哪里要改")} value={chosen[key]} onChange={(e) => setChosen((now) => ({ ...now, [key]: e.target.value }))} /></label>}
              </li>
            ))}
          </ul>
        </>
      )}
      {node.hears.includes("note") && (
        <textarea className="input ff-words" rows={2} aria-label={t("这次要有什么不同")} placeholder={t("这次要有什么不同（可不写）")} value={note} onChange={(e) => setNote(e.target.value)} />
      )}
      <button type="button" className="btn btn-primary has-icon" disabled={disabled || wf.busy} onClick={send}><RotateCcw className="i" />{items.length ? t("重做选中的 {n} 项", { n: items.length }) : t("从这一步重新运行")}</button>
      <div className="wf-fine">{t("这一步和后面的步骤会重跑，前面的结果保留。")}</div>
    </div>
  );
}

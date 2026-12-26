import { useMemo, useState } from "react";
import { Download, LayoutGrid, PackageCheck } from "lucide-react";
import { useT } from "../i18n";
import { messageOf } from "../useProduction";
import { OutputGallery } from "./NodeOutputs";
import { saveRunFile } from "./Shown";
import { GateBar } from "./StageApprovalBar";
import type { Delivery, NodeOutput, WorkflowRunDetail } from "./types";
import { DaemonImage, runFileUrl } from "./ui";

/** Pictures that fit beside each other in the card; all files are a click away. */
const THUMBS = 8;

/** What a finished run has handed over as files: the pictures among them, all of them on request, and the archive to save. */
export default function DeliveryCard({ run, delivery }: { run: WorkflowRunDetail; delivery: Delivery }) {
  const t = useT();
  const [open, setOpen] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const pictures = delivery.files.filter((file) => file.kind === "picture" && file.src);
  const outputs = useMemo<NodeOutput[]>(() => [{ nodeId: delivery.name, label: delivery.name, items: [{
    runId: run.id, title: delivery.name, status: run.status, componentId: null, at: run.updatedAt, times: 1, values: {}, files: delivery.files.map((file) => ({ ...file, key: file.name })),
  }] }], [run.id, run.status, run.updatedAt, delivery]);
  const save = async (archive: string) => {
    setSaving(true);
    setError("");
    try { await saveRunFile(run.id, archive, delivery.name + ".zip"); } catch (err) { setError(messageOf(err)); } finally { setSaving(false); }
  };
  return (
    <>
      <GateBar mark={<PackageCheck className="i" />} title={t("已交付：{name}", { name: delivery.name })}
        sub={<>{delivery.files.length ? t("{n} 个文件", { n: delivery.files.length }) : t("交付的文件已经不在了")}{error && <span className="wf-problem" role="alert">{error}</span>}</>}>
        {delivery.files.length > 0 && <button type="button" className="btn btn-secondary has-icon" onClick={() => setOpen(-1)}><LayoutGrid className="i" />{t("查看全部文件")}</button>}
        {delivery.archive && <button type="button" className="btn btn-primary has-icon" disabled={saving} onClick={() => void save(delivery.archive!)}><Download className="i" />{saving ? t("正在保存…") : t("保存压缩包")}</button>}
      </GateBar>
      {pictures.length > 0 && (
        <div className="wf-evidence"><div className="wf-shots">
          {pictures.slice(0, THUMBS).map((file, n) => (
            <button key={file.src} type="button" title={file.name} aria-label={t("放大 {name}", { name: file.name })} onClick={() => setOpen(n)}>
              <DaemonImage src={runFileUrl(run.id, file.src)} alt="" /><span>{file.name}</span></button>
          ))}
        </div></div>
      )}
      {open !== null && <OutputGallery runId={run.id} outputs={outputs} title={delivery.name} start={open >= 0 ? open : null} onClose={() => setOpen(null)} />}
    </>
  );
}

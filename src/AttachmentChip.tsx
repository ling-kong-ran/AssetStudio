import { FileText, Film, X } from "lucide-react";
import { useT } from "./i18n";
import type { AgentAttachment } from "./agentAttachments";

/** One attached file of an input box: a thumbnail where there is one, the name, the length of a video, and the way to take it off. */
export function AttachmentChip({ file, onRemove }: { file: AgentAttachment; onRemove?: () => void }) {
  const t = useT();
  const Kind = file.kind === "video" ? Film : FileText;
  return (
    <span className="tag outline wa-attach-chip" title={file.name}>
      {file.previewUrl ? <img src={file.previewUrl} alt="" className="wa-attach-thumb" /> : <Kind className="i xs" aria-hidden="true" />}
      <span className="trunc">{file.name}</span>
      {file.kind === "video" && file.seconds !== undefined && <span className="wa-attach-time">{t("{seconds} 秒", { seconds: file.seconds.toFixed(1) })}</span>}
      {onRemove && (
        <button type="button" className="wa-composer-tag-x" aria-label={t("移除 {name}", { name: file.name })} onClick={onRemove}>
          <X className="i" />
        </button>
      )}
    </span>
  );
}

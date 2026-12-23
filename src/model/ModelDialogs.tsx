import { X } from "lucide-react";
import { useT } from "../i18n";

/** Full-size view of an annotated viewport snip. */
export function SnipLightbox({ url, onClose }: { url: string; onClose: () => void }) {
  const t = useT();
  return (
    <div className="dr"><div className="modal-layer" role="dialog" aria-modal="true" aria-label={t("标注特写预览")}>
      <div className="scrim" onClick={onClose} />
      <figure className="snip-lightbox">
        <img src={url} alt={t("红圈标注特写")} />
        <button type="button" className="ibtn secondary snip-lightbox-x" aria-label={t("关闭标注特写预览")} onClick={onClose}>
          <X className="i" />
        </button>
      </figure>
    </div></div>
  );
}

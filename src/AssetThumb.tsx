import { useEffect, useState } from "react";
import { effectPicture } from "./effectThumb";
import { useT } from "./i18n";
import type { VfxGraph } from "./vfx";
import { useDaemonImageState, useSeen } from "./workflow/ui";

/**
 * A thumbnail, made once the tile comes into view. A cloud preset shows the public picture the catalogue carries
 * (`thumbUrl`, a route of the daemon); the user's own effect is drawn from its design.
 */
export default function AssetThumb({ color, graph, thumbUrl }: { color: string; graph?: VfxGraph; thumbUrl?: string }) {
  const t = useT();
  const [ref, seen] = useSeen<HTMLSpanElement>();
  const cloud = useDaemonImageState(seen ? thumbUrl : null);
  const [picture, setPicture] = useState<{ src?: string; error?: string }>({});
  useEffect(() => {
    if (!seen || thumbUrl || !graph) return;
    let live = true;
    effectPicture(graph, color).then(
      ({ src }) => live && setPicture({ src }),
      (error) => live && setPicture({ error: error instanceof Error ? error.message : String(error) }),
    );
    return () => { live = false; };
  }, [seen, thumbUrl, graph, color]);
  if (thumbUrl && cloud.url) return <img src={cloud.url} alt="" className="asset-thumb asset-thumb-picture" aria-hidden="true" />;
  if (!thumbUrl && picture.src) return <img src={picture.src} alt="" className="asset-thumb" aria-hidden="true" />;
  return (
    <span ref={ref} className="asset-thumb is-empty" title={picture.error}>
      {(thumbUrl ? cloud.failed : picture.error) ? t("图像读取失败") : null}
    </span>
  );
}

import { useEffect, useRef, useState } from "react";
import { effectPicture } from "./effectThumb";
import { useT } from "./i18n";
import type { VfxGraph } from "./vfx";

/**
 * A thumbnail. A cloud preset shows the public picture the catalogue carries (`thumbUrl`); the user's own effect is
 * drawn from its design once the tile comes into view.
 */
export default function AssetThumb({ color, graph, thumbUrl }: { color: string; graph?: VfxGraph; thumbUrl?: string }) {
  const t = useT();
  const ref = useRef<HTMLSpanElement>(null);
  const [picture, setPicture] = useState<{ src?: string; error?: string }>({});
  useEffect(() => {
    const tile = ref.current;
    if (!tile || !graph) return;
    let live = true;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      effectPicture(graph, color).then(
        ({ src }) => live && setPicture({ src }),
        (error) => live && setPicture({ error: error instanceof Error ? error.message : String(error) }),
      );
    });
    observer.observe(tile);
    return () => {
      live = false;
      observer.disconnect();
    };
  }, [graph, color]);
  if (thumbUrl) return <img src={thumbUrl} alt="" className="asset-thumb asset-thumb-picture" aria-hidden="true" loading="lazy" />;
  if (picture.src) return <img src={picture.src} alt="" className="asset-thumb" aria-hidden="true" />;
  return (
    <span ref={ref} className="asset-thumb is-empty" title={picture.error}>
      {picture.error ? t("图像读取失败") : null}
    </span>
  );
}

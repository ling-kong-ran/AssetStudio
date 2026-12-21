import { useEffect, useRef } from "react";
import type { EffectKind } from "./types";
import type { VfxGraph } from "./vfx";
import { paintDesignThumb } from "./vfxDesign";

type Props = { kind?: EffectKind; color: string; assetId?: string; graph?: VfxGraph; thumbUrl?: string };

const width = 220;
const height = 132;

/**
 * A thumbnail. A cloud preset shows the public picture the catalogue carries (`thumbUrl`: the 2 by 2 strip rendered
 * from its design, shown cropped); the user's own effect draws its layered design (paintDesignThumb draws it with
 * createDesignView).
 */
export default function AssetThumb({ color, graph, thumbUrl }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const design = graph?.design ? graph : undefined;
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.fillStyle = "#0c1721";
    ctx.fillRect(0, 0, width, height);
    if (design) return paintDesignThumb(ctx, design, color, width, height);
  }, [color, design]);
  if (thumbUrl)
    return <img src={thumbUrl} alt="" className="asset-thumb asset-thumb-picture" aria-hidden="true" loading="lazy" />;
  return (
    <canvas
      ref={ref}
      width={width * 2}
      height={height * 2}
      className="asset-thumb"
      aria-hidden="true"
    />
  );
}

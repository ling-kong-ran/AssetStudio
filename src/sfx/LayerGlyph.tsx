import { AudioWaveform, MoveUpRight, Waves, Zap } from "lucide-react";
import type { LayerTone } from "./model";

/** Type icon of a synthesis layer, drawn in the layer's identity colour (class tone-*). */
export function LayerGlyph({ tone }: { tone: LayerTone }) {
  const cls = `i sm layer-ic tone-${tone}`;
  if (tone === "motion") return <MoveUpRight className={cls} aria-hidden="true" />;
  if (tone === "sfx") return <AudioWaveform className={cls} aria-hidden="true" />;
  if (tone === "vfx") return <Zap className={cls} aria-hidden="true" />;
  return <Waves className={cls} aria-hidden="true" />;
}

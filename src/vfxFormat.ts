import { useEffect, useState } from "react";
import { apiJson } from "./coreApi";

/**
 * The definitions behind the effect format, as the daemon has them (core_daemon/vfx/schema.py). The forms of the
 * workshop are built from them, so they always offer what the compiler takes.
 */
export type VfxField = { optional?: boolean; help?: string } & (
  | { type: "number" | "integer" | "curve" | "range"; min: number; max: number; unit?: string }
  | { type: "vector"; min: number; max: number; size: number; unit?: string }
  | { type: "track"; min: number; max: number; size: number; unit?: string }
  | { type: "points"; min: number; max: number; size: number; least: number; most: number; unit?: string }
  | { type: "choice"; options: string[] }
  | { type: "group"; fields: VfxFields }
  | { type: "rows"; fields: VfxFields; most: number }
  | { type: "variant"; options: Record<string, VfxFields> }
  | { type: "text" | "held"; most: number }
  | { type: "flag" | "gradient" | "color" | "layer" | "phase" | "marker" | "texture" | "gas" }
);
export type VfxFields = Record<string, VfxField>;
export type VfxFormat = {
  version: number;
  fps: number;
  maxLayers: number;
  maxFrames: number;
  maxPoints: number;
  eases: string[];
  design: VfxFields;
  phase: VfxFields;
  /** A place outside the effect, and how it moves in the preview. */
  point: VfxFields;
  layer: VfxFields;
  kinds: Record<string, VfxFields>;
  gases: string[];
  /** Engines with a player. */
  targets: string[];
};

let loaded: Promise<VfxFormat> | undefined;
export function loadVfxFormat(): Promise<VfxFormat> {
  loaded ??= apiJson<VfxFormat>("/production/vfx/format").catch((error) => {
    loaded = undefined;
    throw error;
  });
  return loaded;
}

/** The format, null until it has arrived, or why it did not. */
export function useVfxFormat(): { format: VfxFormat | null; error: string } {
  const [state, setState] = useState<{ format: VfxFormat | null; error: string }>({ format: null, error: "" });
  useEffect(() => {
    let live = true;
    loadVfxFormat().then(
      (format) => live && setState({ format, error: "" }),
      (error) => live && setState({ format: null, error: error instanceof Error ? error.message : String(error) }),
    );
    return () => {
      live = false;
    };
  }, []);
  return state;
}

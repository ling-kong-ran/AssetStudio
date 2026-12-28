import { useEffect, useState } from "react";
import { apiJson, type PublishTarget } from "./coreApi";
import { t } from "./i18n";

/**
 * The definitions behind the effect format, as the daemon has them (core_daemon/vfx/schema.py). The forms of the
 * workshop are built from them, so they always offer what the compiler takes.
 */
/** Without `min` or `max` nothing ends a number on that side; `most` null is as many as wanted. */
type Span = { min?: number; max?: number; unit?: string };
export type VfxField = { optional?: boolean; help?: string } & (
  | ({ type: "number" | "integer" | "curve" | "range" } & Span)
  | ({ type: "vector"; size: number } & Span)
  | ({ type: "track"; size: number } & Span)
  | ({ type: "points"; size: number; least: number; most: number | null } & Span)
  | { type: "choice"; options: string[] }
  | { type: "group"; fields: VfxFields }
  | { type: "rows"; fields: VfxFields; most: number | null; least?: number }
  | { type: "variant"; options: Record<string, VfxFields> }
  | { type: "text"; most: number | null }
  | { type: "held"; most: number }
  | { type: "flag" | "gradient" | "color" | "layer" | "phase" | "marker" | "body" | "texture" }
);
export type VfxFields = Record<string, VfxField>;
export type VfxFormat = {
  version: number;
  fps: number;
  maxFrames: number;
  eases: string[];
  design: VfxFields;
  phase: VfxFields;
  /** A place outside the effect, and how it moves in the preview. */
  point: VfxFields;
  /** A model outside the effect, what stands in for it and how that moves in the preview. */
  body: VfxFields;
  layer: VfxFields;
  kinds: Record<string, VfxFields>;
  /** Engines with a player. */
  targets: PublishTarget[];
  /** Engines whose player has to be compiled, each with the version it comes compiled for, null when it does not. */
  compiled: Record<string, string | null>;
};

/** Who can use the plugin of an engine as it comes (the player of effects, the controls of interfaces), then what everyone else
 * has to install first. The README of the package says the same (`compile_notes` in core_daemon/vfx/native.py). Empty for an engine that needs no compiling. */
export function compileNotes(format: VfxFormat, target: string): string[] {
  if (!(target in format.compiled)) return [];
  const version = format.compiled[target];
  return [
    version
      ? t("内含 C++ 插件 AssetStudioVfx，已为 Windows 上的 Unreal Engine {version} 编译好，在那里打开工程就能用。在 Mac、Linux 或其他引擎版本上，首次打开工程时按提示编译；把游戏打包成独立程序时也要编译。", { version })
      : t("内含 C++ 插件 AssetStudioVfx，首次打开工程时按提示编译。"),
    t("编译前先装好工具：Windows 用 Visual Studio 的 C++ 工具，Mac 用 Xcode，Linux 用 Unreal 官方的 clang 工具链。插件目前只在 Windows 上测试过。"),
  ];
}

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

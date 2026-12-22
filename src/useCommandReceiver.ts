import { useEffect, useRef } from "react";
import { apiJson, post, nativeStudio, errorCode } from "./coreApi";
import { prepareCommand } from "./prepareCommand";
import type { CommandResult } from "./commandBus";
import type { SceneItem } from "./types";

export interface LiveAiStatusEvent {
  active: boolean;
  noteId?: string;
  scope?: "vfx" | "scene";
  frame?: number;
  itemId?: string | null;
  layerId?: string | null;
  step?: string;
  currentStep?: number | null;
  totalSteps?: number | null;
}

export interface DirectorHandlers {
  onSeek?: (frame: number, itemId?: string | null, layerId?: string | null) => void;
  onCapture?: (opts: {
    frame?: number;
    itemId?: string | null;
    layerId?: string | null;
    maxWidth?: number;
    target?: string;
  }) => Promise<CommandResult>;
  onLiveStatus?: (status: LiveAiStatusEvent) => void;
  onWorkspaceView?: (opts: { tab?: string; directorMode?: string }) => void;
  onSceneDirectorControl?: (command: Record<string, unknown>) => Promise<CommandResult> | CommandResult;
  onUiSync?: () => Promise<void> | void;
  onUiCapture?: (artboardId?: string) => Promise<CommandResult>;
  onCommandExecuted?: (command: Record<string, unknown>, result: CommandResult) => void;
}

async function runProviderAutomate(
  command: Record<string, unknown>,
): Promise<CommandResult> {
  const automate = nativeStudio()?.automateProvider;
  if (typeof automate !== "function") {
    return {
      ok: false,
      revision: "",
      error: "Web automation requires the desktop client",
      code: "UNAVAILABLE",
    };
  }
  const provider: "tripo" | "meshy" =
    command.provider === "meshy" ? "meshy" : "tripo";
  const prompt = String(command.prompt || "");
  try {
    const result = await automate({ provider, prompt, showWindow: false });
    if (result?.ok === false || (result?.error && !result?.asset)) {
      return {
        ok: false,
        revision: "",
        error: result.error || "Web automation failed",
        data: result,
      };
    }
    window.dispatchEvent(
      new CustomEvent("studio-assets-changed", { detail: result }),
    );
    return { ok: true, revision: "", data: result };
  } catch (err) {
    return {
      ok: false,
      revision: "",
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

export function useCommandReceiver(
  dispatch: (raw: unknown) => CommandResult,
  /** The items of the workspace a command goes to. */
  itemsFor: (command: Record<string, unknown>) => readonly SceneItem[],
  director?: DirectorHandlers,
) {
  const dispatchRef = useRef(dispatch);
  dispatchRef.current = dispatch;
  const itemsRef = useRef(itemsFor);
  itemsRef.current = itemsFor;
  const directorRef = useRef(director);
  directorRef.current = director;

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const clientId = crypto.randomUUID();
    const off = nativeStudio()?.onAsset?.((detail) =>
      window.dispatchEvent(
        new CustomEvent("studio-assets-changed", { detail }),
      ),
    );

    async function executeJob(
      id: string,
      command: Record<string, unknown>,
    ): Promise<CommandResult> {
      const type = String(command?.type ?? "");
      const dir = directorRef.current;

      if (type === "provider.automate") {
        return runProviderAutomate(command);
      }
      if (type === "timeline.seek") {
        const rawFrame = Number(command.frame);
        if (!Number.isFinite(rawFrame)) {
          return { ok: false, revision: "", error: "Invalid frame number", code: "INVALID" };
        }
        const f = Math.max(0, Math.min(179, Math.round(rawFrame)));
        const itemId =
          typeof command.itemId === "string" ? command.itemId : undefined;
        const layerId =
          typeof command.layerId === "string" || command.layerId === null
            ? (command.layerId as string | null)
            : undefined;
        dir?.onSeek?.(f, itemId, layerId);
        return { ok: true, revision: "", data: { frame: f } };
      }
      if (type === "viewport.capture") {
        if (!dir?.onCapture) {
          return {
            ok: false,
            revision: "",
            error: "3D viewport cannot capture frames right now",
            code: "UNAVAILABLE",
          };
        }
        const frame =
          typeof command.frame === "number" && Number.isFinite(command.frame)
            ? Math.max(0, Math.min(179, Math.round(command.frame)))
            : undefined;
        const itemId =
          typeof command.itemId === "string" ? command.itemId : undefined;
        const layerId =
          typeof command.layerId === "string" || command.layerId === null
            ? (command.layerId as string | null)
            : undefined;
        const maxWidth =
          typeof command.maxWidth === "number" && Number.isFinite(command.maxWidth)
            ? Math.max(256, Math.min(1920, Math.round(command.maxWidth)))
            : 960;
        const target = typeof command.target === "string" ? command.target : undefined;
        return dir.onCapture({ frame, itemId, layerId, maxWidth, target });
      }
      if (type === "workspace.view") {
        const tabVal = typeof command.tab === "string" ? command.tab : undefined;
        const modeVal = typeof command.directorMode === "string" ? command.directorMode : undefined;
        dir?.onWorkspaceView?.({ tab: tabVal, directorMode: modeVal });
        return { ok: true, revision: "", data: { tab: tabVal, directorMode: modeVal } };
      }
      if (type === "scene.environment" || type === "scene.camera") {
        if (dir?.onSceneDirectorControl) {
          return await dir.onSceneDirectorControl(command);
        }
        return { ok: false, revision: "", error: "Director stage is currently unavailable", code: "UNAVAILABLE" };
      }
      if (type === "ui.sync") {
        await dir?.onUiSync?.();
        return { ok: true, revision: "", data: { synced: true } };
      }
      if (type === "ui.capture") {
        if (dir?.onUiCapture) {
          const abId = typeof command.artboardId === "string" ? command.artboardId : undefined;
          return await dir.onUiCapture(abId);
        }
        return { ok: false, revision: "", error: "UI vector studio is not ready", code: "UNAVAILABLE" };
      }
      if (type === "ai.live.status") {
        const status: LiveAiStatusEvent = {
          active: Boolean(command.active),
          noteId: typeof command.noteId === "string" ? command.noteId : undefined,
          scope: command.scope === "scene" ? "scene" : "vfx",
          frame:
            typeof command.frame === "number" && Number.isFinite(command.frame)
              ? Math.max(0, Math.min(179, Math.round(command.frame)))
              : undefined,
          itemId:
            typeof command.itemId === "string" ? command.itemId : null,
          layerId:
            typeof command.layerId === "string" ? command.layerId : null,
          step: typeof command.step === "string" ? command.step : "",
          currentStep:
            typeof command.currentStep === "number" ? command.currentStep : null,
          totalSteps:
            typeof command.totalSteps === "number" ? command.totalSteps : null,
        };
        dir?.onLiveStatus?.(status);
        return { ok: true, revision: "", data: status };
      }

      let resolved = command;
      try {
        resolved = await prepareCommand(command, itemsRef.current(command));
      } catch (err) {
        // The design of a preset named by reference could not be fetched, or a changed design breaks the format.
        return {
          ok: false,
          revision: "",
          error: err instanceof Error ? err.message : String(err),
          code: errorCode(err) ?? "UNAVAILABLE",
        };
      }
      const result = dispatchRef.current({ ...resolved, requestId: id });
      dir?.onCommandExecuted?.(command, result);
      return result;
    }

    async function poll() {
      let delay = 480;
      try {
        const { job } = await apiJson<{
          job: null | {
            id: string;
            lease: string;
            command: Record<string, unknown>;
          };
        }>("/commands/next?clientId=" + clientId);
        if (job) {
          const result = await executeJob(job.id, job.command ?? {});
          await apiJson(
            "/commands/" + encodeURIComponent(job.id) + "/complete",
            post({ clientId, lease: job.lease, result }),
          );
          delay = 20;
        }
      } catch {
        delay = 4200;
      }
      if (active) timer = setTimeout(poll, delay);
    }

    timer = setTimeout(poll, 250);
    return () => {
      active = false;
      clearTimeout(timer);
      off?.();
    };
  }, []);
}

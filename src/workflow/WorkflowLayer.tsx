import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { useWorkflowSurface, type SurfaceOptions, type WorkflowSurface } from "./useWorkflowSurface";
import type { WorkflowStarts } from "./types";
import "./workflow.css";

const WorkflowContext = createContext<{ surface: WorkflowSurface; setStarts: (starts: WorkflowStarts) => void } | null>(null);

/**
 * Share the same controller as ModelStage. Keep the stepper below the stage
 * heading, the overlay in the picture, and pending actions above the prompt.
 * A split preview without a provider renders none of these slots.
 */
export default function WorkflowLayer({ children, ...options }: Omit<SurfaceOptions, "starts"> & { children: ReactNode }) {
  const [starts, setStarts] = useState<WorkflowStarts>("prompt");
  const surface = useWorkflowSurface({ ...options, starts });
  return <WorkflowContext.Provider value={{ surface, setStarts }}>{children}</WorkflowContext.Provider>;
}

export function useFollowedRun() {
  return useContext(WorkflowContext)?.surface.wf.run?.id;
}

/** The workshop's box tells the layer what it would start now. */
export function useStartsNext(starts: WorkflowStarts): void {
  const setStarts = useContext(WorkflowContext)?.setStarts;
  useEffect(() => setStarts?.(starts), [setStarts, starts]);
}

export function WorkflowSlot({ name, className }: {
  name: "stepper" | "overlay" | "top";
  className?: string;
}) {
  const content = useContext(WorkflowContext)?.surface[name];
  if (!content) return null;
  return className ? <div className={className}>{content}</div> : <>{content}</>;
}

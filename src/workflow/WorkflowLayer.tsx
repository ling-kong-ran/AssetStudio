import { createContext, useContext, type ReactNode } from "react";
import { useWorkflowSurface, type SurfaceOptions, type WorkflowSurface } from "./useWorkflowSurface";
import "./workflow.css";

const WorkflowContext = createContext<WorkflowSurface | null>(null);

/**
 * Share the same controller as ModelStage. Keep the stepper below the stage
 * heading, the overlay in the picture, and pending actions above the prompt.
 * A split preview without a provider renders none of these slots.
 */
export default function WorkflowLayer({ children, ...options }: SurfaceOptions & { children: ReactNode }) {
  const surface = useWorkflowSurface(options);
  return <WorkflowContext.Provider value={surface}>{children}</WorkflowContext.Provider>;
}

export function WorkflowSlot({ name, className }: {
  name: "stepper" | "overlay" | "top";
  className?: string;
}) {
  const content = useContext(WorkflowContext)?.[name];
  if (!content) return null;
  return className ? <div className={className}>{content}</div> : <>{content}</>;
}

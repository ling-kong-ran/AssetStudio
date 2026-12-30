import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import type { WorkflowController } from "./useWorkflow";
import { useWorkflowSurface, type Answering, type SurfaceOptions, type WorkflowSurface } from "./useWorkflowSurface";
import "./workflow.css";

/** What the workshop's box holds. */
interface Box { marked: boolean; note: string }
const EMPTY: Box = { marked: false, note: "" };

/** What becomes of the text in the box while it is an answer, and once it was sent as one. */
interface Sent {
  /** The answer that carried this text was taken. */
  taken: (note: string, key: string) => void;
  /** It could not be used after all, and the question is open again. */
  returned: (note: string) => void;
  /** Something was written into the box from the window that covers it. */
  write: (note: string) => void;
}

const WorkflowContext = createContext<{ surface: WorkflowSurface; setBox: (box: Box) => void; sent: { current: Sent } } | null>(null);

/**
 * Share the same controller as ModelStage. Keep the stepper below the stage
 * heading, the overlay in the picture, and pending actions above the prompt.
 * A split preview without a provider renders none of these slots.
 */
export default function WorkflowLayer({ children, ...options }: Omit<SurfaceOptions, "marked" | "note" | "onNote" | "onAnswered" | "onReturned"> & { children: ReactNode }) {
  const [box, setBox] = useState(EMPTY);
  const sent = useRef<Sent>({ taken: () => {}, returned: () => {}, write: () => {} });
  const surface = useWorkflowSurface({ ...options, ...box,
    onNote: (note) => sent.current.write(note), onAnswered: (note, key) => sent.current.taken(note, key), onReturned: ({ note }) => { if (note) sent.current.returned(note); } });
  return <WorkflowContext.Provider value={{ surface, setBox, sent }}>{children}</WorkflowContext.Provider>;
}

/** The runs of the workshop this stands in; undefined without a WorkflowLayer. */
export function useFollowed(): WorkflowController | undefined {
  return useContext(WorkflowContext)?.surface.wf;
}

/** The workshop's box tells the layer what it holds, and learns which waiting result that is said to. */
export function useAnswering(marked: boolean, note: string, sent: Sent): Answering | null {
  const layer = useContext(WorkflowContext);
  const setBox = layer?.setBox;
  useEffect(() => setBox?.({ marked, note }), [setBox, marked, note]);
  useEffect(() => { if (layer) layer.sent.current = sent; });
  return layer?.surface.answering ?? null;
}

export function WorkflowSlot({ name, className }: {
  name: "stepper" | "overlay" | "top";
  className?: string;
}) {
  const content = useContext(WorkflowContext)?.surface[name];
  if (!content) return null;
  return className ? <div className={className}>{content}</div> : <>{content}</>;
}

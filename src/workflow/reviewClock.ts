import { createContext } from "react";

/** The optional live player for the current approval. A review cannot seek the user's project. */
export interface ReviewClock {
  interruptId: string;
  pauseAt(frame?: number): number;
  follow(frame: number): void;
  /** A layer explicitly isolated by the viewer. The request determines whether it accepts notes. */
  focused?: () => string | null;
}

export const ReviewClockContext = createContext<ReviewClock | null>(null);

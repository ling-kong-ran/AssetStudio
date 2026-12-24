import type { MouseEvent, ReactNode } from "react";

/** The head of a track on the time line: what it holds, and what can be done with all of it. */
export function TrackHead({ icon, tone, title, sub, trail, lead, height, onContextMenu, onClick, className }: {
  icon: ReactNode;
  tone: string;
  title: string;
  sub?: string;
  trail?: ReactNode;
  lead?: ReactNode;
  height: number;
  onContextMenu?: (e: MouseEvent) => void;
  onClick?: () => void;
  className?: string;
}) {
  return (
    <div className={`tl-head g-${tone}${className ? ` ${className}` : ""}`} style={{ height }} onContextMenu={onContextMenu} onClick={onClick}>
      {lead}
      {icon}
      <span className="txt">
        <span className="t" title={title}>{title}</span>
        {sub && <span className="s" title={sub}>{sub}</span>}
      </span>
      {trail && (
        <span className="trail" onClick={(e) => e.stopPropagation()}>
          {trail}
        </span>
      )}
    </div>
  );
}

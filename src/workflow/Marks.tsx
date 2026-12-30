import { useMemo, type ReactNode } from "react";
import { Plus, X } from "lucide-react";
import { useT } from "../i18n";
import { kindOf, markUse } from "./definitions";
import { useTabChoice } from "./tabChoice";
import type { PaidWorkflow, WorkflowDomain } from "./types";
import type { Answering } from "./useWorkflowSurface";
import { unmarked } from "./workshops";

/** Whether the next request of a workshop changes what is on its stage. Marked is what the person picked and what a run of
 *  the workshop has just made; an item the app puts there by itself is not. */
export interface Mark {
  /** The item on the stage is marked. */
  on: boolean;
  /** Its id, null while it is not marked. */
  id: string | null;
  /** Marks an item, which may only come onto the stage later. Null marks nothing. */
  set: (id: string | null) => void;
}

/** The mark of a workshop, kept for this tab under `scope`. `shown` is the item on the stage. */
export function useMark(scope: string, shown: string | null | undefined): Mark {
  const [marked, keep] = useTabChoice(scope, "");
  const on = !!shown && marked === shown;
  return useMemo(() => ({ on, id: on ? shown! : null, set: (id: string | null) => keep(id ?? "") }), [on, shown, keep]);
}

export interface MarkItem { id: string; label: string; badge?: string }
/** Something marked inside the item: a part, a layer, a span of time. */
export interface MarkedThing { key: string; label: string; badge?: string; title?: string; onClear: () => void }
/** A picture cut out of the view. */
export interface MarkedPicture { key: string; label: string; src: string; onOpen: () => void; onClear: () => void }

function Chip({ label, badge, title, clear, disabled, onClear }: { label: string; badge?: string; title?: string; clear: string; disabled?: boolean; onClear: () => void }) {
  return (
    <span className="tag outline mark-chip" title={title ?? label}>
      <span className="trunc">{label}</span>
      {badge && <span className="num dim">{badge}</span>}
      <button type="button" className="tag-x" title={clear} aria-label={clear} disabled={disabled} onClick={onClear}><X className="i" /></button>
    </span>
  );
}

/** Turns the line to something else. A long name is shortened, never the words around it: in some languages the verb comes last. */
function Switch({ words, name, waits, disabled, onClick }: { words: (name: string) => string; name: string; waits?: boolean; disabled?: boolean; onClick: () => void }) {
  const [before, after] = words("\n").split("\n");
  return (
    <button type="button" className="mark-switch" disabled={disabled} title={words(name)} aria-label={words(name)} onClick={onClick}>
      {waits && <i className="wf-tally" />}
      <span className="mark-words">{before}<span className="trunc">{name}</span>{after}</span>
    </button>
  );
}

/**
 * The line over the input box of every workshop. It says before sending whether the request makes something new, changes
 * what is marked or answers the result that waits, and every one of these is one click away from the others. An answer to
 * several items says which of them it is about.
 */
export default function Marks({ domain, paid = null, refused = false, mark, item, things = [], pictures = [], answering, onClearThings, disabled, children }: {
  domain: WorkflowDomain;
  /** The paid workflow that is picked. It takes the item only where its form has a field for that, and nothing inside it. */
  paid?: PaidWorkflow | null;
  /** A start of it was refused, because it needs an item and none is marked. */
  refused?: boolean;
  mark: Mark;
  /** What is on the stage, marked or not. Null where nothing is, and in the scene workshop. */
  item: MarkItem | null;
  things?: MarkedThing[];
  pictures?: MarkedPicture[];
  answering: Answering | null;
  /** Takes back all picks inside the item. */
  onClearThings: () => void;
  disabled?: boolean;
  /** Further buttons of the workshop, at the end of the line. */
  children?: ReactNode;
}) {
  const t = useT();
  const answers = !!answering?.on;
  const use = paid && !answers ? markUse(paid) : null, takes = !use || use.field !== null;
  const plain = unmarked(domain), always = plain.changes && !paid;
  const edits = kindOf(paid, mark.on) === "change", change = answers || always || edits;
  // What is picked inside the item, and the frame that is shown, go out only while the item is marked, or with an answer that takes them.
  const inside = answers ? answering.takesPicks : change && !paid;
  const shownThings = inside ? things : [], shownPictures = inside ? pictures : [], picks = shownThings.length + shownPictures.length;
  return (
    <div className="marks" role="group" aria-label={t("这次要做什么")}>
      <span className={"tag mark-state" + (change ? "" : " is-new")} role="status">
        {answers ? t("答复") : edits ? t("修改") : <>{!change && <Plus className="i" />}{plain.changes && paid ? t("新建") : plain.label}</>}
      </span>
      <div className="mark-chips">
        {answers && <Chip label={answering.title} title={answering.task} clear={t("不答复它，改为提新的要求")} disabled={disabled || answering.busy} onClear={() => answering.set(false)} />}
        {answers && <button type="button" className="mark-switch" disabled={disabled || answering.busy} onClick={() => {
          answering.set(false);
          if (!always) mark.set(null);
        }}><Plus className="i" />{t("新建任务")}</button>}
        {answers && answering.about && (
          <span className="tag" aria-live="polite">{answering.about.back ? t("说的是打回的 {n} 项", { n: answering.about.n }) : t("说的是全部 {n} 项", { n: answering.about.n })}</span>
        )}
        {!answers && mark.on && takes && item && (
          <Chip label={item.label} badge={inside ? item.badge : undefined} clear={use?.needed ? t("取消选中「{name}」", { name: item.label }) : t("不修改它，改为新建")} disabled={disabled} onClear={() => { onClearThings(); mark.set(null); }} />
        )}
        {shownPictures.map((picture, i) => (
          <span key={picture.key} className="mark-picture">
            <button type="button" title={t("放大 {name}", { name: picture.label })} onClick={picture.onOpen}>
              <img src={picture.src} alt={picture.label} /><span className="num">#{i + 1}</span>
            </button>
            <button type="button" className="tag-x" aria-label={t("移除 {name}", { name: picture.label })} disabled={disabled} onClick={picture.onClear}><X className="i" /></button>
          </span>
        ))}
        {shownThings.map((thing) => (
          <Chip key={thing.key} label={thing.label} badge={thing.badge} title={thing.title} clear={t("取消选中「{name}」", { name: thing.label })} disabled={disabled} onClear={thing.onClear} />
        ))}
        {use?.needed && !mark.on && <span key={String(refused)} className={"mark-note" + (refused ? " is-refused" : "")} role={refused ? "alert" : undefined}>{t("这个工作流只能修改，先选中要修改的内容")}</span>}
        {mark.on && !takes && <span className="mark-note">{t("这个工作流只能新建，选中的内容不会用到")}</span>}
        {use?.field && mark.on && things.length + pictures.length > 0 && <span className="mark-note">{t("这个工作流改的是整个内容，里面选中的部分不会用到")}</span>}
        {!answers && !always && !mark.on && takes && item && <Switch words={(name) => t("改为修改「{name}」", { name })} name={item.label} disabled={disabled} onClick={() => mark.set(item.id)} />}
        {answering && !answers && <Switch words={(name) => t("答复「{name}」", { name })} name={answering.title} waits disabled={disabled} onClick={() => answering.set(true)} />}
      </div>
      {children}
      {picks > 1 && <button type="button" className="mark-switch" disabled={disabled} onClick={onClearThings}>{t("清空选择")}<span className="num">{picks}</span></button>}
    </div>
  );
}

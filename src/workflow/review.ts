import { handedIn, questionField, type AskedField, type QuestionField } from "./fields";
import type { DecisionAction, InterruptItem, InterruptRequest, ResumeDecision } from "./types";

/** What the person has set on the items and fields of an open question so far. */
export interface Review {
  items: Record<string, ItemState>;
  values: Record<string, unknown>;
  /** The item that was chosen, where one is to be picked. */
  picked: string | null;
}
export interface ItemState { ok: boolean; note: string; backend?: string }
export interface FrameNote { frame: number; note: string; target?: string }

/** Only the text tied to a movie is kept on disk. A changed or missing target must never
 * turn a note on one object into a request to change the entire picture. */
export function readFrameDraft(key: string, request: InterruptRequest): { notes: FrameNote[]; skipped: number } {
  const raw = localStorage.getItem(key);
  if (raw === null) return { notes: [], skipped: 0 };
  const rows: unknown = JSON.parse(raw);
  if (!Array.isArray(rows)) return { notes: [], skipped: 1 };
  const { count } = request.data!.clip as { count: number };
  const targets = request.data!.frameTargets as { id: string }[] | undefined;
  const notes = rows.filter((row): row is FrameNote =>
    row && Number.isInteger(row.frame) && row.frame >= 0 && row.frame < count && typeof row.note === "string"
    && Object.keys(row).every(k => k === "frame" || k === "note" || k === "target")
    && ("target" in row ? typeof row.target === "string" && targets?.some(t => t.id === row.target)
      : !targets || request.data!.frameTargetOptional === true));
  return { notes, skipped: rows.length - notes.length };
}

export function writeFrameDraft(key: string, rows: FrameNote[]) {
  if (rows.length) localStorage.setItem(key, JSON.stringify(rows));
  else localStorage.removeItem(key);
}

export function frameNotesOf(request: InterruptRequest, review: Review): FrameNote[] {
  return request.data?.clip && Array.isArray(review.values.frameNotes) ? review.values.frameNotes as FrameNote[] : [];
}
/** What a question of a workflow package asks for (core_daemon/workflow/kinds/person.py): to agree, to pick one entry, or to
 *  accept or send back single ones. Beside it `data` has `whole`, values to look at together. */
export type Ask = "confirm" | "pick" | "accept";
/** What the words in the box are said about: this many items, which the person sent back, or all of them. */
export interface About { n: number; back: boolean }

export const askOf = (request: InterruptRequest) => request.data?.ask as Ask | undefined;
export const fieldsOf = (request: InterruptRequest) => (Array.isArray(request.data?.fields) ? (request.data.fields as QuestionField[]).map(questionField) : []);
export const valueOf = ({ values }: Review, field: AskedField) => (field.id in values ? values[field.id] : field.value);
/** The outline of a model, which is corrected in the picture. */
export const asksOutline = (request: InterruptRequest) => request.domain === "model_3d" && !!request.data?.outline;
export const currentBackend = (item: InterruptItem) => {
  const backend = item.editableFields?.backend;
  return typeof backend === "string" && backend ? backend : undefined;
};

/** Nothing set yet, or what an answer that could not be used had set: it is there to be corrected. */
export function reviewOf(request: InterruptRequest, given: Omit<ResumeDecision, "interruptId"> | null): Review {
  const said = given?.itemDecisions ?? {};
  return {
    items: Object.fromEntries(request.items.filter((item) => item.id in said).map((item) => {
      const { accept, note, backend } = said[item.id];
      return [item.id, { ok: accept, note: note ?? "", backend: backend ?? currentBackend(item) }];
    })),
    values: { ...given?.formValues },
    picked: request.items.find((item) => said[item.id]?.pick)?.id ?? null,
  };
}

/** A take the measurements found nothing on is kept until the person says otherwise. */
export const stateOf = (request: InterruptRequest, review: Review, item: InterruptItem): ItemState =>
  review.items[item.id] ?? { ok: request.kind !== "audio_review" || item.status === "pending", note: "", backend: currentBackend(item) };

/** The items marked as sent back. Takes of a sound are kept or left out, never sent back one by one. */
export function sentBack(request: InterruptRequest, review: Review): InterruptItem[] {
  const ask = askOf(request);
  return request.kind === "audio_review" || ask === "pick" || ask === "confirm" ? [] : request.items.filter((item) => !stateOf(request, review, item).ok);
}

/** Null where the question shows no more than one thing. */
export function aboutOf(request: InterruptRequest, review: Review): About | null {
  if ((request.kind !== "gallery_review" && request.kind !== "audio_review") || request.items.length < 2) return null;
  const back = sentBack(request, review).length;
  return { n: back || request.items.length, back: back > 0 };
}

/** What an answer with this action says about the items and fields. */
export function verdictsOf(request: InterruptRequest, review: Review, action: DecisionAction): Pick<ResumeDecision, "itemDecisions" | "formValues"> {
  const ask = askOf(request), audio = request.kind === "audio_review", fields = fieldsOf(request), { values, picked } = review;
  const decisions = () => Object.fromEntries(request.items.map((item) => {
    const s = stateOf(request, review, item);
    const d: { accept: boolean; note?: string; backend?: string } = { accept: s.ok };
    if (!audio && !s.ok && s.note.trim()) d.note = s.note.trim();
    if (s.backend && s.backend !== currentBackend(item)) d.backend = s.backend;
    return [item.id, d];
  }));
  return {
    ...(ask === "pick" ? (action === "approve" ? { itemDecisions: { [picked!]: { accept: true, pick: true } } } : {})
      : request.items.length > 0 && ask !== "confirm" ? { itemDecisions: decisions() } : {}),
    ...(fields.length > 0 ? { formValues: Object.fromEntries(fields.map((f) => [f.id, handedIn(f, valueOf(review, f))])) }
      : (audio && Object.keys(values).length > 0) || (asksOutline(request) && action === "review") ? { formValues: values } : {}),
  };
}

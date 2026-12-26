import { useCallback, useSyncExternalStore } from "react";
import { projectDraftKey } from "../projects";
import { isOpen, type AskedField } from "./fields";
import type { Refusal } from "./PaidStart";
import type { PaidWorkflow } from "./types";

/**
 * What a person has filled in on the start form of a paid workflow. It stays while the page is open: when the form is
 * folded, another workflow or workshop is looked at, or a start was refused.
 */
export interface FilledForm {
  readonly versionId: string;
  /** Each field as it was declared when it was filled in: after a new version only what still fits stays. */
  readonly declared: Record<string, string>;
  readonly values: Record<string, unknown>;
  readonly open: boolean;
  /** A start was tried: from then on every field says what is wrong with it. */
  readonly tried: boolean;
  /** What the daemon said about a value, for as long as that one stands there. */
  readonly said: Record<string, { value: unknown; reason: string }>;
  readonly refusal: Refusal | null;
}

const forms = new Map<string, FilledForm>();
const listeners = new Set<() => void>();
const keyOf = (paid: PaidWorkflow) => projectDraftKey(paid.id);

function formOf(paid: PaidWorkflow): FilledForm {
  const old = forms.get(keyOf(paid));
  if (old?.versionId === paid.versionId) return old;
  const declared = Object.fromEntries(Object.entries(paid.front.input).map(([name, field]) => [name, JSON.stringify(field)]));
  const values = Object.fromEntries(Object.entries(old?.values ?? {}).filter(([name]) => declared[name] === old!.declared[name]));
  // Picking the workflow opens it (`useStartForm`), and so does a new version of it. One that was picked before the page was
  // loaded is folded: a run may be waiting for an answer in the room above it.
  const form: FilledForm = { versionId: paid.versionId, declared, values, open: old !== undefined, tried: false, said: {}, refusal: old?.refusal ?? null };
  forms.set(keyOf(paid), form);
  return form;
}

export type ChangeForm = (change: Partial<FilledForm> | ((form: FilledForm) => Partial<FilledForm>)) => void;

const NOTHING = () => null;
export function useFilledForm(paid: PaidWorkflow | null): [FilledForm | null, ChangeForm] {
  const form = useSyncExternalStore(
    useCallback((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, []),
    paid ? () => formOf(paid) : NOTHING);
  const change = useCallback<ChangeForm>((next) => {
    if (!paid) return;
    const now = formOf(paid);
    forms.set(keyOf(paid), { ...now, ...(typeof next === "function" ? next(now) : next) });
    listeners.forEach((listener) => listener());
  }, [paid]);
  return [form, change];
}

export const valueOf = (form: FilledForm, field: AskedField): unknown => (field.id in form.values ? form.values[field.id] : field.value);

/** After a start: the choices stay for the next one, what was written and handed in was for this one. */
export const chosenOnly = (form: FilledForm, fields: AskedField[]): Record<string, unknown> =>
  Object.fromEntries(fields.filter((f) => f.options && !isOpen(f, valueOf(form, f)) && f.id in form.values).map((f) => [f.id, form.values[f.id]]));

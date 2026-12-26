import { useCallback, useEffect, useMemo, useState } from "react";
import { getLocale, t, useLocale } from "../i18n";
import { messageOf } from "../useProduction";
import { workflowApi } from "./api";
import type { PaidWorkflow, PaidWorkflows, WorkflowDefinition, WorkflowDomain, WorkflowStarts } from "./types";

/** Buttons whose input only this one workflow takes (a finished effect graph, a high model to derive from) name it. */
export const STANDARD_MODEL = "model_3d.standard";
export const STANDARD_VFX = "vfx.standard";

const CHOICE_EVENT = "assetstudio:workflow-choice";
const choiceKey = (domain: WorkflowDomain, starts: WorkflowStarts) => `asset-studio.workflow.choice.${domain}.${starts}`;

let cache: { locale: string; job: Promise<WorkflowDefinition[]> } | null = null;
/** The workflows that ship with the app, in the interface language. */
export function loadDefinitions(): Promise<WorkflowDefinition[]> {
  const locale = getLocale();
  if (cache?.locale !== locale) cache = { locale, job: workflowApi.definitions().catch((err) => { cache = null; throw err; }) };
  return cache.job;
}

export const AGAIN_MS = 5000;
/** The workflows that ship with the app. Read again until the daemon answers. */
function useOwnDefinitions(): { all: WorkflowDefinition[] | null; error: string } {
  const [locale] = useLocale();
  const [all, setAll] = useState<WorkflowDefinition[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const read = () => void loadDefinitions()
      .then((got) => { if (alive) { setAll(got); setError(""); } })
      .catch((err) => { if (alive) { setError(messageOf(err)); timer = setTimeout(read, AGAIN_MS); } });
    read();
    return () => { alive = false; clearTimeout(timer); };
  }, [locale]);
  return { all, error };
}

/** One workflow by its id. One that does not ship with the app (a paid one) is asked for by itself when `open`, and again
 *  when `version` changes. Null while it is not there. */
export function useDefinition(id: string | null, open = true, version: number | null = null): { definition: WorkflowDefinition | null; error: string } {
  const [locale] = useLocale();
  const { all, error } = useOwnDefinitions();
  const own = all?.find((d) => d.id === id) ?? null;
  const wanted = open && all && !own ? id : null;
  const [opened, setOpened] = useState<WorkflowDefinition | null>(null);
  const [refused, setRefused] = useState("");
  useEffect(() => {
    setRefused("");
    if (!wanted) return;
    let alive = true;
    void workflowApi.definition(wanted)
      .then((d) => { if (alive) setOpened(d); })
      .catch((err) => { if (alive) setRefused(messageOf(err)); });
    return () => { alive = false; };
  }, [wanted, version, locale]);
  return { definition: own ?? (opened?.id === id ? opened : null), error: error || refused };
}

let paidCache: { locale: string; job: Promise<PaidWorkflows> } | null = null;
let watching = false;
/** The paid workflows and what this account may do with each; read again after a login or a renewal. */
export function loadPaid(refresh = false): Promise<PaidWorkflows> {
  if (!watching) {
    watching = true;
    window.addEventListener("studio-presets-changed", () => { paidCache = null; window.dispatchEvent(new Event(CHOICE_EVENT)); });
  }
  const locale = getLocale();
  if (paidCache?.locale !== locale || refresh) {
    const own: { locale: string; job: Promise<PaidWorkflows> } = { locale, job: workflowApi.paid(refresh).catch((err) => { if (paidCache === own) paidCache = null; throw err; }) };
    paidCache = own;
  }
  return paidCache.job;
}

/** Asks our server for the paid workflows once more, and has every place that shows them follow. */
export async function readPaidAgain(): Promise<void> {
  await loadPaid(true);
  window.dispatchEvent(new Event(CHOICE_EVENT));
}

/** Tests and settings that changed the registered workflows start from a clean cache. */
export function resetWorkflowCaches() { cache = null; paidCache = null; }

/** A workflow as lists offer it. */
export interface WorkflowOffer {
  id: string;
  domain: WorkflowDomain;
  starts: WorkflowStarts;
  label: string;
  summary: string;
  default: boolean;
  /** Only on paid ones. */
  paid?: PaidWorkflow;
}

const STARTS: readonly WorkflowStarts[] = ["prompt", "form", "edit", "action"];

/** Every workflow of a workshop, or only those that start the given way: those that make something new first, a default
 *  before the others of its kind, the paid ones last. */
export function offersOf(all: WorkflowDefinition[], paid: PaidWorkflow[], domain: WorkflowDomain, starts?: WorkflowStarts): WorkflowOffer[] {
  const here = (w: { domain: WorkflowDomain; starts: WorkflowStarts }) => w.domain === domain && (!starts || w.starts === starts);
  const free = all.filter(here).sort((a, b) => STARTS.indexOf(a.starts) - STARTS.indexOf(b.starts) || Number(b.default) - Number(a.default));
  return [
    ...free.map(({ id, label, summary, starts: own, default: isDefault }) => ({ id, domain, starts: own, label, summary, default: isDefault })),
    ...paid.filter(here).map((w) => ({ id: w.id, domain, starts: w.starts, label: w.name, summary: w.description, default: false, paid: w })),
  ];
}

function stored(domain: WorkflowDomain, starts: WorkflowStarts): string | null {
  try { return localStorage.getItem(choiceKey(domain, starts)); } catch { return null; }
}

/** What the person picked for this workshop, else its default. A pick this app no longer has counts as none. */
function choiceIn(offered: WorkflowOffer[], picked: string | null): string | null {
  if (offered.some((d) => d.id === picked)) return picked;
  return offered.find((d) => d.default)?.id ?? null;
}

/** The workflow a make button starts: what the workshop's picker shows. Null when that is a paid one, which only its
 *  start form starts: the price stands there. Throws when the workshop has none. */
export async function chosenWorkflow(domain: WorkflowDomain, starts: WorkflowStarts): Promise<string | null> {
  const picked = stored(domain, starts);
  const free = await loadDefinitions();
  // Only a pick that is not one of the app's own needs the catalogue.
  const paid = picked && !free.some((d) => d.id === picked) ? (await loadPaid()).presets : [];
  const offered = offersOf(free, paid, domain, starts);
  const id = choiceIn(offered, picked);
  if (!id) throw new Error(t("这个工坊没有可用的工作流"));
  return offered.find((o) => o.id === id)!.paid ? null : id;
}

/** The workflow of a button that has neither the picker nor a start form beside it: one of the app's own, the one picked
 *  or else the workshop's default. */
export async function workflowWithoutForm(domain: WorkflowDomain, starts: WorkflowStarts): Promise<string> {
  const id = choiceIn(offersOf(await loadDefinitions(), [], domain, starts), stored(domain, starts));
  if (!id) throw new Error(t("这个工坊没有可用的工作流"));
  return id;
}

/** Makes this the workflow its workshop starts from now on. Throws where the browser keeps nothing. */
export function chooseWorkflow(domain: WorkflowDomain, starts: WorkflowStarts, id: string): void {
  localStorage.setItem(choiceKey(domain, starts), id);
  window.dispatchEvent(new Event(CHOICE_EVENT));
}

export interface Workflows {
  /** The ones that ship with the app, or null while they are not there. */
  all: WorkflowDefinition[] | null;
  /** Null while they are not read. */
  paid: PaidWorkflow[] | null;
  error: string;
  /** The paid workflows could not be read; the others work. */
  paidError: string;
}

/** The workflows of every workshop, kept up to date after a login or a renewal. */
export function useWorkflows(): Workflows {
  const [locale] = useLocale();
  const { all, error } = useOwnDefinitions();
  const [paid, setPaid] = useState<PaidWorkflow[] | null>(null);
  const [paidError, setPaidError] = useState("");
  useEffect(() => {
    let alive = true;
    const read = () => {
      void loadPaid()
        .then((got) => { if (alive) { setPaid(got.presets); setPaidError(""); } })
        .catch((err) => { if (alive) setPaidError(messageOf(err)); });
    };
    read();
    window.addEventListener(CHOICE_EVENT, read);
    return () => { alive = false; window.removeEventListener(CHOICE_EVENT, read); };
  }, [locale]);
  return { all, paid, error, paidError };
}

export interface WorkflowChoice {
  offered: WorkflowOffer[];
  /** A workflow id, or null while the workflows are not there. */
  chosen: string | null;
  choose: (id: string) => void;
  /** Why the workflows, or the one picked, could not be read. */
  error: string;
}

export function useWorkflowChoice(domain: WorkflowDomain, starts: WorkflowStarts): WorkflowChoice {
  const { all, paid, error, paidError } = useWorkflows();
  const [picked, setPicked] = useState<string | null>(null);
  const [failed, setFailed] = useState("");
  useEffect(() => {
    const read = () => setPicked(stored(domain, starts));
    read();
    // The same choice can be on screen twice (split view): both follow it.
    window.addEventListener(CHOICE_EVENT, read);
    window.addEventListener("storage", read);
    return () => { window.removeEventListener(CHOICE_EVENT, read); window.removeEventListener("storage", read); };
  }, [domain, starts]);

  const offered = useMemo(() => offersOf(all ?? [], paid ?? [], domain, starts), [all, paid, domain, starts]);
  const choose = useCallback((id: string) => {
    setPicked(id);
    try { chooseWorkflow(domain, starts, id); setFailed(""); } catch (err) { setFailed(messageOf(err)); }
  }, [domain, starts]);
  // What was picked is one of those that are not read yet, or could not be: nothing else is shown in its place.
  const absent = !paid && all && picked && !all.some((d) => d.id === picked);
  return { offered, chosen: absent ? null : choiceIn(offered, picked), choose, error: error || (absent && paidError) || failed };
}

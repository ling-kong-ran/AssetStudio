import { useCallback, useEffect, useMemo, useState } from "react";
import { t } from "../i18n";
import { presetBlockLabel, presetDescription, presetName, presetStateHint, type PresetEntry } from "../presets";
import { messageOf } from "../useProduction";
import { workflowApi } from "./api";
import type { PaidWorkflow, PaidWorkflows, WorkflowDefinition, WorkflowDomain, WorkflowStarts } from "./types";

/** Buttons whose input only this one workflow takes (a finished effect graph, a high model to derive from) name it. */
export const STANDARD_MODEL = "model_3d.standard";
export const STANDARD_VFX = "vfx.standard";
/** The value of "no workflow: the text goes to the agent", in workshops whose box works that way. */
export const TO_AGENT = "agent";

const CHOICE_EVENT = "assetstudio:workflow-choice";
const choiceKey = (domain: WorkflowDomain, starts: WorkflowStarts) => `asset-studio.workflow.choice.${domain}.${starts}`;

let cache: Promise<WorkflowDefinition[]> | null = null;
export function loadDefinitions(): Promise<WorkflowDefinition[]> {
  if (!cache) cache = workflowApi.definitions().catch((err) => { cache = null; throw err; });
  return cache;
}

let paidCache: Promise<PaidWorkflows> | null = null;
let watching = false;
/** The paid workflows and what this account may do with each; read again after a login, an unlock or a renewal. */
export function loadPaid(refresh = false): Promise<PaidWorkflows> {
  if (!watching) {
    watching = true;
    window.addEventListener("studio-presets-changed", () => { paidCache = null; window.dispatchEvent(new Event(CHOICE_EVENT)); });
  }
  if (!paidCache || refresh) {
    const job: Promise<PaidWorkflows> = workflowApi.paid(refresh).catch((err) => { if (paidCache === job) paidCache = null; throw err; });
    paidCache = job;
  }
  return paidCache;
}

/** Tests and settings that changed the registered workflows start from a clean cache. */
export function resetWorkflowCaches() { cache = null; paidCache = null; }

/** One entry of a workshop's picker. */
export interface WorkflowOffer {
  id: string;
  label: string;
  summary: string;
  default: boolean;
  /** Only on paid ones. */
  paid?: PaidWorkflow;
}

const asPreset = (w: PaidWorkflow): PresetEntry => ({ ...w, access: w.access === "login" ? undefined : w.access, state: w.access === "login" ? "login" : w.state });

/** Why a paid workflow cannot be used now: a word for the picker and a sentence. Null when it can. */
export function paidBlock(w: PaidWorkflow): { label: string; hint: string } | null {
  if (w.fits === "client_outdated") return { label: t("需要更新客户端"), hint: t("这个工作流需要新版客户端，请先更新 AssetStudio") };
  if (w.fits === "pack_outdated") return { label: t("暂不可用"), hint: t("这个工作流还没有适配当前版本的客户端，暂时不能用") };
  const preset = asPreset(w);
  const label = presetBlockLabel(preset);
  return label ? { label, hint: presetStateHint(preset) } : null;
}

/** What a workshop offers for starting the given way: its default first, the paid ones last. */
export function offersOf(all: WorkflowDefinition[], paid: PaidWorkflow[], domain: WorkflowDomain, starts: WorkflowStarts): WorkflowOffer[] {
  const free = all.filter((d) => d.domain === domain && d.starts === starts).sort((a, b) => Number(b.default) - Number(a.default));
  return [
    ...free.map(({ id, label, summary, default: isDefault }) => ({ id, label, summary, default: isDefault })),
    ...paid.filter((w) => w.domain === domain && w.starts === starts)
      .map((w) => ({ id: w.id, label: presetName(w), summary: presetDescription(w), default: false, paid: w })),
  ];
}

function stored(domain: WorkflowDomain, starts: WorkflowStarts): string | null {
  try { return localStorage.getItem(choiceKey(domain, starts)); } catch { return null; }
}

/** What the person picked for this workshop, else its default. A pick this app no longer has counts as none. */
function choiceIn(offered: WorkflowOffer[], picked: string | null, agent: boolean): string | null {
  if (agent && picked === TO_AGENT) return TO_AGENT;
  if (offered.some((d) => d.id === picked)) return picked;
  return agent ? TO_AGENT : offered.find((d) => d.default)?.id ?? null;
}

/** The workflow a make button starts: what the workshop's picker shows. Throws when the workshop has none, or when the
 *  one picked is a paid one this account cannot use now. */
export async function chosenWorkflow(domain: WorkflowDomain, starts: WorkflowStarts): Promise<string> {
  const picked = stored(domain, starts);
  const free = await loadDefinitions();
  // Only a pick that is not one of the app's own needs the catalogue.
  const paid = picked && !free.some((d) => d.id === picked) ? (await loadPaid()).workflows : [];
  const offered = offersOf(free, paid, domain, starts);
  const id = choiceIn(offered, picked, false);
  if (!id) throw new Error(t("这个工坊没有可用的工作流"));
  const own = offered.find((o) => o.id === id)?.paid;
  const block = own && paidBlock(own);
  if (block) throw new Error(block.hint);
  return id;
}

export interface WorkflowChoice {
  offered: WorkflowOffer[];
  /** A workflow id, `TO_AGENT`, or null while the definitions are not there. */
  chosen: string | null;
  /** Why the chosen one cannot be started now, or "". */
  blocked: string;
  choose: (id: string) => void;
  error: string;
  /** The paid workflows could not be read; the others work. */
  paidError: string;
}

/** `agent`: the box of this workshop goes to the agent unless a workflow is picked. No domain: nothing to choose. */
export function useWorkflowChoice(domain: WorkflowDomain | undefined, starts: WorkflowStarts, agent = false): WorkflowChoice {
  const [all, setAll] = useState<WorkflowDefinition[]>([]);
  const [paid, setPaid] = useState<PaidWorkflow[]>([]);
  const [error, setError] = useState("");
  const [paidError, setPaidError] = useState("");
  const [picked, setPicked] = useState<string | null>(null);

  useEffect(() => {
    if (!domain) return;
    let alive = true;
    void loadDefinitions()
      .then((got) => { if (alive) { setAll(got); setError(""); } })
      .catch((err) => { if (alive) setError(messageOf(err)); });
    const read = () => {
      setPicked(stored(domain, starts));
      void loadPaid()
        .then((got) => { if (alive) { setPaid(got.workflows); setPaidError(""); } })
        .catch((err) => { if (alive) setPaidError(messageOf(err)); });
    };
    read();
    // The same choice can be on screen twice (split view): both follow it.
    window.addEventListener(CHOICE_EVENT, read);
    window.addEventListener("storage", read);
    return () => {
      alive = false;
      window.removeEventListener(CHOICE_EVENT, read);
      window.removeEventListener("storage", read);
    };
  }, [domain, starts]);

  const offered = useMemo(() => (domain ? offersOf(all, paid, domain, starts) : []), [all, paid, domain, starts]);
  const choose = useCallback((id: string) => {
    if (!domain) return;
    setPicked(id);
    try {
      localStorage.setItem(choiceKey(domain, starts), id);
      window.dispatchEvent(new Event(CHOICE_EVENT));
    } catch (err) { setError(messageOf(err)); }
  }, [domain, starts]);
  const chosen = domain ? choiceIn(offered, picked, agent) : null;
  const own = offered.find((o) => o.id === chosen)?.paid;
  return { offered, chosen, blocked: (own && paidBlock(own)?.hint) || "", choose, error, paidError };
}

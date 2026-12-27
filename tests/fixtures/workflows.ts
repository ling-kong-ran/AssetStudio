import { expect, type Page, type Route } from "@playwright/test";
import { servePresets, type Row } from "./presets";

export const SLOW = 90_000;

interface Def { id: string; domain: string; label: string; [more: string]: unknown }
/** The workflow the app brings for each workshop. */
export const STANDARD: Def[] = ["model_3d", "motion", "vfx", "sfx", "ui", "scene"].map((domain) => ({ id: domain + ".standard", domain, label: "自带的" }));

/** One step of a workflow as the daemon describes it. */
export const step = (id: string, label: string, stage: string, by: string, extra: object = {}) =>
  ({ id, label, stage, by, saves: label + "的结果", redo: "重做" + label, when: ["new", "change", "deliver"], canReview: true, skills: [], returnsTo: [], nextNodes: [], hears: [], exports: false, ...extra });

/** Stands in for the daemon's workflows: the runs it starts go on until `finish`, and everything it was asked is kept. */
export class Fake {
  started: Array<{ workflow: string; title?: string; input: Record<string, unknown> }> = [];
  runs: Array<Record<string, unknown>> = [];
  defaults = { mode: "auto", spendCap: {}, workflows: {} as Record<string, string>, stops: {} as Record<string, Record<string, boolean>> };
  refuse = "";
  paid: Row[] = [];
  /** The built-in motions of the library. */
  motions: Row[] = [];
  /** What the catalogue answers instead of a list. */
  paidFails = false;
  /** How many of its entries cannot be read. */
  paidSkipped = 0;
  opened: string[] = [];
  again: string[] = [];
  answers: Array<Record<string, unknown>> = [];
  constructor(public defs: Def[]) {}

  run(id: string, workflow: string, extra: Record<string, unknown> = {}) {
    const d = this.defs.find((x) => x.id === workflow) ?? this.paid.filter((x) => x.id === workflow).map((x) => ({ label: x.name as string }))[0];
    return {
      id, domain: (this.paid.find((x) => x.id === workflow)?.domain as string) ?? workflow.split(".")[0], workflow, workflowVersion: 1, workflowLabel: d?.label ?? null, fits: !!d, unfit: null, stopping: false, title: "测试运行", status: "running",
      currentNode: null, currentLabel: null, assetId: null, error: null, createdAt: Date.now() / 1000, updatedAt: Date.now() / 1000, mode: "auto",
      paid: this.paid.some((x) => x.id === workflow), ended: false, closed: false, refundUntil: [], touchUp: false, deliveries: [], recoverable: false, restartable: !!d, pending: 0, passed: null, input: { prompt: "原来的说明" }, stages: [{ id: "make", label: "制作" }],
      nodes: [{ id: "make", label: "制作", stage: "make", by: "ai", saves: "", redo: "", stops: false, status: "running", startedAt: 1, seconds: null, times: 0, progress: null, hears: [], entries: [], canRedo: false, exports: false }], children: [], interrupts: [], history: [], doubts: [],
      spent: {}, policy: { mode: "auto", stops: {}, spendCap: {} }, digest: null, lastSeq: 0, ...extra,
    };
  }

  /** The newest run is done, as the page hears it: by an event. */
  finish(digest: Record<string, unknown>) {
    Object.assign(this.runs[0], { status: "completed", passed: true, digest, assetId: digest.assetId ?? null, lastSeq: 1 });
  }

  /** The newest run stops with a question. */
  ask(question: Record<string, unknown>) {
    const run = this.runs[0];
    Object.assign(run, { status: "waiting_human", pending: 1, lastSeq: (run.lastSeq as number) + 1,
      interrupts: [{ interruptId: "q-1", runId: run.id, domain: run.domain, nodeId: "make", kind: "viewport_review", items: [], assetId: null, createdAt: 1, expiresAt: null, data: {}, ...question }] });
  }

  async handle(route: Route) {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname.replace("/__studio/api", "");
    const json = (body: object, status = 200) => route.fulfill({ status, json: body });
    if (path === "/workflow/definitions") {
      return json({ definitions: this.defs.map((d) => ({ version: 1, summary: "", stages: [], nodes: [], keyStops: [], everyStops: [], ...d })) });
    }
    if (path.startsWith("/workflow/definitions/")) {
      const id = decodeURIComponent(path.slice("/workflow/definitions/".length));
      this.opened.push(id);
      return json({ definition: { id, domain: "vfx", label: "像素爆炸", version: 1, summary: "", stages: [{ id: "make", label: "制作" }], keyStops: ["make"], everyStops: ["make"],
        nodes: [step("make", "制作", "make", "ai")] } });
    }
    if (path === "/workflow/defaults") {
      if (req.method() === "PUT") {
        const { workflows, stops, ...rest } = req.postDataJSON();
        this.defaults = { ...this.defaults, ...rest, workflows: { ...this.defaults.workflows, ...workflows }, stops: { ...this.defaults.stops, ...stops } };
      }
      return json({ defaults: this.defaults });
    }
    if (path === "/workflow/channels") return json({ channels: { desktop: { enabled: false, delaySeconds: 30, available: true }, webhook: { enabled: false, url: "", secretMasked: null, includePaths: false } } });
    if (path === "/workflow/providers") return json({ providers: [] });
    if (path === "/workflow/runs" && req.method() === "POST") {
      const body = req.postDataJSON();
      if (this.refuse) return json({ code: "BAD", detail: this.refuse }, 422);
      this.started.push(body);
      const run = this.run("run-" + this.started.length, body.workflow);
      this.runs.unshift(run);
      return json({ run });
    }
    if (path === "/workflow/runs") {
      const domain = url.searchParams.get("domain");
      const project = req.headers()["x-studio-project"];  // none until the page has read the projects: then it is the one in use
      return json({ runs: this.runs.filter((r) => (!domain || r.domain === domain) && (!r.projectId || !project || r.projectId === project)) });
    }
    const old = path.match(/^\/workflow\/runs\/([^/]+)\/again$/);
    if (old && req.method() === "POST") {
      this.again.push(old[1]);
      const run = this.run("again-" + this.again.length, this.runs.find((r) => r.id === old[1])!.workflow as string);
      this.runs.unshift(run);
      return json({ run });
    }
    const stopped = path.match(/^\/workflow\/runs\/([^/]+)\/cancel$/);
    if (stopped) return json({ run: Object.assign(this.runs.find((r) => r.id === stopped[1])!, { status: "cancelled", pending: 0, interrupts: [] }) });
    const told = path.match(/^\/workflow\/runs\/([^/]+)\/resume$/);
    if (told) {
      this.answers.push(req.postDataJSON());
      const run = Object.assign(this.runs.find((r) => r.id === told[1])!, { status: "running", pending: 0, interrupts: [] });
      return json({ run });
    }
    const m = path.match(/^\/workflow\/runs\/([^/]+)(\/events)?$/);
    if (m) {
      const run = this.runs.find((r) => r.id === m[1]);
      if (m[2]) {
        const fresh = () => run && Number(url.searchParams.get("after") ?? 0) < (run.lastSeq as number);
        if (!fresh()) await new Promise((r) => setTimeout(r, 800));
        return json({ events: fresh() ? [{ seq: run!.lastSeq, runId: run!.id, rootRunId: run!.id, nodeId: null, kind: "run_status", payload: {}, ts: 1 }] : [], lastSeq: run?.lastSeq ?? 0 });
      }
      return run ? json({ run }) : json({ message: "none" }, 404);
    }
    if (path === "/workflow/presence") return json({ ok: true });
    return route.fallback();
  }
}

/** Opens a workshop against the fake. Returns the queries of the requests for the paid workflows, in order. */
export async function openWith(page: Page, fake: Fake, tab: string) {
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  await page.route("**/__studio/api/workflow/**", (r) => fake.handle(r));
  const asked = await servePresets(page, () => ({
    rows: { workflow: fake.paid, motion: fake.motions }, skipped: fake.paidSkipped,
    ...(fake.paidFails ? { fails: { status: 502, code: "BAD", detail: "目录打不开" } } : {}),
  }));
  await page.goto("/");
  const nav = page.getByRole("button", { name: tab, exact: true });
  await expect(async () => {
    await nav.click({ timeout: 20_000 });
    await expect(nav).toHaveAttribute("aria-current", "page");
  }).toPass({ timeout: SLOW });
  return asked;
}

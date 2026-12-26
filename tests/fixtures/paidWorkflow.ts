import type { Page, Route } from "@playwright/test";
import { readFileSync } from "node:fs";
import type { PackageFront, RunUse, WorkflowDefinition, WorkflowDomain, WorkflowEvent, WorkflowNode, WorkflowRunDetail } from "../../src/workflow/types";
import { servePresets, type Row } from "./presets";

// Stands in for the daemon with a paid workflow on offer: its row in the catalogue, the balance of the account, starts and what
// they are refused with, and one run with its use. The public part is that of the sample package of the backend tests
// (tests/backend/helpers/data/workflow_package); tests/backend/workflow/test_workflow_package_build.py keeps the file the same as what the daemon makes of it.

/** The sample as it is: its form has a field for what is marked in the 3D workshop, and its steps say in which kind of run they come up. */
export const MARKED = JSON.parse(readFileSync("tests/fixtures/workflowPackageFront.json", "utf8")) as PackageFront;
/** The same as a package of any workshop, which takes nothing that is marked: the field is one like the others, and no step says more. */
export const FRONT: PackageFront = {
  ...MARKED,
  input: Object.fromEntries(Object.entries(MARKED.input).map(([id, { box, ...field }]) => [id, box && box !== "mark" ? { ...field, box } : field])),
  graphs: Object.fromEntries(Object.entries(MARKED.graphs).map(([id, graph]) => [id, { ...graph, steps: graph.steps.map(({ when: _, ...step }) => step) }])) as PackageFront["graphs"],
};
export const PRICE = 40;
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");

type Said = Record<string, string>;

/** Any type a form can have, beside those the sample package uses. */
export const EVERY_TYPE: PackageFront["input"] = {
  words: { type: "string", minLength: 1, maxLength: 40, label: { "zh-CN": "一行字", en: "Words" } },
  story: { type: "string", maxLength: 4000, box: "text", label: { "zh-CN": "一段话", en: "Story" } },
  size: { type: "number", minimum: 0.5, maximum: 3, default: 1.5, label: { "zh-CN": "大小", en: "Size" } },
  loop: { type: "boolean", default: false, label: { "zh-CN": "循环", en: "Loops" } },
  parts: { type: "array", items: { type: "string", enum: ["head", "tail"] }, minItems: 1, label: { "zh-CN": "做哪些", en: "Parts" }, names: { head: { "zh-CN": "开头", en: "Head" }, tail: { "zh-CN": "结尾", en: "Tail" } } },
  colours: { type: "array", items: { type: "string", format: "color" }, maxItems: 3, default: [], label: { "zh-CN": "几种颜色", en: "Colours" } },
  tone: { type: ["string", "null"], format: "sound", default: null, label: { "zh-CN": "一段声音", en: "A sound" } },
  clip: { type: ["string", "null"], format: "video", default: null, label: { "zh-CN": "一段视频", en: "A video" } },
  paperwork: { type: "array", items: { type: "string", format: "file" }, maxItems: 2, default: [], label: { "zh-CN": "几份文件", en: "Files" } },
} as unknown as PackageFront["input"];

export function paidRow(extra: Partial<Row> & { front?: PackageFront } = {}): Row {
  const name = (extra.name as string) ?? "图鉴", description = "按条目画出一本小图鉴";
  return {
    id: "workflow.guide", assetId: "workflow.guide", family: "workflow", name, description, i18n: { "zh-CN": { name, description } },
    tags: [], tagLabels: [], drop: null, thumb: false, bundled: false, delisted: false, tier: "paid", price: PRICE, access: "per_use", state: "locked", unlocked: false,
    subscriptionRequired: false, subscriptionLapsed: false, progress: null, domain: "vfx", version: 1, versionId: "v1", front: FRONT, ...extra,
  } as Row;
}

type Refused = { status: number; code: string; detail: string; [more: string]: unknown };
export interface Sent { method: string; path: string; body: any }

export class PaidDaemon {
  free: WorkflowDefinition[];
  rows: Row[];
  credits = 120;
  signedIn = true;
  /** What the next start is refused with. */
  refuses: Refused | null = null;
  sent: Sent[] = [];
  run: WorkflowRunDetail | null = null;
  use: Exclude<RunUse, { state: "unpaid" }> | null = null;
  useFails = false;
  /** The answer to going back, going on and answering a question; null: they are taken. */
  declines: Refused | null = null;
  /** What the end of the use is refused with. */
  keeps: Refused | null = null;
  catalogue: URLSearchParams[] = [];
  /** What the file route answers, by path; a picture for all others. */
  files: Record<string, { body: string | Buffer; type: string }> = {};
  /** The language of the daemon's own texts. */
  locale = "zh-CN";
  outputs: Record<string, { values: Record<string, unknown>; files: unknown[] }> = {};
  private events: WorkflowEvent[] = [];

  constructor(public domain: WorkflowDomain = "vfx", rows: Row[] = [paidRow({ domain })]) {
    this.rows = rows;
    this.free = [{
      id: domain + ".standard", domain, label: "自带的", version: 1, summary: "", stages: [{ id: "make", label: "制作" }], keyStops: [], everyStops: [],
      nodes: [{ id: "make", label: "制作", stage: "make", by: "ai", saves: "", redo: "", when: ["new", "change"], canReview: false, skills: [], returnsTo: [], nextNodes: [], hears: [], exports: false }],
    } as unknown as WorkflowDefinition];
  }

  definition(row: Row): WorkflowDefinition {
    const front = row.front as PackageFront, steps = front.graphs.main.steps as Array<{ id: string; kind: string; stage: string; label: Said; leads: Array<string | null>; stop: string | null; reads: string[]; when?: string[]; exports: boolean }>;
    const said = (texts: Said) => texts[this.locale] ?? texts.en;
    const by: Record<string, string> = { person: "person", ask: "ai", draw: "ai", agent: "ai" };
    return {
      id: row.id, domain: row.domain, label: row.name, summary: row.description, version: row.version,
      stages: (front as unknown as { stages: Array<{ id: string; label: Said }> }).stages.map((stage) => ({ id: stage.id, label: said(stage.label) })),
      keyStops: steps.filter((s) => s.stop === "key" || s.stop === "always").map((s) => s.id), everyStops: steps.filter((s) => s.stop).map((s) => s.id),
      nodes: steps.map((s, n) => ({
        id: s.id, label: said(s.label), stage: s.stage, by: by[s.kind] ?? "program", saves: "", redo: "", when: s.when ?? ["new"], canReview: s.stop !== null, skills: [], hears: s.reads, exports: s.exports,
        returnsTo: s.leads.filter((to) => to && steps.findIndex((one) => one.id === to) < n), nextNodes: s.leads.filter((to) => to && steps.findIndex((one) => one.id === to) > n),
      })),
    } as unknown as WorkflowDefinition;
  }

  /** The run of the offered workflow, or of the one that `more` names, standing at `at` (null: all steps are done). */
  begin(status: WorkflowRunDetail["status"], at: string | null, more: Partial<WorkflowRunDetail> = {}): WorkflowRunDetail {
    const free = this.free.find((one) => one.id === more.workflow), row = this.rows.find((one) => one.id === more.workflow) ?? this.rows[0];
    const defn = free ?? this.definition(row), place = defn.nodes.findIndex((n) => n.id === at), now = Date.now() / 1000;
    const nodes = defn.nodes.map((node, n) => ({
      ...node, stops: defn.keyStops.includes(node.id), times: place < 0 || n < place ? 1 : 0, startedAt: 1, seconds: 3, progress: null, entries: [], canRedo: (place < 0 || n < place) && status !== "running",
      status: place < 0 || n < place ? "done" : n > place ? "pending" : status === "waiting_human" ? "waiting" : status === "failed" ? "failed" : "running",
    })) as unknown as WorkflowNode[];
    const over = status === "completed";
    this.run = {
      id: "p1", workflow: defn.id, workflowVersion: 1, workflowLabel: defn.label, fits: true, unfit: null, domain: this.domain, title: "厨房里的东西", status, currentNode: at,
      currentLabel: defn.nodes[place]?.label ?? null, assetId: null, error: null, createdAt: now - 90, updatedAt: now, mode: "key", paid: !free, ended: false, closed: false, recoverable: !over, restartable: true,
      pending: 0, passed: over ? true : null, touchUp: false, deliveries: [], stopping: false, refundUntil: free ? [] : (row.front as PackageFront).cloud.first, input: {}, stages: defn.stages, nodes, children: [],
      interrupts: [], history: [], doubts: [], spent: {}, policy: { mode: "key", stops: {}, maxRework: 2, spendCap: {} }, digest: null, lastSeq: 0, ...more,
    } as unknown as WorkflowRunDetail;
    this.use ??= { state: "paid", price: PRICE, credits: this.credits, closesAt: now + 14 * 86_400, exportedAt: null };
    return this.run;
  }

  /** Something happened in the run: the page reads it again. */
  tell() {
    const seq = this.run!.lastSeq = this.events.length + 1;
    this.events.push({ seq, runId: "p1", rootRunId: "p1", nodeId: null, kind: "log", payload: { message: "…" }, ts: seq } as WorkflowEvent);
  }

  posts(path: RegExp): Sent[] { return this.sent.filter((one) => path.test(one.path)); }

  async handle(route: Route) {
    const req = route.request(), url = new URL(req.url()), path = url.pathname.replace("/__studio/api", ""), method = req.method();
    const json = (body: unknown, status = 200) => route.fulfill({ status, json: body as object });
    const refused = ({ status, ...body }: Refused) => json(body, status);
    let body: any = null;
    try { body = req.postDataJSON(); } catch { body = null; }
    if (method !== "GET" && !path.endsWith("/presence")) this.sent.push({ method, path, body });
    if (path === "/production/commercial/status") return json({ account: { signedIn: this.signedIn }, credits: this.credits });
    if (!path.startsWith("/workflow/")) return route.fallback();
    if (path === "/workflow/definitions") return json({ definitions: this.free });
    if (path.startsWith("/workflow/definitions/")) return json({ definition: this.definition(this.rows.find((row) => row.id === decodeURIComponent(path.split("/")[3]))!) });
    if (path === "/workflow/defaults") return json({ defaults: { mode: "auto", maxRework: 2, spendCap: {}, workflows: {}, stops: {} } });
    if (path === "/workflow/channels") return json({ channels: { desktop: { enabled: false, delaySeconds: 30, available: true }, webhook: { enabled: false, url: "", secretMasked: null, includePaths: false } } });
    if (path === "/workflow/providers") return json({ providers: [] });
    if (path === "/workflow/presence") return json({ ok: true });
    const wants = path === "/workflow/runs" || path.endsWith("/again");
    if (wants && method === "POST") {
      if (this.refuses) return refused(this.refuses);
      const row = this.rows.find((one) => one.id === (body.workflow ?? this.run?.workflow));
      if (row) this.credits -= row.price as number;
      this.use = null;
      return json({ run: this.begin("running", row ? "plan" : "make", { id: "p" + (this.posts(/^\/workflow\/runs(\/[^/]+\/again)?$/).length + 1), workflow: body.workflow ?? this.run!.workflow }) });
    }
    if (path === "/workflow/runs") return json({ runs: this.run && (url.searchParams.get("domain") ?? this.domain) === this.domain ? [this.run] : [] });
    if (path.startsWith("/workflow/packages/runs/")) {
      if (method === "GET") return this.useFails ? json({ code: "CLOUD_UNREACHABLE", detail: "连不上服务器" }, 503) : json(this.use);
      if (this.keeps) return refused(this.keeps);
      this.credits += PRICE;
      this.use = { price: PRICE, ...this.use, state: "refunded", credits: this.credits, closesAt: null, exportedAt: null };
      this.run = { ...this.run!, status: "cancelled", ended: true, recoverable: false, nodes: this.run!.nodes.map((n) => ({ ...n, canRedo: false })) };
      return json(this.use);
    }
    if (path.includes("/files/")) {
      const file = this.files[decodeURIComponent(path.split("/files/")[1])];
      return route.fulfill(file ? { body: file.body, contentType: file.type } : { body: PNG, contentType: "image/png" });
    }
    const one = path.match(/^\/workflow\/runs\/[^/]+(?:\/(\w+))?$/), action = one?.[1];
    if (!one) return route.fallback();
    if (action === "events") {
      const after = Number(url.searchParams.get("after"));
      await new Promise((done) => setTimeout(done, 700));
      return json({ events: this.events.filter((one) => one.seq > after), lastSeq: this.run?.lastSeq ?? 0 });
    }
    if (action === "outputs") {
      const nodes = (url.searchParams.get("nodes") ?? "").split(",").filter(Boolean);
      return json({ outputs: Object.fromEntries(nodes.map((id) => [id, { nodeId: id, label: id, items: this.outputs[id] ? [{ runId: this.run!.id, title: this.run!.title, status: "completed", componentId: null, at: 1, times: 1, ...this.outputs[id] }] : [] }])) });
    }
    if (method === "POST" && this.declines) return refused(this.declines);
    return json({ run: this.run });
  }

  /** `/workflow/…`, the catalogue and the balance are answered here, everything else is the app. */
  async serve(page: Page) {
    await page.route("**/__studio/api/workflow/**", (route) => this.handle(route));
    await page.route("**/__studio/api/production/commercial/status", (route) => this.handle(route));
    this.catalogue = await servePresets(page, () => ({ rows: { workflow: this.rows }, signedIn: this.signedIn }));
  }
}

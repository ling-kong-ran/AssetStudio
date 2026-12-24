import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { expect, test } from "@playwright/test";

const require = createRequire(import.meta.url);
const { validRoute } = require("../desktop/service.cjs") as {
  validRoute: (route: string, method: string) => boolean;
};
const { startWorkflowNotifications } = require("../desktop/workflowNotifications.cjs") as {
  startWorkflowNotifications: (options: {
    gateway: { request: (route: string, method?: string, body?: string) => Promise<FakeResponse> };
    Notification: typeof FakeNotification;
    getWindow: () => FakeWindow | null;
    openRun: (target: OpenRunPayload) => unknown;
    isSupported?: (() => boolean) | boolean;
    onError?: (error: Error) => void;
    setTimer?: (fn: () => void, ms: number) => number;
    clearTimer?: (id: number) => void;
  }) => { stop: () => void; syncWindow: () => void };
};

interface FakeResponse {
  ok: boolean;
  status: number;
  json?: () => Promise<unknown>;
  body?: { cancel: () => Promise<void> };
}

interface PendingMessage {
  id: number;
  event: "interrupt" | "done" | "failed" | "spend_cap" | "test" | "resolved";
  runId: string;
  interruptId: string | null;
  domain: string;
  nodeId: string | null;
  title: string;
  summary: string;
  link?: string;
  createdAt?: number;
}

interface OpenRunPayload {
  runId: string | null;
  interruptId: string | null;
  nodeId: string | null;
  domain: string | null;
}

interface RecordedRequest {
  route: string;
  method: string;
  body: unknown;
}

async function flushMicrotasks(): Promise<void> {
  await new Promise<void>((resolve) => setImmediate(resolve));
  await new Promise<void>((resolve) => setImmediate(resolve));
}

class FakeTimers {
  now = 0;
  private nextId = 1;
  private tasks = new Map<number, { fn: () => void; at: number; delay: number }>();

  setTimer = (fn: () => void, ms: number): number => {
    const id = this.nextId++;
    this.tasks.set(id, { fn, at: this.now + ms, delay: ms });
    return id;
  };

  clearTimer = (id: number): void => {
    this.tasks.delete(id);
  };

  get activeCount(): number {
    return this.tasks.size;
  }

  async advance(ms: number): Promise<void> {
    const target = this.now + ms;
    while (true) {
      let dueId: number | null = null;
      let dueTask: { fn: () => void; at: number; delay: number } | null = null;
      for (const [id, task] of this.tasks) {
        if (task.at <= target && (!dueTask || task.at < dueTask.at)) {
          dueId = id;
          dueTask = task;
        }
      }
      if (dueId === null || !dueTask) break;
      this.tasks.delete(dueId);
      this.now = dueTask.at;
      dueTask.fn();
      await flushMicrotasks();
    }
    this.now = target;
    await flushMicrotasks();
  }
}

class FakeNotification extends EventEmitter {
  static readonly instances: FakeNotification[] = [];
  static autoEmitShow = true;
  static supported = true;

  static isSupported(): boolean {
    return FakeNotification.supported;
  }

  static reset(): void {
    FakeNotification.instances.length = 0;
    FakeNotification.autoEmitShow = true;
    FakeNotification.supported = true;
  }

  readonly options: { title: string; body: string; silent: boolean };
  shown = false;
  closed = false;
  showCalls = 0;
  closeCalls = 0;

  constructor(options: { title: string; body: string; silent: boolean }) {
    super();
    this.options = options;
    FakeNotification.instances.push(this);
  }

  show(): void {
    this.showCalls++;
    this.shown = true;
    if (FakeNotification.autoEmitShow) {
      this.emit("show");
    }
  }

  close(): void {
    this.closeCalls++;
    this.closed = true;
    this.emit("close");
  }

  click(): void {
    this.emit("click");
  }
}

class FakeWindow {
  visible: boolean;
  minimized: boolean;
  focused: boolean;
  private destroyed = false;
  private readonly emitter = new EventEmitter();
  readonly calls: string[] = [];

  constructor({ visible = true, minimized = false, focused = true } = {}) {
    this.visible = visible;
    this.minimized = minimized;
    this.focused = focused;
  }

  private assertAlive(op: string): void {
    if (this.destroyed) {
      throw new Error(`Touched destroyed window via ${op}`);
    }
  }

  isDestroyed(): boolean {
    return this.destroyed;
  }

  isVisible(): boolean {
    this.assertAlive("isVisible");
    return this.visible;
  }

  isMinimized(): boolean {
    this.assertAlive("isMinimized");
    return this.minimized;
  }

  isFocused(): boolean {
    this.assertAlive("isFocused");
    return this.focused;
  }

  restore(): void {
    this.assertAlive("restore");
    this.calls.push("restore");
    this.minimized = false;
  }

  show(): void {
    this.assertAlive("show");
    this.calls.push("show");
    this.visible = true;
  }

  focus(): void {
    this.assertAlive("focus");
    this.calls.push("focus");
    this.focused = true;
  }

  on(event: string, listener: (...args: unknown[]) => void): this {
    this.assertAlive(`on(${event})`);
    this.emitter.on(event, listener);
    return this;
  }

  removeListener(event: string, listener: (...args: unknown[]) => void): this {
    this.assertAlive(`removeListener(${event})`);
    this.emitter.removeListener(event, listener);
    return this;
  }

  emit(event: string, ...args: unknown[]): boolean {
    return this.emitter.emit(event, ...args);
  }

  totalListenerCount(): number {
    return this.emitter.eventNames().reduce((sum, name) => sum + this.emitter.listenerCount(name), 0);
  }

  destroy(): void {
    this.destroyed = true;
    this.emitter.emit("closed");
  }

  destroySilently(): void {
    this.destroyed = true;
  }
}

class FakeGateway {
  readonly requests: RecordedRequest[] = [];
  private queuedMessages: PendingMessage[] = [];
  private customPendingHandler: ((route: string) => Promise<FakeResponse>) | null = null;
  respectAfter = true;

  enqueue(...messages: PendingMessage[]): void {
    this.queuedMessages.push(...messages);
  }

  setPendingHandler(handler: ((route: string) => Promise<FakeResponse>) | null): void {
    this.customPendingHandler = handler;
  }

  pendingRoutes(): string[] {
    return this.requests.filter((r) => r.route.startsWith("/workflow/desktop/pending")).map((r) => r.route);
  }

  acks(): Array<{ id: string; clicked: boolean }> {
    return this.requests
      .filter((r) => /^\/workflow\/desktop\/[^/]+\/ack$/.test(r.route))
      .map((r) => ({
        id: decodeURIComponent(r.route.split("/")[3]),
        clicked: Boolean((r.body as { clicked?: boolean })?.clicked),
      }));
  }

  presences(): boolean[] {
    return this.requests
      .filter((r) => r.route === "/workflow/presence")
      .map((r) => Boolean((r.body as { focused?: boolean })?.focused));
  }

  request = async (route: string, method = "GET", body?: string): Promise<FakeResponse> => {
    const parsedBody = typeof body === "string" ? JSON.parse(body) : undefined;
    this.requests.push({ route, method, body: parsedBody });

    if (route.startsWith("/workflow/desktop/pending")) {
      if (this.customPendingHandler) {
        return this.customPendingHandler(route);
      }
      const url = new URL(route, "http://localhost");
      const after = Number(url.searchParams.get("after") ?? "0");
      const messages = this.respectAfter
        ? this.queuedMessages.filter((m) => m.id > after)
        : [...this.queuedMessages];
      return {
        ok: true,
        status: 200,
        json: async () => ({ messages }),
        body: { cancel: async () => {} },
      };
    }

    return {
      ok: true,
      status: 200,
      json: async () => ({ ok: true }),
      body: { cancel: async () => {} },
    };
  };
}

function makeMessage(overrides: Partial<PendingMessage> & { id: number }): PendingMessage {
  return {
    event: "interrupt",
    runId: "run_1",
    interruptId: `int_${overrides.id}`,
    domain: "model_3d",
    nodeId: "blueprint",
    title: `Title ${overrides.id}`,
    summary: `Summary ${overrides.id}`,
    link: "/workflow/runs/run_1",
    createdAt: 1700000000 + overrides.id,
    ...overrides,
  };
}

/** The notifier running on fakes. `app.win` is the main window: a test may replace it or take it away. */
function start({ win = {}, messages = [], ...options }: {
  win?: ConstructorParameters<typeof FakeWindow>[0];
  messages?: PendingMessage[];
} & Partial<Parameters<typeof startWorkflowNotifications>[0]> = {}) {
  const timers = new FakeTimers(), gateway = new FakeGateway(), opened: OpenRunPayload[] = [];
  const app: { win: FakeWindow | null } = { win: new FakeWindow(win) };
  gateway.enqueue(...messages);
  const handle = startWorkflowNotifications({
    gateway, Notification: FakeNotification, getWindow: () => app.win, openRun: (target) => { opened.push(target); },
    isSupported: () => true, setTimer: timers.setTimer, clearTimer: timers.clearTimer, ...options,
  });
  return { timers, gateway, opened, app, handle };
}
const shown = FakeNotification.instances;
const UNFOCUSED = { focused: false };

test.beforeEach(() => {
  FakeNotification.reset();
});

test("service.cjs validRoute allows /workflow and /workflow/* and refuses invalid routes", () => {
  for (const [route, method] of [
    ["/workflow", "GET"],
    ["/workflow", "POST"],
    ["/workflow/", "GET"],
    ["/workflow/desktop/pending?after=0", "GET"],
    ["/workflow/desktop/42/ack", "POST"],
    ["/workflow/presence", "POST"],
    ["/workflow/runs/run_1:sheet:part/resume", "POST"],
    ["/workflow/runs/run_1/policy", "PUT"],
    ["/workflow/runs/run_1/edits", "PATCH"],
    ["/workflow/runs/run_1", "DELETE"],
    ["/health", "GET"],
    ["/assets", "GET"],
  ]) {
    expect(validRoute(route, method), `expected ${method} ${route} to be allowed`).toBe(true);
  }

  for (const [route, method] of [
    ["/workflows", "GET"],
    ["/workflow-extra", "GET"],
    ["/workflow/../ops/dashboard", "GET"],
    ["//workflow", "GET"],
    ["/workflow/runs#fragment", "GET"],
    ["/workflow/runs\\bad", "GET"],
    ["/workflow/runs\n/bad", "GET"],
    ["/ops/dashboard", "GET"],
    ["/cloud/account/login", "POST"],
    ["/workflow", "TRACE"],
    ["/workflow/presence", "HEAD"],
    ["http://localhost/workflow", "GET"],
  ]) {
    expect(validRoute(route, method), `expected ${method} ${route} to be refused`).toBe(false);
  }
  expect(validRoute(null as unknown as string, "GET")).toBe(false);
});

test("shows one notification per message, never duplicates, tracks highest id, and acks shown without click", async () => {
  // Out-of-order batch: highest id is 5, not 3.
  const { timers, gateway, opened, handle } = start({ win: UNFOCUSED, messages: [
    makeMessage({ id: 5, title: "High-poly review", summary: "Check seams on turret" }),
    makeMessage({ id: 3, event: "done", interruptId: null, nodeId: null, title: "Build complete", summary: "Ready for export" }),
  ] });
  await timers.advance(2000);
  expect(shown.map((n) => n.options)).toEqual([
    { title: "High-poly review", body: "Check seams on turret", silent: false },
    { title: "Build complete", body: "Ready for export", silent: false },
  ]);
  expect(gateway.acks()).toEqual([{ id: "5", clicked: false }, { id: "3", clicked: false }]);

  // The next poll asks from the highest id; a daemon that replays both all the same changes nothing.
  gateway.respectAfter = false;
  await timers.advance(2000);
  expect(gateway.pendingRoutes()).toEqual(["/workflow/desktop/pending?after=0", "/workflow/desktop/pending?after=5"]);
  expect(shown).toHaveLength(2);
  expect(gateway.acks()).toHaveLength(2);

  // Only a notification the system has shown is acked; one it rejected is not, and is forgotten.
  FakeNotification.autoEmitShow = false;
  gateway.respectAfter = true;
  gateway.enqueue(makeMessage({ id: 6 }), makeMessage({ id: 7 }));
  await timers.advance(2000);
  expect(shown).toHaveLength(4);
  expect(gateway.acks()).toHaveLength(2);
  shown[2].emit("show");
  shown[2].emit("show");
  shown[3].emit("failed");
  await flushMicrotasks();
  expect(gateway.acks().slice(2)).toEqual([{ id: "6", clicked: false }]);

  handle.stop();
  expect(shown.map((n) => n.closeCalls).slice(2)).toEqual([1, 0]);
  expect(opened).toEqual([]);
});

test("a click brings the window forward, whatever state it is in, opens the run and acks the click", async () => {
  const reported: string[] = [];
  const target = { runId: "run_42", interruptId: "int_blueprint", nodeId: "blueprint", domain: "vfx" };
  for (const [win, calls] of [
    [{ visible: false, minimized: true, focused: false }, ["restore", "show", "focus"]],
    [UNFOCUSED, ["show", "focus"]],
  ] as const) {
    FakeNotification.reset();
    const { timers, gateway, opened, app, handle } = start({ win, messages: [makeMessage({ id: 10, ...target })] });
    await timers.advance(2000);
    shown[0].click();
    await flushMicrotasks();
    expect(app.win!.calls).toEqual(calls);
    expect(opened).toEqual([target]);
    expect(gateway.acks()).toEqual([{ id: "10", clicked: false }, { id: "10", clicked: true }]);
    // It was let go of on the click, so stopping does not close it.
    handle.stop();
    expect(shown[0].closeCalls).toBe(0);
  }

  // No window (macOS): opening the run makes one, which is then watched. An opening that fails is reported.
  FakeNotification.reset();
  const run = start({ win: UNFOCUSED, messages: [makeMessage({ id: 1 }), makeMessage({ id: 2 })],
    openRun: async (to: OpenRunPayload) => {
      if (to.interruptId === "int_2") throw new Error("window could not be opened");
      run.app.win = new FakeWindow();
    },
    onError: (error) => reported.push(error.message) });
  await run.timers.advance(2000);
  run.app.win!.destroy();
  run.app.win = null;
  shown[0].click();
  await flushMicrotasks();
  expect(run.app.win!.totalListenerCount()).toBeGreaterThan(0);
  expect(reported).toEqual([]);
  shown[1].click();
  await flushMicrotasks();
  expect(reported).toEqual(["window could not be opened"]);
  expect(run.gateway.acks().filter((a) => a.clicked)).toEqual([{ id: "1", clicked: true }, { id: "2", clicked: true }]);
  run.handle.stop();
});

test("resolved event closes the matching notification and shows nothing", async () => {
  const { timers, gateway, handle } = start({ win: UNFOCUSED, messages: [makeMessage({ id: 1 }), makeMessage({ id: 2 })] });
  await timers.advance(2000);
  gateway.enqueue(
    makeMessage({ id: 3, event: "resolved", interruptId: "int_1" }),
    makeMessage({ id: 4, event: "resolved", interruptId: "int_missing" }),
  );
  await timers.advance(2000);
  expect(shown.map((n) => n.closeCalls)).toEqual([1, 0]);
  await timers.advance(2000);
  expect(gateway.pendingRoutes().at(-1)).toBe("/workflow/desktop/pending?after=4");
  handle.stop();
  expect(shown.map((n) => n.closeCalls)).toEqual([1, 1]);
});

test("poll errors back off to 10 s, recover to 2 s, never throw, and never overlap in-flight polls", async () => {
  const { timers, gateway, handle } = start({ win: UNFOCUSED });
  let mode: "reject" | "http500" | "ok" | "hang" = "reject";
  let release = () => {};
  let polls = 0;
  gateway.setPendingHandler(async () => {
    polls++;
    if (mode === "reject") throw new Error("ECONNREFUSED");
    if (mode === "hang") await new Promise<void>((resolve) => { release = resolve; });
    return { ok: mode !== "http500", status: mode === "http500" ? 500 : 200, json: async () => ({ messages: [] }), body: { cancel: async () => {} } };
  });
  // How the poll at the end of `wait` goes decides how long the next one takes to come.
  let count = 0;
  for (const [answer, wait] of [["reject", 2000], ["http500", 10_000], ["ok", 10_000], ["hang", 2000]] as const) {
    mode = answer;
    await timers.advance(wait - 1);
    expect(polls, `before the poll that ends in ${answer}`).toBe(count);
    await timers.advance(1);
    expect(polls, answer).toBe(++count);
  }
  await timers.advance(20_000);
  expect(polls).toBe(count);
  mode = "ok";
  release();
  await flushMicrotasks();
  expect(polls).toBe(count);
  await timers.advance(2000);
  expect(polls).toBe(count + 1);
  handle.stop();
});

test("presence reports immediately on focus/blur/minimize/restore and heartbeats every 3 s while focused", async () => {
  const { timers, gateway, app, handle } = start();
  const win = app.win!;
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true]);
  // Each step: what happens to the window, what is reported at once, and how often in the 6 s after.
  const steps: Array<[string, Partial<Pick<FakeWindow, "focused" | "minimized" | "visible">>, boolean, number]> = [
    ["blur", { focused: false }, false, 0],
    ["focus", { focused: true }, true, 2],
    // The system may still call a minimised or hidden window focused for a moment.
    ["minimize", { minimized: true }, false, 0],
    ["restore", { minimized: false }, true, 2],
    ["hide", { visible: false }, false, 0],
  ];
  await timers.advance(6000);
  expect(gateway.presences()).toEqual([true, true, true]);
  for (const [event, state, focused, beats] of steps) {
    const before = gateway.presences().length;
    Object.assign(win, state);
    win.emit(event);
    await flushMicrotasks();
    expect(gateway.presences().slice(before), event).toEqual([focused]);
    await timers.advance(6000);
    expect(gateway.presences().slice(before + 1), `after ${event}`).toEqual(Array(beats).fill(true));
  }
  handle.stop();
});

test("stop() clears timers, closes open notifications, removes window listeners, and drops a poll in flight", async () => {
  const { timers, gateway, app, handle } = start({ messages: [makeMessage({ id: 1 }), makeMessage({ id: 2 })] });
  const win = app.win!;
  await timers.advance(2000);
  expect(shown).toHaveLength(2);
  expect(win.totalListenerCount()).toBeGreaterThan(0);
  shown[1].close(); // by the user
  let release = () => {};
  gateway.setPendingHandler(async () => {
    await new Promise<void>((resolve) => { release = resolve; });
    return { ok: true, status: 200, json: async () => ({ messages: [makeMessage({ id: 99 })] }), body: { cancel: async () => {} } };
  });
  await timers.advance(2000);
  expect(gateway.pendingRoutes()).toHaveLength(2);

  const requests = gateway.requests.length;
  handle.stop();
  handle.stop();
  release();
  win.emit("blur");
  win.emit("focus");
  await timers.advance(20_000);
  expect(timers.activeCount).toBe(0);
  expect(win.totalListenerCount()).toBe(0);
  expect(shown.map((n) => n.closeCalls)).toEqual([1, 1]);
  expect(gateway.requests).toHaveLength(requests);
});

test("destroyed and recreated windows (macOS) never touch destroyed windows and re-attach presence", async () => {
  const { timers, gateway, app, handle } = start();
  await flushMicrotasks();
  // Any call on a destroyed window but isDestroyed() throws.
  const first = app.win!;
  app.win = null;
  first.destroy();
  await flushMicrotasks();
  await timers.advance(6000);
  expect(gateway.presences()).toEqual([true, false]);

  // The next poll finds the new window.
  const second = app.win = new FakeWindow();
  await timers.advance(2000);
  expect(gateway.presences()).toEqual([true, false, true]);
  second.focused = false;
  second.emit("blur");
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, false, true, false]);

  // Destroyed without a "closed" event.
  second.focused = true;
  second.emit("focus");
  await flushMicrotasks();
  second.destroySilently();
  await timers.advance(3000);
  expect(gateway.presences().at(-1)).toBe(false);
  handle.stop();
  expect(timers.activeCount).toBe(0);
});

test("a system without notifications is not polled, but presence is still reported", async () => {
  const { timers, gateway, handle } = start({ messages: [makeMessage({ id: 1 })], isSupported: () => false });
  await timers.advance(10_000);
  expect(gateway.pendingRoutes()).toEqual([]);
  expect(shown).toEqual([]);
  expect(gateway.presences().length).toBeGreaterThanOrEqual(4);
  handle.stop();
  expect(timers.activeCount).toBe(0);
});

test('a target that arrives before the page listens is delivered once, when it does', async () => {
  const handlers: Array<(event: unknown, value: unknown) => void> = [];
  const ipcRenderer = {
    on: (_name: string, fn: (event: unknown, value: unknown) => void) => handlers.push(fn),
    removeListener: (_name: string, fn: (event: unknown, value: unknown) => void) => {
      const at = handlers.indexOf(fn);
      if (at >= 0) handlers.splice(at, 1);
    },
    invoke: async () => null,
  };
  let api: {onWorkflowOpen: (fn: (value: unknown) => void) => () => void} | undefined;
  const contextBridge = {exposeInMainWorld: (_name: string, value: typeof api) => { api = value; }};
  const source = readFileSync(require.resolve("../desktop/preload.cjs"), "utf8");
  new Function('require', source)(() => ({contextBridge, ipcRenderer}));
  const send = (value: unknown) => [...handlers].forEach(fn => fn({}, value));

  send({runId: 'r1'});
  const first: unknown[] = [], second: unknown[] = [];
  const off = api!.onWorkflowOpen(value => first.push(value));
  await Promise.resolve();
  expect(first).toEqual([{runId: 'r1'}]);
  send({runId: 'r2'});
  expect(first).toEqual([{runId: 'r1'}, {runId: 'r2'}]);
  off();
  off();
  send({runId: 'r3'});
  api!.onWorkflowOpen(value => second.push(value));
  await Promise.resolve();
  expect(second).toEqual([{runId: 'r3'}]);
});

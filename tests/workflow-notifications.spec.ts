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
    openRun: (target: OpenRunPayload) => void;
    isSupported?: (() => boolean) | boolean;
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
  static instances: FakeNotification[] = [];
  static autoEmitShow = true;
  static supported = true;

  static isSupported(): boolean {
    return FakeNotification.supported;
  }

  static reset(): void {
    FakeNotification.instances = [];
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

  off(event: string, listener: (...args: unknown[]) => void): this {
    this.assertAlive(`off(${event})`);
    this.emitter.off(event, listener);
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
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ focused: false });
  const opened: OpenRunPayload[] = [];

  // Out-of-order batch: highest id is 5, not 3.
  gateway.enqueue(
    makeMessage({ id: 5, title: "High-poly review", summary: "Check seams on turret" }),
    makeMessage({ id: 3, event: "done", interruptId: null, nodeId: null, title: "Build complete", summary: "Ready for export" }),
  );

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: (p) => opened.push(p),
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });

  await timers.advance(2000);
  expect(gateway.pendingRoutes()).toEqual(["/workflow/desktop/pending?after=0"]);
  expect(FakeNotification.instances).toHaveLength(2);
  expect(FakeNotification.instances[0].options).toEqual({
    title: "High-poly review",
    body: "Check seams on turret",
    silent: false,
  });
  expect(FakeNotification.instances[1].options).toEqual({
    title: "Build complete",
    body: "Ready for export",
    silent: false,
  });
  expect(gateway.acks()).toEqual([
    { id: "5", clicked: false },
    { id: "3", clicked: false },
  ]);

  // Next poll uses highest id (5); even if gateway ignores ?after and replays id=5 and id=3, nothing is shown twice.
  gateway.respectAfter = false;
  await timers.advance(2000);
  expect(gateway.pendingRoutes()).toEqual([
    "/workflow/desktop/pending?after=0",
    "/workflow/desktop/pending?after=5",
  ]);
  expect(FakeNotification.instances).toHaveLength(2);
  expect(gateway.acks()).toHaveLength(2);

  // Delayed 'show' only acks once shown; 'failed' does not ack and drops reference.
  FakeNotification.autoEmitShow = false;
  gateway.respectAfter = true;
  gateway.enqueue(
    makeMessage({ id: 6, title: "Delayed show", summary: "Wait for OS" }),
    makeMessage({ id: 7, title: "Failed toast", summary: "OS rejected" }),
  );
  await timers.advance(2000);
  expect(FakeNotification.instances).toHaveLength(4);
  expect(gateway.acks()).toHaveLength(2);

  FakeNotification.instances[2].emit("show");
  FakeNotification.instances[2].emit("show");
  FakeNotification.instances[3].emit("failed");
  await flushMicrotasks();
  expect(gateway.acks()).toEqual([
    { id: "5", clicked: false },
    { id: "3", clicked: false },
    { id: "6", clicked: false },
  ]);

  // Stopping closes only still-active notifications (not the failed one).
  handle.stop();
  expect(FakeNotification.instances[3].closeCalls).toBe(0);
  expect(FakeNotification.instances[2].closeCalls).toBe(1);
  expect(opened).toEqual([]);
});

test("click restores a minimised window, shows and focuses it, opens the right run, and acks clicked=true", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ visible: false, minimized: true, focused: false });
  const opened: OpenRunPayload[] = [];

  gateway.enqueue(
    makeMessage({
      id: 10,
      event: "interrupt",
      runId: "run_42",
      interruptId: "int_blueprint",
      nodeId: "blueprint",
      domain: "model_3d",
      title: "Blueprint check",
      summary: "4 sheets ready",
    }),
  );

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: (p) => opened.push(p),
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });

  await timers.advance(2000);
  expect(FakeNotification.instances).toHaveLength(1);
  const notif = FakeNotification.instances[0];
  expect(gateway.acks()).toEqual([{ id: "10", clicked: false }]);

  notif.click();
  await flushMicrotasks();

  expect(win.calls).toEqual(["restore", "show", "focus"]);
  expect(win.minimized).toBe(false);
  expect(win.visible).toBe(true);
  expect(win.focused).toBe(true);
  expect(opened).toEqual([
    { runId: "run_42", interruptId: "int_blueprint", nodeId: "blueprint", domain: "model_3d" },
  ]);
  expect(gateway.acks()).toEqual([
    { id: "10", clicked: false },
    { id: "10", clicked: true },
  ]);

  // Reference was released on click: stop() does not close an already-clicked notification.
  handle.stop();
  expect(notif.closeCalls).toBe(0);
});

test("click on non-minimised window skips restore, and click with closed window still calls openRun", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  let currentWin: FakeWindow | null = new FakeWindow({ visible: true, minimized: false, focused: false });
  const opened: OpenRunPayload[] = [];

  gateway.enqueue(
    makeMessage({ id: 1, runId: "r_open", interruptId: "i_1", nodeId: "n_1", domain: "vfx" }),
    makeMessage({ id: 2, runId: "r_closed", interruptId: "i_2", nodeId: "n_2", domain: "motion" }),
  );

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => currentWin,
    openRun: (p) => {
      opened.push(p);
      if (!currentWin) {
        currentWin = new FakeWindow({ visible: true, minimized: false, focused: true });
      }
    },
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });

  await timers.advance(2000);
  FakeNotification.instances[0].click();
  await flushMicrotasks();
  expect(currentWin.calls).toEqual(["show", "focus"]);

  // Close window (macOS) before clicking second notification.
  const destroyedWin = currentWin;
  currentWin = null;
  destroyedWin.destroy();

  FakeNotification.instances[1].click();
  await flushMicrotasks();
  expect(opened).toEqual([
    { runId: "r_open", interruptId: "i_1", nodeId: "n_1", domain: "vfx" },
    { runId: "r_closed", interruptId: "i_2", nodeId: "n_2", domain: "motion" },
  ]);
  expect(gateway.acks().filter((a) => a.clicked)).toEqual([
    { id: "1", clicked: true },
    { id: "2", clicked: true },
  ]);
  // Newly created window was picked up for presence.
  expect(currentWin).not.toBeNull();
  expect(currentWin!.totalListenerCount()).toBeGreaterThan(0);

  handle.stop();
});

test("resolved event closes the matching notification and shows nothing", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ focused: false });

  gateway.enqueue(
    makeMessage({ id: 1, event: "interrupt", interruptId: "int_a" }),
    makeMessage({ id: 2, event: "interrupt", interruptId: "int_b" }),
  );

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: () => {},
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });

  await timers.advance(2000);
  expect(FakeNotification.instances).toHaveLength(2);
  expect(FakeNotification.instances[0].closed).toBe(false);
  expect(FakeNotification.instances[1].closed).toBe(false);

  gateway.enqueue(
    makeMessage({ id: 3, event: "resolved", interruptId: "int_a", title: "", summary: "" }),
    makeMessage({ id: 4, event: "resolved", interruptId: "int_missing", title: "", summary: "" }),
  );

  await timers.advance(2000);
  expect(FakeNotification.instances).toHaveLength(2);
  expect(FakeNotification.instances[0].closed).toBe(true);
  expect(FakeNotification.instances[0].closeCalls).toBe(1);
  expect(FakeNotification.instances[1].closed).toBe(false);

  await timers.advance(2000);
  expect(gateway.pendingRoutes().at(-1)).toBe("/workflow/desktop/pending?after=4");

  handle.stop();
  expect(FakeNotification.instances[0].closeCalls).toBe(1);
  expect(FakeNotification.instances[1].closeCalls).toBe(1);
});

test("poll errors back off to 10 s, recover to 2 s, never throw, and never overlap in-flight polls", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ focused: false });

  let mode: "reject" | "http500" | "ok" | "hang" = "reject";
  let releaseHang: (() => void) | null = null;
  let pollCalls = 0;

  gateway.setPendingHandler(async () => {
    pollCalls++;
    if (mode === "reject") throw new Error("ECONNREFUSED");
    if (mode === "http500") {
      return { ok: false, status: 500, body: { cancel: async () => {} } };
    }
    if (mode === "hang") {
      await new Promise<void>((resolve) => {
        releaseHang = resolve;
      });
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ messages: [] }),
      body: { cancel: async () => {} },
    };
  });

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: () => {},
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });

  // First poll at 2 s rejects -> backs off to 10 s.
  await timers.advance(2000);
  expect(pollCalls).toBe(1);

  await timers.advance(9999);
  expect(pollCalls).toBe(1);

  // Next poll at +10 s returns HTTP 500 -> stays backed off at 10 s.
  mode = "http500";
  await timers.advance(1);
  expect(pollCalls).toBe(2);

  await timers.advance(9999);
  expect(pollCalls).toBe(2);

  // Recovery: next poll succeeds -> cadence returns to 2 s.
  mode = "ok";
  await timers.advance(1);
  expect(pollCalls).toBe(3);

  await timers.advance(2000);
  expect(pollCalls).toBe(4);

  // In-flight poll never overlaps with another poll regardless of elapsed time.
  mode = "hang";
  await timers.advance(2000);
  expect(pollCalls).toBe(5);

  await timers.advance(20000);
  expect(pollCalls).toBe(5);

  mode = "ok";
  releaseHang!();
  await flushMicrotasks();
  expect(pollCalls).toBe(5);

  await timers.advance(2000);
  expect(pollCalls).toBe(6);

  handle.stop();
});

test("presence reports immediately on focus/blur/minimize/restore and heartbeats every 3 s while focused", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ visible: true, minimized: false, focused: true });

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: () => {},
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });
  await flushMicrotasks();

  // Focused at startup -> immediate true, then every 3 s.
  expect(gateway.presences()).toEqual([true]);

  await timers.advance(3000);
  expect(gateway.presences()).toEqual([true, true]);

  await timers.advance(3000);
  expect(gateway.presences()).toEqual([true, true, true]);

  // Blur -> immediate false, no further heartbeats.
  win.focused = false;
  win.emit("blur");
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, true, true, false]);

  await timers.advance(9000);
  expect(gateway.presences()).toEqual([true, true, true, false]);

  // Focus -> immediate true, heartbeat resumes every 3 s.
  win.focused = true;
  win.emit("focus");
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, true, true, false, true]);

  await timers.advance(3000);
  expect(gateway.presences()).toEqual([true, true, true, false, true, true]);

  // Minimize (even if OS still briefly reports focused=true) -> false and heartbeat stops.
  win.minimized = true;
  win.emit("minimize");
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, true, true, false, true, true, false]);

  await timers.advance(6000);
  expect(gateway.presences()).toEqual([true, true, true, false, true, true, false]);

  // Restore -> true and heartbeat resumes.
  win.minimized = false;
  win.focused = true;
  win.emit("restore");
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, true, true, false, true, true, false, true]);

  await timers.advance(3000);
  expect(gateway.presences()).toEqual([true, true, true, false, true, true, false, true, true]);

  // Hidden window (visible=false even if focused=true) -> false and heartbeat stops.
  win.visible = false;
  win.emit("hide");
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, true, true, false, true, true, false, true, true, false]);

  await timers.advance(6000);
  expect(gateway.presences()).toEqual([true, true, true, false, true, true, false, true, true, false]);

  handle.stop();
});

test("stop() clears timers, closes open notifications, removes window listeners, and leaves nothing behind", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ visible: true, minimized: false, focused: true });

  gateway.enqueue(
    makeMessage({ id: 1, interruptId: "int_open" }),
    makeMessage({ id: 2, interruptId: "int_already_closed" }),
  );

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: () => {},
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });

  await timers.advance(2000);
  expect(FakeNotification.instances).toHaveLength(2);
  expect(win.totalListenerCount()).toBeGreaterThan(0);
  expect(timers.activeCount).toBe(2); // poll timer + presence heartbeat timer

  // User already closed the second notification before stop().
  FakeNotification.instances[1].close();
  await flushMicrotasks();

  const requestsBeforeStop = gateway.requests.length;
  handle.stop();
  handle.stop(); // idempotent

  expect(timers.activeCount).toBe(0);
  expect(win.totalListenerCount()).toBe(0);
  expect(FakeNotification.instances[0].closed).toBe(true);
  expect(FakeNotification.instances[0].closeCalls).toBe(1);
  expect(FakeNotification.instances[1].closeCalls).toBe(1);

  // Window events and elapsed time after stop() produce zero activity.
  win.focused = false;
  win.emit("blur");
  win.focused = true;
  win.emit("focus");
  await timers.advance(20000);
  expect(gateway.requests.length).toBe(requestsBeforeStop);
  expect(timers.activeCount).toBe(0);
});

test("stop() while a poll is in flight drops late results and schedules no timers", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ focused: false });

  let resolvePending: (() => void) | null = null;
  gateway.setPendingHandler(async () => {
    await new Promise<void>((resolve) => {
      resolvePending = resolve;
    });
    return {
      ok: true,
      status: 200,
      json: async () => ({ messages: [makeMessage({ id: 99 })] }),
      body: { cancel: async () => {} },
    };
  });

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: () => {},
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });

  await timers.advance(2000);
  expect(resolvePending).not.toBeNull();

  handle.stop();
  resolvePending!();
  await flushMicrotasks();

  expect(FakeNotification.instances).toHaveLength(0);
  expect(gateway.acks()).toEqual([]);
  expect(timers.activeCount).toBe(0);
});

test("destroyed and recreated windows (macOS) never touch destroyed windows and re-attach presence", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win1 = new FakeWindow({ visible: true, minimized: false, focused: true });
  let currentWin: FakeWindow | null = win1;

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => currentWin,
    openRun: () => {},
    isSupported: () => true,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true]);

  // Destroy win1 (any method call besides isDestroyed throws).
  currentWin = null;
  win1.destroy();
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, false]);

  // Heartbeat is stopped while no window exists.
  await timers.advance(6000);
  expect(gateway.presences()).toEqual([true, false]);

  // Recreate win2 -> next poll picks it up and attaches listeners.
  const win2 = new FakeWindow({ visible: true, minimized: false, focused: true });
  currentWin = win2;
  await timers.advance(2000);
  expect(gateway.presences()).toEqual([true, false, true]);
  expect(win2.totalListenerCount()).toBeGreaterThan(0);

  win2.focused = false;
  win2.emit("blur");
  await flushMicrotasks();
  expect(gateway.presences()).toEqual([true, false, true, false]);

  // Destroy win2 silently (without 'closed') and then stop(): must never touch win2.
  win2.focused = true;
  win2.emit("focus");
  await flushMicrotasks();
  win2.destroySilently();
  await timers.advance(3000);
  expect(gateway.presences().at(-1)).toBe(false);

  handle.stop();
  expect(timers.activeCount).toBe(0);
});

test("isSupported() === false disables pending polling while keeping presence and stop() clean", async () => {
  const timers = new FakeTimers();
  const gateway = new FakeGateway();
  const win = new FakeWindow({ visible: true, minimized: false, focused: true });
  gateway.enqueue(makeMessage({ id: 1 }));

  const handle = startWorkflowNotifications({
    gateway,
    Notification: FakeNotification,
    getWindow: () => win,
    openRun: () => {},
    isSupported: () => false,
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer,
  });
  await flushMicrotasks();

  await timers.advance(10000);
  expect(gateway.pendingRoutes()).toEqual([]);
  expect(FakeNotification.instances).toEqual([]);
  expect(gateway.presences().length).toBeGreaterThanOrEqual(4);

  // Silent destruction during presence-only heartbeat never touches the destroyed window.
  win.destroySilently();
  await timers.advance(3000);
  expect(gateway.presences().at(-1)).toBe(false);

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

import { apiJson } from "./coreApi";

export interface AgentTurnEvent {
  seq: number;
  ts: number;
  kind: "status" | "thought" | "tool" | "message" | "error" | "log";
  text: string;
  tool?: string;
  ok?: boolean;
}

export interface AgentLiveTurn {
  id: string;
  status: "running" | "completed" | "failed" | "cancelled";
  scope: string;
  cli: string;
  label: string;
  prompt: string;
  meta?: Record<string, unknown>;
  startedAt: number;
  updatedAt: number;
  finishedAt: number | null;
  elapsedSec: number;
  events: AgentTurnEvent[];
  reply: string;
  toolLogs: Array<{ tool: string; ok: boolean; summary: string }>;
  assetId: string | null;
  createdNewAsset: boolean;
  result?: Record<string, unknown> | null;
  error?: string | null;
  resumeId?: string | null;
  hasContext?: boolean;
  canRetry?: boolean;
  retryCount?: number;
}

export type WorkshopAgentScope = "motion" | "vfx" | "sfx" | "ui" | "scene";

export async function startWorkshopAgentTurn(payload: {
  scope: WorkshopAgentScope;
  prompt: string;
  context?: Record<string, unknown>;
  cli?: string;
}): Promise<AgentLiveTurn> {
  const res = await apiJson<{ ok: boolean; turn: AgentLiveTurn }>("/production/agent-cli/turn", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return res.turn;
}

export async function listAgentTurns(scope?: string, limit = 50): Promise<AgentLiveTurn[]> {
  const params = new URLSearchParams();
  if (scope) params.set("scope", scope);
  params.set("limit", String(limit));
  const res = await apiJson<{ ok: boolean; turns: AgentLiveTurn[] }>(
    `/production/agent-cli/turns?${params.toString()}`,
  );
  return res.turns ?? [];
}

export async function fetchAgentTurn(turnId: string): Promise<AgentLiveTurn> {
  const res = await apiJson<{ ok: boolean; turn: AgentLiveTurn }>(
    `/production/agent-cli/turns/${encodeURIComponent(turnId)}`,
  );
  return res.turn;
}

export async function retryAgentTurn(turnId: string): Promise<AgentLiveTurn> {
  const res = await apiJson<{ ok: boolean; turn: AgentLiveTurn }>(
    `/production/agent-cli/turns/${encodeURIComponent(turnId)}/retry`,
    { method: "POST" },
  );
  return res.turn;
}

export async function cancelAgentTurn(turnId: string): Promise<AgentLiveTurn> {
  const res = await apiJson<{ ok: boolean; turn: AgentLiveTurn }>(
    `/production/agent-cli/turns/${encodeURIComponent(turnId)}`,
    { method: "DELETE" },
  );
  return res.turn;
}

export async function deleteAgentTurnRecord(turnId: string): Promise<boolean> {
  const res = await apiJson<{ ok: boolean; removed: boolean }>(
    `/production/agent-cli/turns/${encodeURIComponent(turnId)}/record`,
    { method: "DELETE" },
  );
  return Boolean(res.removed);
}

export async function clearCompletedAgentTurns(): Promise<number> {
  const res = await apiJson<{ ok: boolean; removed: number }>("/production/agent-cli/turns", {
    method: "DELETE",
  });
  return Number(res.removed || 0);
}

export function formatTurnElapsed(sec: number): string {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m > 0 ? `${m}m ${String(rem).padStart(2, "0")}s` : `${rem}s`;
}

function summarizeToolArgs(name: string, params: Record<string, unknown> | null | undefined): string {
  if (!params || typeof params !== "object") return name;
  if (name === "call_mcp_tool") {
    const toolName = String(params.ToolName || params.tool_name || "mcp");
    const args = params.Arguments && typeof params.Arguments === "object"
      ? (params.Arguments as Record<string, unknown>)
      : null;
    const act = args?.action ? `(${String(args.action)})` : "";
    return `${toolName}${act}`;
  }
  const pathVal = params.Path ?? params.path ?? params.TargetFile ?? params.Uri ?? params.uri;
  if (typeof pathVal === "string" && pathVal.trim()) {
    const clean = pathVal.trim().split(/[\\/]/).pop() || pathVal.trim();
    return `${name} (${clean})`;
  }
  return name;
}

/** Parse raw JSONL CLI logs (`agent.log`) from background modeling jobs into live AgentTurnEvents. */
export function parseAgentLogEvents(raw: string): AgentTurnEvent[] {
  const events: AgentTurnEvent[] = [];
  const toolIdxByStep = new Map<number, number>();
  let seq = 0;

  const push = (kind: AgentTurnEvent["kind"], text: string, extra?: { tool?: string; ok?: boolean }) => {
    const clean = text.trim();
    if (!clean) return;
    seq += 1;
    events.push({ seq, ts: 0, kind, text: clean, ...extra });
  };

  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (!line.startsWith("{")) {
      if (line.length > 2) push(line.toLowerCase().includes("error") || line.includes("auto-denied") ? "error" : "status", line.slice(0, 320));
      continue;
    }
    let obj: Record<string, unknown>;
    try {
      obj = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }

    // Antigravity CLI stream-json format
    if (obj.event === "init") {
      push("status", "Agent session initialized");
      continue;
    }
    if (obj.event === "step_update" && obj.step_update && typeof obj.step_update === "object") {
      const su = obj.step_update as Record<string, unknown>;
      const stepIdx = typeof su.step_index === "number" ? su.step_index : -1;
      const state = String(su.state || "").toUpperCase();
      const stepType = String(su.step_type || "");
      const dur = typeof su.duration_seconds === "number" ? ` · ${su.duration_seconds.toFixed(1)}s` : "";

      if (stepType === "tool" || su.tool_name) {
        const tname = String(su.tool_name || "tool");
        const tinfo = su.tool_info && typeof su.tool_info === "object" ? (su.tool_info as Record<string, unknown>) : null;
        const params = tinfo?.parameters && typeof tinfo.parameters === "object" ? (tinfo.parameters as Record<string, unknown>) : null;
        const label = summarizeToolArgs(tname, params);
        const existingPos = stepIdx >= 0 ? toolIdxByStep.get(stepIdx) : undefined;
        if (state === "ACTIVE") {
          if (existingPos === undefined) {
            push("tool", label, { tool: tname });
            if (stepIdx >= 0) toolIdxByStep.set(stepIdx, events.length - 1);
          }
        } else if (state === "DONE" || state === "ERROR") {
          const ok = state === "DONE" && !tinfo?.error;
          const errObj = tinfo?.error && typeof tinfo.error === "object" ? (tinfo.error as Record<string, unknown>) : null;
          const errMsg = errObj?.message ? ` — ${String(errObj.message).slice(0, 140)}` : "";
          const finalText = `${label}${dur}${errMsg}`;
          if (existingPos !== undefined && events[existingPos]) {
            events[existingPos] = { ...events[existingPos], text: finalText, ok };
          } else {
            push("tool", finalText, { tool: tname, ok });
          }
        }
        continue;
      }

      if (stepType === "agent_response" && state === "DONE") {
        const usage = su.usage && typeof su.usage === "object" ? (su.usage as Record<string, unknown>) : null;
        const outTok = typeof usage?.output_tokens === "number" ? usage.output_tokens : 0;
        if (outTok > 0) {
          push("thought", `Agent planning (${outTok} tokens${dur})`);
        }
        continue;
      }
      continue;
    }
    if (obj.event === "result" && obj.result && typeof obj.result === "object") {
      const r = obj.result as Record<string, unknown>;
      const resp = String(r.response || "").trim();
      if (resp) push("message", resp.slice(0, 800));
      continue;
    }

    // Claude Code stream-json format
    if (obj.type === "assistant" && obj.message && typeof obj.message === "object") {
      const msg = obj.message as Record<string, unknown>;
      const content = Array.isArray(msg.content) ? msg.content : [];
      for (const blk of content) {
        if (!blk || typeof blk !== "object") continue;
        const b = blk as Record<string, unknown>;
        if (b.type === "text" && typeof b.text === "string" && b.text.trim()) {
          push("message", b.text.trim().slice(0, 600));
        } else if (b.type === "tool_use" && typeof b.name === "string") {
          const inp = b.input && typeof b.input === "object" ? (b.input as Record<string, unknown>) : null;
          push("tool", summarizeToolArgs(b.name, inp), { tool: b.name, ok: true });
        }
      }
      continue;
    }

    // Codex stream-json format
    if ((obj.type === "item.completed" || obj.type === "item.started") && obj.item && typeof obj.item === "object") {
      const it = obj.item as Record<string, unknown>;
      const itType = String(it.type || "");
      if (itType === "agent_message" && typeof it.text === "string") {
        push("message", it.text.trim().slice(0, 600));
      } else if (itType === "mcp_tool_call" || itType === "function_call") {
        const tname = String(it.tool || it.name || "tool");
        push("tool", tname, { tool: tname, ok: obj.type === "item.completed" ? true : undefined });
      }
    }
  }
  return events.slice(-80);
}

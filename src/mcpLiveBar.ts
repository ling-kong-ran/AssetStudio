import { useSyncExternalStore } from "react";

// The live bar shows every MCP call as it happens. Closing it lasts until it is turned on again in the MCP pane.
const KEY = "asset-studio.mcp-live-bar";
const listeners = new Set<() => void>();
let off = read();

function read(): boolean {
  try { return localStorage.getItem(KEY) === "off"; } catch { return false; }
}

export function setMcpLiveBar(on: boolean) {
  off = !on;
  try { localStorage.setItem(KEY, on ? "on" : "off"); } catch { /* The choice then lasts until the app closes. */ }
  listeners.forEach((fn) => fn());
}

export function useMcpLiveBar(): boolean {
  return !useSyncExternalStore((fn) => { listeners.add(fn); return () => listeners.delete(fn); }, () => off);
}

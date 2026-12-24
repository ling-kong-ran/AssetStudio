import type { APIRequestContext } from "@playwright/test";
import { loadSceneFormat } from "../../src/scene/format";

/** Gives the workspace the tables of the running daemon, where a test uses it without a page. */
export async function loadTables(request: APIRequestContext) {
  const answer = await request.get("/__studio/api/production/scene/format", { headers: { "X-Studio-Client": "workspace" } });
  if (!answer.ok()) throw new Error(await answer.text());
  const tables = await answer.text(), { fetch, window } = globalThis;
  Object.assign(globalThis, { window: window ?? {}, fetch: async () => new Response(tables, { headers: { "Content-Type": "application/json" } }) });
  try {
    await loadSceneFormat();
  } finally {
    Object.assign(globalThis, { window, fetch });
  }
}

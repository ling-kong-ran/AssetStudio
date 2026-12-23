import type { Page } from "@playwright/test";

// Stands in for the daemon's list of finished assets (GET /production/presets, core_daemon/presets/library.py).

export type Family = "model" | "motion" | "vfx" | "workflow";
export type State = "ready" | "download" | "downloading" | "locked" | "offline" | "online_required" | "expired" | "login";
export type Row = Record<string, unknown> & { id: string; assetId: string; family: Family; state: State };

/** A whole row. `access` follows from the state and the tier unless `extra` says otherwise. */
export function presetRow(family: Family, id: string, name: string, state: State, extra: Record<string, unknown> = {}): Row {
  const tier = extra.tier ?? "free";
  const price = extra.price ?? 0;
  return {
    id, assetId: `${family}.${id}`, family, name, description: "说明：" + name, i18n: { "zh-CN": { name, description: "说明：" + name } },
    tags: [], tagLabels: [], drop: null, thumb: false, bundled: false, tier, price, yourPrice: price, planFree: false,
    access: state === "login" ? "login" : state === "locked" ? (tier === "credits" ? "credits" : "plan") : state === "expired" ? "plan" : "granted",
    state, unlocked: false, subscriptionRequired: state === "expired", subscriptionLapsed: state === "expired", progress: null, ...extra,
  };
}

export interface Lists {
  rows: Partial<Record<Family, Row[]>>;
  signedIn?: boolean;
  online?: boolean | null;
  skipped?: number;
  /** Answers with this error instead of a list. */
  fails?: { status: number; code: string; detail: string };
}

export function presetAnswer(lists: Lists, family: Family) {
  const { rows, signedIn = true, online = signedIn ? true : null, skipped = 0 } = lists;
  return {
    presets: rows[family] ?? [], skipped,
    store: { loggedIn: signedIn, online, cloudConfigured: true, cacheBytes: 0, cacheLimit: 1 },
  };
}

/** Answers every list from what `lists` gives at that moment; the queries of the requests, in order. */
export async function servePresets(page: Page, lists: () => Lists): Promise<URLSearchParams[]> {
  const asked: URLSearchParams[] = [];
  await page.route((url) => url.pathname === "/__studio/api/production/presets", (route) => {
    const query = new URL(route.request().url()).searchParams;
    asked.push(query);
    const now = lists();
    if (now.fails) return route.fulfill({ status: now.fails.status, json: now.fails });
    return route.fulfill({ json: presetAnswer(now, query.get("family") as Family) });
  });
  return asked;
}

import { cpus } from "node:os";
import { expect } from "@playwright/test";

/** The share of all cores in use over two seconds. */
async function busy() {
  const read = () => cpus().reduce((sum, { times }) => {
    const all = Object.values(times).reduce((a, b) => a + b, 0);
    return { all: sum.all + all, idle: sum.idle + times.idle };
  }, { all: 0, idle: 0 });
  const from = read();
  await new Promise((r) => setTimeout(r, 2_000));
  const to = read();
  return 1 - (to.idle - from.idle) / (to.all - from.all);
}

/** Times measured on a busy computer say nothing about the app: a check of speed stops here. */
export async function quiet() {
  const share = await busy();
  expect(share, `The computer is busy (${Math.round(share * 100)} % of its cores), so times measured now would say nothing. Run this with nothing else going on.`).toBeLessThan(0.3);
}

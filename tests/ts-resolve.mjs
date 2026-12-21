// Lets node tests import src/*.ts modules whose own imports leave out the extension
// (Vite resolves them; Node does not):
//   node --import ./tests/ts-resolve.mjs --test tests/check-model-joints.mjs
import { register } from "node:module";

register(
  "data:text/javascript," +
    encodeURIComponent(`
export async function resolve(specifier, context, next) {
  if (/^\\.\\.?\\//.test(specifier) && !/\\.[cm]?[jt]sx?$|\\.json$/.test(specifier) && context.parentURL?.endsWith(".ts")) {
    try { return await next(specifier + ".ts", context); } catch {}
  }
  return next(specifier, context);
}`),
  import.meta.url,
);

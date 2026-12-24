// Lets node tests import src/*.ts: their imports leave out the extension (Vite resolves them; Node does not), and
// esbuild turns them into JavaScript, so no option of one particular Node version is needed:
//   node --import ./tests/ts-resolve.mjs --test tests/check-model-joints.mjs
import { register } from "node:module";

register("./ts-hooks.mjs", import.meta.url);

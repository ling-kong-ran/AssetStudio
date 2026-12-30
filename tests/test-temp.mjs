// Keep browser profiles, downloads and child processes on the checkout volume.
// Match tests/backend/conftest.py, including the short path for nested Windows checkouts.
import { mkdirSync } from "node:fs";
import { join, parse } from "node:path";
import { fileURLToPath } from "node:url";

const checkout = fileURLToPath(new URL("../", import.meta.url));
const local = join(checkout, ".cache", "tmp");
const directory = process.platform === "win32" && local.length > 60
  ? join(parse(checkout).root, "AssetStudio-Tests", "tmp")
  : local;
mkdirSync(directory, { recursive: true });
for (const key of ["TMPDIR", "TMP", "TEMP"]) process.env[key] = directory;

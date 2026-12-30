import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { readFile, readdir, stat } from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const yaml = require("js-yaml");
const { version } = require("../package.json");
const directory = process.argv[2];
const files = await readdir(directory);
const checked = new Set();

// A recovered build can join a live release only if every update entry matches its
// edition, version and on-disk payload. Hash as a stream even on small runners.
for (const name of files.filter((f) => f.endsWith(".yml"))) {
  const feed = yaml.load(await readFile(path.join(directory, name), "utf8"));
  const prefix = (name.startsWith("lite") ? "AssetStudio-Lite-" : "AssetStudio-") + version + "-";
  if (feed.version !== version || !feed.files?.length) throw Error(`Unexpected version or empty feed: ${name}`);
  if (!feed.files.some((f) => f.url === feed.path && f.sha512 === feed.sha512)) throw Error(`Invalid primary file: ${name}`);
  if (name.endsWith("-mac.yml")) {
    for (const arch of ["arm64", "x64"]) {
      for (const format of ["dmg", "zip"]) {
        const file = prefix + arch + "." + format;
        if (!feed.files.some((f) => f.url === file) || !files.includes(file + ".blockmap")) {
          throw Error(`Missing installer or block map: ${file}`);
        }
      }
    }
  }
  for (const { url, size, sha512 } of feed.files) {
    if (!files.includes(url) || !url.startsWith(prefix) || checked.has(url)) throw Error(`Unexpected file ${url} in ${name}`);
    const payload = path.join(directory, url);
    const hash = createHash("sha512");
    for await (const chunk of createReadStream(payload)) hash.update(chunk);
    if ((await stat(payload)).size !== size || hash.digest("base64") !== sha512) throw Error(`Installer mismatch: ${url}`);
    checked.add(url);
    console.log(`Verified ${url}`);
  }
}
if (!checked.size) throw Error("No installers verified");
for (const name of files) {
  if (name.endsWith(".yml") || name === "SHA256SUMS.txt") continue;
  const payload = name.endsWith(".blockmap") ? name.slice(0, -".blockmap".length) : name;
  if (!checked.has(payload)) throw Error(`Unlisted installer or block map: ${name}`);
}

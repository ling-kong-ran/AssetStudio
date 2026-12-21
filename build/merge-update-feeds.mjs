import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";

const yaml = createRequire(import.meta.url)("js-yaml");

// The macOS arm64 and x64 installers are built on separate runners, so each produces its own
// latest-mac.yml. electron-updater picks the right file by arch from one merged `files` list.
export function mergeFeeds(feeds) {
  if (!feeds.length) throw Error("No update feeds to merge.");
  const [first, ...rest] = feeds;
  const files = [...(first.files || [])];
  for (const feed of rest) {
    if (feed.version !== first.version) throw Error(`Feed version mismatch: ${feed.version} vs ${first.version}`);
    for (const file of feed.files || []) if (!files.some((known) => known.url === file.url)) files.push(file);
  }
  return { ...first, files };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [out, ...inputs] = process.argv.slice(2);
  if (!out || !inputs.length) throw Error("Usage: node build/merge-update-feeds.mjs <out.yml> <feed.yml>...");
  const merged = mergeFeeds(inputs.map((file) => yaml.load(readFileSync(file, "utf8"))));
  writeFileSync(out, yaml.dump(merged, { lineWidth: -1 }));
  console.log(`Merged ${inputs.length} feeds into ${out} (${merged.files.length} files)`);
}

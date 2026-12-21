"use strict";
const path = require("node:path");

// Single source of truth for per-OS build naming, shared by package.mjs (ESM)
// and electron-builder.cjs (CJS). desktop/service.cjs resolves the same `exe`.
const PLATFORMS = {
  win32: { id: "win", cacheName: "windows-build", exe: "assetstudio-core.exe", python: ["Scripts", "python.exe"] },
  darwin: { id: "mac", cacheName: "mac-build", exe: "assetstudio-core", python: ["bin", "python"] },
  linux: { id: "linux", cacheName: "linux-build", exe: "assetstudio-core", python: ["bin", "python"] },
};

function hostPlatform(platform = process.platform) {
  const info = PLATFORMS[platform];
  if (!info) throw new Error(`Unsupported build platform: ${platform}`);
  return info;
}

const cacheDir = (root, platform) => path.join(root, ".cache", hostPlatform(platform).cacheName);

module.exports = { PLATFORMS, hostPlatform, cacheDir };

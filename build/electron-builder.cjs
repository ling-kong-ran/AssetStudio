const path = require("node:path");
const { cacheDir } = require("./platform.cjs");
const { LOCALES } = require("../desktop/i18n.cjs");
const root = path.resolve(__dirname, "..");
const cache = cacheDir(root);
const lite = process.env.ASSET_STUDIO_LITE === "1";
const prefix = lite ? "AssetStudio-Lite" : "AssetStudio";
const test = process.env.ASSET_STUDIO_TEST_INSTALLER === "1";
const shouldSign = Boolean(
  process.env.CSC_LINK || process.env.WIN_CSC_LINK || process.env.ASSET_STUDIO_PUBLISHER,
);
const macSign = Boolean(process.env.CSC_LINK || process.env.CSC_NAME);
const macNotarize =
  macSign &&
  Boolean(
    (process.env.APPLE_ID && process.env.APPLE_APP_SPECIFIC_PASSWORD && process.env.APPLE_TEAM_ID) ||
      (process.env.APPLE_API_KEY && process.env.APPLE_API_KEY_ID && process.env.APPLE_API_ISSUER),
  );
const defaultFeedUrl =
  "https://github.com/ling-kong-ran/AssetStudio/releases/latest/download";

module.exports = {
  appId: test ? "studio.openasset.upgrade-fixture" : "studio.openasset.studio",
  productName: test ? "AssetStudio Upgrade Test" : "AssetStudio",
  extraMetadata: {
    version: process.env.ASSET_STUDIO_BUILD_VERSION || require("../package.json").version,
    description: "AssetStudio - Local-first, Agent-native game asset studio",
    author: "AssetStudio Contributors",
    homepage: process.env.ASSET_STUDIO_HOMEPAGE || "https://github.com/ling-kong-ran/AssetStudio",
    desktopName: "AssetStudio.desktop",
  },
  artifactName: prefix + "-${version}-${arch}.${ext}",
  directories: {
    output: process.env.ASSET_STUDIO_BUILD_OUTPUT || path.join(root, "release"),
    buildResources: "build",
  },
  files: ["dist/**", "desktop/**", "build/icon.png", "build/icon.ico", "package.json",
    "core_daemon/data/websites.json"],
  extraResources: [
    { from: path.join(cache, "backend", "assetstudio-core"), to: "core" },
    { from: path.join(cache, "update-channel.json"), to: "update-channel.json" },
    { from: path.join(root, "THIRD_PARTY_NOTICES.md"), to: "THIRD_PARTY_NOTICES.md" },
  ],
  electronDist: path.join(root, "node_modules", "electron", "dist"),
  // Only the shell follows the desktop language list. Flow still gets the full Chromium distribution.
  electronLanguages: LOCALES,
  npmRebuild: false,
  compression: "normal",
  win: {
    target: "nsis",
    executableName: test ? "AssetStudioUpgradeTest" : "AssetStudio",
    icon: "build/icon.ico",
    signAndEditExecutable: true,
    signExecutable: shouldSign,
    ...(process.env.ASSET_STUDIO_PUBLISHER ? { publisherName: process.env.ASSET_STUDIO_PUBLISHER } : {}),
  },
  mac: {
    target: ["dmg", "zip"],
    icon: "build/icon.png",
    category: "public.app-category.graphics-design",
    ...(macSign ? {} : { identity: null }),
    hardenedRuntime: macSign,
    gatekeeperAssess: false,
    entitlements: "build/entitlements.mac.plist",
    entitlementsInherit: "build/entitlements.mac.plist",
    notarize: macNotarize,
  },
  dmg: { sign: false },
  linux: {
    target: ["AppImage", "deb"],
    icon: "build/icon.png",
    category: "Graphics",
    synopsis: "Local-first, Agent-native game asset studio",
    syncDesktopName: true,
    maintainer: process.env.ASSET_STUDIO_MAINTAINER || "AssetStudio Contributors <noreply@github.com>",
  },
  deb: {
    depends: [
      "libgtk-3-0",
      "libnotify4",
      "libnss3",
      "libxss1",
      "libxtst6",
      "xdg-utils",
      "libatspi2.0-0",
      "libuuid1",
      "libsecret-1-0",
      "libgl1",
      "libglib2.0-0",
    ],
  },
  nsis: test
    ? {
        artifactName: prefix + "-${version}-${arch}-Setup.${ext}",
        oneClick: true,
        perMachine: false,
        createDesktopShortcut: false,
        createStartMenuShortcut: false,
        deleteAppDataOnUninstall: false,
        runAfterFinish: false,
        installerIcon: "build/icon.ico",
        uninstallerIcon: "build/icon.ico",
      }
    : {
        artifactName: prefix + "-${version}-${arch}-Setup.${ext}",
        oneClick: false,
        perMachine: false,
        allowToChangeInstallationDirectory: true,
        createDesktopShortcut: true,
        createStartMenuShortcut: true,
        shortcutName: "AssetStudio",
        deleteAppDataOnUninstall: false,
        runAfterFinish: true,
        installerLanguages: [
          "en_US",
          "zh_CN",
          "zh_TW",
          "ja_JP",
          "ko_KR",
          "de_DE",
          "fr_FR",
          "es_ES",
          "pt_BR",
          "ru_RU",
          "it_IT",
          "tr_TR",
          "pl_PL",
        ],
        language: "2052",
        installerIcon: "build/icon.ico",
        uninstallerIcon: "build/icon.ico",
        installerHeaderIcon: "build/icon.ico",
        installerSidebar: "build/installerSidebar.bmp",
        uninstallerSidebar: "build/installerSidebar.bmp",
        installerHeader: "build/installerHeader.bmp",
        include: "build/installer.nsh",
      },
  publish: {
    provider: "generic",
    ...(lite ? { channel: "lite" } : {}),
    url: process.env.ASSET_STUDIO_RELEASE_FEED_URL || defaultFeedUrl,
  },
};

'use strict';
const { t, getLocale } = require('./i18n.cjs');
const { formatBytes } = require('./library.cjs');

function buildSetupState({
  path: libPath,
  freeBytes = null,
  isSystemDrive = false,
  validation = null,
  theme = 'dark',
  busy = false,
} = {}) {
  const locale = getLocale();
  const isExisting = Boolean(validation?.ok && validation?.isExistingLibrary);
  return {
    mode: 'setup',
    theme,
    locale,
    path: libPath || '',
    isSystemDrive: Boolean(isSystemDrive),
    isExistingLibrary: isExisting,
    canConfirm: Boolean(validation ? validation.ok : libPath),
    busy: Boolean(busy),
    freeText:
      freeBytes !== null && freeBytes !== undefined
        ? t('所在磁盘可用空间 {free}', { free: formatBytes(freeBytes, locale) })
        : '',
    errorText: validation && !validation.ok ? validation.message : '',
    existingText: isExisting ? t('该文件夹已有 AssetStudio 资产库，确认后将直接使用其中的全部资产。') : '',
    systemDriveText: isSystemDrive ? t('这是系统盘，本机未检测到其他固定磁盘。') : '',
    strings: {
      windowTitle: t('选择资产库位置'),
      heading: t('选择资产库位置'),
      description: t('模型、动作、特效、音效、导出文件、下载的预设和托管编辑器都会保存在这里，随项目积累会占用数 GB 至数十 GB 空间。'),
      pathLabel: t('资产库文件夹'),
      changeButton: t('更改…'),
      confirmButton: isExisting ? t('使用此现有资产库') : t('开始使用'),
      existingBadge: t('已有资产库'),
    },
  };
}

function buildMissingState({
  path: missingPath,
  errorText = '',
  theme = 'dark',
  busy = false,
} = {}) {
  const locale = getLocale();
  return {
    mode: 'missing',
    theme,
    locale,
    path: missingPath || '',
    busy: Boolean(busy),
    errorText: errorText || '',
    strings: {
      windowTitle: t('找不到资产库'),
      heading: t('找不到资产库'),
      description: t('上次使用的资产库文件夹不存在或无法访问，可能是外置磁盘已拔出，或文件夹被移动、重命名或删除。'),
      pathLabel: t('原资产库位置'),
      retryButton: t('重试'),
      locateButton: t('定位资产库…'),
      createNewButton: t('新建空的资产库…'),
    },
  };
}

function dialogTitleChooseLibrary() {
  return t('选择资产库文件夹');
}

function dialogTitleLocateLibrary() {
  return t('定位现有资产库文件夹');
}

function dialogTitleCreateLibrary() {
  return t('选择新建资产库的空文件夹');
}

function pointerDamagedMessage(error) {
  return t('记录资产库位置的文件已损坏，请点「定位资产库…」选择原来的文件夹。{error}', { error });
}

function missingStillNotFoundMessage() {
  return t('仍未找到该文件夹，请确认磁盘已连接，或改用「定位资产库…」指定新位置。');
}

function locateNotALibraryMessage() {
  return t('所选文件夹不是 AssetStudio 资产库，请选择包含资产库数据的原文件夹。');
}

module.exports = {
  buildSetupState,
  buildMissingState,
  dialogTitleChooseLibrary,
  dialogTitleLocateLibrary,
  dialogTitleCreateLibrary,
  pointerDamagedMessage,
  missingStillNotFoundMessage,
  locateNotALibraryMessage,
};

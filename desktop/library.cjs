'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { randomUUID } = require('node:crypto');
const { execFileSync, spawnSync } = require('node:child_process');
const { t, getLocale } = require('./i18n.cjs');

const MIN_FREE_BYTES = 5 * 1024 * 1024 * 1024; // 5 GiB
const POINTER_FILE = 'library.json';
const LIBRARY_META_FILE = 'library.json';
const SQLITE_EXTS = new Set(['.sqlite3', '.sqlite', '.db']);

function pathModFor(platform) {
  return platform === 'win32' ? path.win32 : path.posix;
}

function normForCompare(raw, platform) {
  const pm = pathModFor(platform);
  let p = pm.resolve(String(raw || ''));
  const root = pm.parse(p).root;
  while (p.length > root.length && (p.endsWith('/') || p.endsWith('\\'))) {
    p = p.slice(0, -1);
  }
  return platform === 'win32' ? p.toLowerCase() : p;
}

function isSameOrSubpath(candidate, base, platform) {
  const pm = pathModFor(platform);
  const c = normForCompare(candidate, platform);
  const b = normForCompare(base, platform);
  if (!c || !b) return false;
  if (c === b) return true;
  const sep = pm.sep;
  const prefix = b.endsWith(sep) ? b : b + sep;
  return c.startsWith(prefix);
}

function formatBytes(bytes, locale = getLocale()) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let v = n;
  let u = 0;
  while (v >= 1024 && u < units.length - 1) {
    v /= 1024;
    u++;
  }
  const digits = u <= 1 ? 0 : 1;
  try {
    return `${new Intl.NumberFormat(locale || 'en', { maximumFractionDigits: digits, minimumFractionDigits: digits > 0 && v < 10 ? 1 : 0 }).format(v)} ${units[u]}`;
  } catch {
    return `${v.toFixed(digits)} ${units[u]}`;
  }
}

function writeJsonAtomic(filePath, payload, fsImpl = fs) {
  const dir = path.dirname(filePath);
  fsImpl.mkdirSync(dir, { recursive: true });
  const tmp = path.join(dir, `.${path.basename(filePath)}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`);
  try {
    fsImpl.writeFileSync(tmp, JSON.stringify(payload, null, 2) + '\n', 'utf8');
    fsImpl.renameSync(tmp, filePath);
  } finally {
    try {
      if (fsImpl.existsSync(tmp)) fsImpl.unlinkSync(tmp);
    } catch {}
  }
}

function pointerPath(configDir) {
  return path.join(configDir, POINTER_FILE);
}

// The object in a JSON file, or an error that names the file.
function readJsonObject(file, fsImpl) {
  try {
    const raw = JSON.parse(fsImpl.readFileSync(file, 'utf8'));
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new Error('expected a JSON object');
    return raw;
  } catch (err) {
    throw new Error(t('文件无法读取：{file}（{error}）', { file, error: err.message }), { cause: err });
  }
}

function readPointer(configDir, fsImpl = fs) {
  const file = pointerPath(configDir);
  if (!fsImpl.existsSync(file)) return null;
  const raw = readJsonObject(file, fsImpl);
  if (typeof raw.path !== 'string' || !raw.path.trim()) {
    throw new Error(t('文件无法读取：{file}（{error}）', { file, error: 'path is missing' }));
  }
  return { path: raw.path.trim(), updatedAt: raw.updatedAt || null };
}

function writePointer(configDir, libraryDir, fsImpl = fs, platform = process.platform) {
  const pm = pathModFor(platform);
  const resolved = pm.resolve(String(libraryDir));
  const payload = { path: resolved, updatedAt: new Date().toISOString() };
  writeJsonAtomic(pointerPath(configDir), payload, fsImpl);
  return payload;
}

function readLibraryMeta(libraryDir, fsImpl = fs) {
  const file = path.join(libraryDir, LIBRARY_META_FILE);
  if (!fsImpl.existsSync(file)) return null;
  return readJsonObject(file, fsImpl);
}

function isExistingLibrary(dir, fsImpl = fs) {
  if (!fsImpl.existsSync(dir)) return false;
  let st;
  try {
    st = fsImpl.statSync(dir);
  } catch (err) {
    if (err?.code === 'ENOENT') return false;
    throw err;
  }
  if (!st.isDirectory()) return false;
  const meta = readLibraryMeta(dir, fsImpl);
  if (meta && (typeof meta.id === 'string' || Array.isArray(meta.previousRoots))) return true;
  const catalog = path.join(dir, 'catalog.sqlite3');
  if (fsImpl.existsSync(catalog) && fsImpl.statSync(catalog).isFile()) return true;
  return false;
}

function ensureLibraryMeta(libraryDir, fsImpl = fs) {
  fsImpl.mkdirSync(libraryDir, { recursive: true });
  const existing = readLibraryMeta(libraryDir, fsImpl);
  if (existing && typeof existing.id === 'string' && existing.id.trim() && Array.isArray(existing.previousRoots)) {
    return existing;
  }
  const meta = {
    id: (existing && typeof existing.id === 'string' && existing.id.trim()) || randomUUID().replace(/-/g, ''),
    createdAt: (existing && typeof existing.createdAt === 'string' && existing.createdAt) || new Date().toISOString(),
    previousRoots: Array.isArray(existing?.previousRoots) ? existing.previousRoots.filter((x) => typeof x === 'string' && x.trim()) : [],
  };
  writeJsonAtomic(path.join(libraryDir, LIBRARY_META_FILE), meta, fsImpl);
  return meta;
}

function appendPreviousRoot(libraryDir, oldRoot, fsImpl = fs, platform = process.platform) {
  const meta = ensureLibraryMeta(libraryDir, fsImpl);
  const currentNorm = normForCompare(libraryDir, platform);
  const oldNorm = normForCompare(oldRoot, platform);
  const prev = Array.isArray(meta.previousRoots) ? [...meta.previousRoots] : [];
  if (oldNorm && oldNorm !== currentNorm) {
    if (!prev.some((item) => normForCompare(item, platform) === oldNorm)) {
      prev.push(String(oldRoot));
    }
  }
  meta.previousRoots = prev.filter((item) => normForCompare(item, platform) !== currentNorm);
  writeJsonAtomic(path.join(libraryDir, LIBRARY_META_FILE), meta, fsImpl);
  return meta;
}

function listWindowsDrives(execImpl = execFileSync) {
  try {
    const out = execImpl(
      'powershell.exe',
      [
        '-NoProfile',
        '-NonInteractive',
        '-Command',
        'Get-CimInstance Win32_LogicalDisk | Select-Object DeviceID,DriveType,FreeSpace,Size | ConvertTo-Json -Compress',
      ],
      { encoding: 'utf8', timeout: 5000, windowsHide: true },
    );
    const trimmed = String(out || '').trim();
    if (!trimmed) return [];
    const parsed = JSON.parse(trimmed);
    const list = Array.isArray(parsed) ? parsed : [parsed];
    return list
      .filter((d) => d && typeof d.DeviceID === 'string')
      .map((d) => ({
        deviceId: d.DeviceID.trim().toUpperCase(),
        driveType: Number(d.DriveType),
        freeBytes: Number(d.FreeSpace ?? 0),
        totalBytes: Number(d.Size ?? 0),
      }));
  } catch {
    return [];
  }
}

function nearestExistingDir(targetPath, fsImpl = fs, platform = process.platform) {
  const pm = pathModFor(platform);
  let cur = pm.resolve(String(targetPath || ''));
  for (let i = 0; i < 64; i++) {
    try {
      if (fsImpl.existsSync(cur) && fsImpl.statSync(cur).isDirectory()) return cur;
    } catch {}
    const parent = pm.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return null;
}

function getFreeBytesForPath(targetPath, { fsImpl = fs, statfsImpl = fs.statfsSync, platform = process.platform } = {}) {
  const existing = nearestExistingDir(targetPath, fsImpl, platform);
  if (!existing || typeof statfsImpl !== 'function') return null;
  try {
    const st = statfsImpl(existing);
    if (!st) return null;
    const bsize = Number(st.bsize || 0);
    const avail = Number(st.bavail ?? st.bfree ?? 0);
    if (bsize > 0 && Number.isFinite(avail) && avail >= 0) return avail * bsize;
  } catch {}
  return null;
}

function suggestLibraryPath({
  platform = process.platform,
  env = process.env,
  homedir = os.homedir(),
  drives = null,
  fsImpl = fs,
  statfsImpl = fs.statfsSync,
  execImpl = execFileSync,
} = {}) {
  if (platform === 'win32') {
    const systemDrive = String(env.SystemDrive || 'C:').trim().toUpperCase();
    const list = Array.isArray(drives) ? drives : listWindowsDrives(execImpl);
    // DriveType 3 is local fixed disk; ignore removable (2), network (4), optical (5), RAM (6).
    const fixed = list.filter(
      (d) =>
        d &&
        Number(d.driveType) === 3 &&
        typeof d.deviceId === 'string' &&
        /^[A-Za-z]:$/.test(d.deviceId.trim()) &&
        Number.isFinite(Number(d.freeBytes)) &&
        Number(d.freeBytes) >= 0,
    );
    const nonSystem = fixed
      .filter((d) => d.deviceId.trim().toUpperCase() !== systemDrive)
      .sort((a, b) => Number(b.freeBytes) - Number(a.freeBytes));
    if (nonSystem.length > 0) {
      const best = nonSystem[0];
      const suggested = `${best.deviceId.trim().toUpperCase()}\\AssetStudio`;
      return {
        path: suggested,
        freeBytes: Number(best.freeBytes),
        isSystemDrive: false,
      };
    }
    const profile = (env.USERPROFILE && String(env.USERPROFILE).trim()) || homedir;
    const fallback = path.win32.join(profile, 'AssetStudio');
    const sysEntry = fixed.find((d) => d.deviceId.trim().toUpperCase() === systemDrive);
    const freeBytes = sysEntry ? Number(sysEntry.freeBytes) : getFreeBytesForPath(fallback, { fsImpl, statfsImpl, platform });
    return {
      path: fallback,
      freeBytes,
      isSystemDrive: true,
    };
  }
  const suggested = path.posix.join(homedir, 'AssetStudio');
  const freeBytes = getFreeBytesForPath(suggested, { fsImpl, statfsImpl, platform });
  return {
    path: suggested,
    freeBytes,
    isSystemDrive: false,
  };
}

function probeWritable(dirPath, fsImpl = fs, platform = process.platform) {
  const pm = pathModFor(platform);
  const probe = pm.join(dirPath, `.assetstudio-write-probe-${process.pid}-${randomUUID().slice(0, 8)}`);
  try {
    fsImpl.writeFileSync(probe, 'ok');
    fsImpl.unlinkSync(probe);
    return true;
  } catch {
    try {
      if (fsImpl.existsSync(probe)) fsImpl.unlinkSync(probe);
    } catch {}
    return false;
  }
}

const MAX_WINDOWS_LIBRARY_PATH = 100;

function validateLibraryPath(
  targetPath,
  {
    installDir = null,
    currentLibraryDir = null,
    minFreeBytes = MIN_FREE_BYTES,
    requiredBytes = 0,
    allowExistingLibrary = true,
    platform = process.platform,
    fsImpl = fs,
    statfsImpl = fs.statfsSync,
  } = {},
) {
  const pm = pathModFor(platform);
  const raw = String(targetPath || '').trim();
  if (!raw) {
    return {
      ok: false,
      code: 'EMPTY_PATH',
      message: t('请选择一个资产库文件夹。'),
      resolvedPath: '',
      isExistingLibrary: false,
      freeBytes: null,
    };
  }
  const resolved = pm.resolve(raw);

  // Files sit up to about 150 characters below the library folder (workflow runs, exported components); Windows
  // refuses paths over 260 characters, so a deeper folder would fail to save them.
  if (platform === 'win32' && resolved.length > MAX_WINDOWS_LIBRARY_PATH) {
    return {
      ok: false,
      code: 'PATH_TOO_LONG',
      message: t('这个文件夹的路径太长（超过 {max} 个字符），Windows 无法保存资产库里较深的文件，请选择更短的路径。', { max: MAX_WINDOWS_LIBRARY_PATH }),
      resolvedPath: resolved,
      isExistingLibrary: false,
      freeBytes: null,
    };
  }

  if (installDir && (isSameOrSubpath(resolved, installDir, platform) || isSameOrSubpath(installDir, resolved, platform))) {
    return {
      ok: false,
      code: 'INSIDE_INSTALL_DIR',
      message: t('不能将资产库放在软件安装目录内，请选择其他文件夹。'),
      resolvedPath: resolved,
      isExistingLibrary: false,
      freeBytes: null,
    };
  }

  if (currentLibraryDir) {
    if (normForCompare(resolved, platform) === normForCompare(currentLibraryDir, platform)) {
      return {
        ok: false,
        code: 'SAME_PATH',
        message: t('新位置与当前资产库相同，请选择其他文件夹。'),
        resolvedPath: resolved,
        isExistingLibrary: false,
        freeBytes: null,
      };
    }
    if (
      isSameOrSubpath(resolved, currentLibraryDir, platform) ||
      isSameOrSubpath(currentLibraryDir, resolved, platform)
    ) {
      return {
        ok: false,
        code: 'NESTED_PATH',
        message: t('新位置不能位于当前资产库内部，也不能包含当前资产库。'),
        resolvedPath: resolved,
        isExistingLibrary: false,
        freeBytes: null,
      };
    }
  }

  let existingLib = false;
  let exists = false;
  try {
    exists = fsImpl.existsSync(resolved);
  } catch {
    exists = false;
  }

  if (exists) {
    let st;
    try {
      st = fsImpl.statSync(resolved);
    } catch {
      return {
        ok: false,
        code: 'UNREADABLE',
        message: t('无法访问所选路径，请检查磁盘或权限。'),
        resolvedPath: resolved,
        isExistingLibrary: false,
        freeBytes: null,
      };
    }
    if (!st.isDirectory()) {
      return {
        ok: false,
        code: 'NOT_DIRECTORY',
        message: t('所选路径是一个文件，请选择文件夹。'),
        resolvedPath: resolved,
        isExistingLibrary: false,
        freeBytes: null,
      };
    }
    existingLib = isExistingLibrary(resolved, fsImpl);
    let entries = [];
    try {
      entries = fsImpl.readdirSync(resolved);
    } catch {
      return {
        ok: false,
        code: 'NOT_WRITABLE',
        message: t('没有该目录的读写权限，请更换其他文件夹。'),
        resolvedPath: resolved,
        isExistingLibrary: existingLib,
        freeBytes: null,
      };
    }
    if (entries.length > 0) {
      if (!existingLib) {
        return {
          ok: false,
          code: 'NON_EMPTY_DIR',
          message: t('该文件夹不为空且不是 AssetStudio 资产库，请选择空文件夹或新建子文件夹。'),
          resolvedPath: resolved,
          isExistingLibrary: false,
          freeBytes: getFreeBytesForPath(resolved, { fsImpl, statfsImpl, platform }),
        };
      }
      if (!allowExistingLibrary) {
        return {
          ok: false,
          code: 'DEST_NOT_EMPTY',
          message: t('目标文件夹不为空，请选择空文件夹用于迁入资产库。'),
          resolvedPath: resolved,
          isExistingLibrary: true,
          freeBytes: getFreeBytesForPath(resolved, { fsImpl, statfsImpl, platform }),
        };
      }
    }
  }

  const checkDir = exists ? resolved : nearestExistingDir(resolved, fsImpl, platform);
  if (!checkDir || !probeWritable(checkDir, fsImpl, platform)) {
    return {
      ok: false,
      code: 'NOT_WRITABLE',
      message: t('没有该目录的写入权限，请更换其他文件夹。'),
      resolvedPath: resolved,
      isExistingLibrary: existingLib,
      freeBytes: getFreeBytesForPath(resolved, { fsImpl, statfsImpl, platform }),
    };
  }

  const freeBytes = getFreeBytesForPath(resolved, { fsImpl, statfsImpl, platform });
  const threshold = Math.max(Number(minFreeBytes) || 0, Number(requiredBytes) || 0);
  if (freeBytes !== null && threshold > 0 && freeBytes < threshold) {
    return {
      ok: false,
      code: 'LOW_DISK_SPACE',
      message: t('所在磁盘可用空间不足（当前可用 {free}，至少需要 {required}）。', {
        free: formatBytes(freeBytes),
        required: formatBytes(threshold),
      }),
      resolvedPath: resolved,
      isExistingLibrary: existingLib,
      freeBytes,
      requiredBytes: threshold,
    };
  }

  return {
    ok: true,
    code: existingLib ? 'EXISTING_LIBRARY' : 'OK',
    message: existingLib ? t('检测到已有 AssetStudio 资产库，确认后将直接使用。') : '',
    resolvedPath: resolved,
    isExistingLibrary: existingLib,
    freeBytes,
  };
}

function resolveStartupLibrary({
  configDir,
  envDataDir = null,
  fsImpl = fs,
  platform = process.platform,
} = {}) {
  if (envDataDir && String(envDataDir).trim()) {
    const resolved = pathModFor(platform).resolve(String(envDataDir).trim());
    return { status: 'ready', path: resolved, source: 'env' };
  }
  let pointer;
  try {
    pointer = readPointer(configDir, fsImpl);
  } catch (err) {
    // There is a library somewhere: the user has to point to it. Offering a first-run setup would look like lost assets.
    return { status: 'missing', path: null, source: 'pointer', error: err.message };
  }
  if (!pointer) {
    return { status: 'needs_setup', path: null, source: 'none' };
  }
  try {
    if (fsImpl.existsSync(pointer.path) && fsImpl.statSync(pointer.path).isDirectory()) {
      return { status: 'ready', path: pointer.path, source: 'pointer' };
    }
  } catch {}
  return { status: 'missing', path: pointer.path, source: 'pointer' };
}

function walkFiles(rootDir, fsImpl = fs) {
  const dirs = [];
  const files = [];
  let totalBytes = 0;

  function visit(absDir, relDir) {
    const entries = fsImpl.readdirSync(absDir, { withFileTypes: true });
    for (const entry of entries) {
      const abs = path.join(absDir, entry.name);
      const rel = relDir ? `${relDir}/${entry.name}` : entry.name;
      if (entry.isSymbolicLink && entry.isSymbolicLink()) continue;
      if (entry.isDirectory()) {
        dirs.push(rel);
        visit(abs, rel);
      } else if (entry.isFile()) {
        const st = fsImpl.statSync(abs);
        files.push({ rel, abs, size: st.size });
        totalBytes += st.size;
      }
    }
  }

  visit(rootDir, '');
  return { dirs, files, totalBytes };
}

function defaultCheckSqlite(filePath, { coreExe = null, coreArgs = [] } = {}) {
  try {
    const { DatabaseSync } = require('node:sqlite');
    const db = new DatabaseSync(filePath, { readOnly: true });
    try {
      const rows = db.prepare('PRAGMA integrity_check').all();
      const ok = rows.length === 1 && rows[0] && rows[0].integrity_check === 'ok';
      if (!ok) throw new Error(t('数据库完整性校验失败：{file}', { file: path.basename(filePath) }));
      return true;
    } finally {
      db.close();
    }
  } catch (err) {
    if (err && err.code !== 'ERR_UNKNOWN_BUILTIN_MODULE' && err.code !== 'MODULE_NOT_FOUND') {
      throw err;
    }
  }
  if (coreExe) {
    const res = spawnSync(coreExe, [...coreArgs, 'check-sqlite', '--sqlite-file', filePath], {
      encoding: 'utf8',
      windowsHide: true,
    });
    if (res.status !== 0) {
      throw new Error(t('数据库完整性校验失败：{file}', { file: path.basename(filePath) }));
    }
    return true;
  }
  throw new Error(t('无法校验 SQLite 数据库完整性'));
}

async function copyFileWithProgress(src, dest, onChunk, isCancelled, fsImpl = fs) {
  await new Promise((resolve, reject) => {
    const read = fsImpl.createReadStream(src, { highWaterMark: 1024 * 1024 });
    const write = fsImpl.createWriteStream(dest);
    let settled = false;
    const fail = (err) => {
      if (settled) return;
      settled = true;
      read.destroy();
      write.destroy();
      reject(err);
    };
    read.on('data', (chunk) => {
      if (isCancelled && isCancelled()) {
        const err = new Error(t('已取消资产库迁移'));
        err.code = 'MOVE_CANCELLED';
        fail(err);
        return;
      }
      onChunk(chunk.length);
    });
    read.on('error', fail);
    write.on('error', fail);
    write.on('finish', () => {
      if (!settled) {
        settled = true;
        resolve();
      }
    });
    read.pipe(write);
  });
}

async function moveLibrary({
  fromDir,
  toDir,
  configDir,
  installDir = null,
  minFreeBytes = MIN_FREE_BYTES,
  getActiveTasks = async () => [],
  stopDaemon = async () => {},
  startDaemon = async () => {},
  onProgress = () => {},
  isCancelled = () => false,
  forceCrossVolume = false,
  copyFileImpl = null,
  checkSqliteImpl = null,
  coreExe = null,
  coreArgs = [],
  fsImpl = fs,
  statfsImpl = fs.statfsSync,
  platform = process.platform,
} = {}) {
  const activeTasks = await getActiveTasks();
  if (Array.isArray(activeTasks) && activeTasks.length > 0) {
    return {
      ok: false,
      code: 'TASKS_RUNNING',
      message: t('当前有任务正在运行，请等待或停止后再更改资产库位置。'),
      activeTasks,
    };
  }

  const check = validateLibraryPath(toDir, {
    installDir,
    currentLibraryDir: fromDir,
    minFreeBytes,
    allowExistingLibrary: false,
    platform,
    fsImpl,
    statfsImpl,
  });
  if (!check.ok) {
    return { ok: false, code: check.code, message: check.message };
  }

  const target = check.resolvedPath;
  const source = pathModFor(platform).resolve(fromDir);
  const existedEmpty = fsImpl.existsSync(target);
  let pointerWritten = false;
  let createdTarget = false;
  let daemonStopped = false;

  const emit = (payload) => {
    try {
      onProgress(payload);
    } catch {}
  };

  try {
    emit({ phase: 'stopping', copiedBytes: 0, totalBytes: 0, copiedFiles: 0, totalFiles: 0, currentFile: '', canCancel: true });
    await stopDaemon();
    daemonStopped = true;

    if (isCancelled()) {
      const err = new Error(t('已取消资产库迁移'));
      err.code = 'MOVE_CANCELLED';
      throw err;
    }

    fsImpl.mkdirSync(path.dirname(target), { recursive: true });

    // Fast path: same-volume atomic rename.
    let renamed = false;
    if (!forceCrossVolume) {
      try {
        if (existedEmpty) fsImpl.rmdirSync(target);
        fsImpl.renameSync(source, target);
        renamed = true;
      } catch (err) {
        if (existedEmpty && !fsImpl.existsSync(target)) {
          try { fsImpl.mkdirSync(target, { recursive: true }); } catch {}
        }
        if (err && err.code !== 'EXDEV' && err.code !== 'EPERM' && err.code !== 'EACCES') {
          throw err;
        }
      }
    }

    if (renamed) {
      emit({ phase: 'verifying', copiedBytes: 0, totalBytes: 0, copiedFiles: 0, totalFiles: 0, currentFile: '', canCancel: false });
      appendPreviousRoot(target, source, fsImpl, platform);
      writePointer(configDir, target, fsImpl, platform);
      pointerWritten = true;
      emit({ phase: 'starting', copiedBytes: 0, totalBytes: 0, copiedFiles: 0, totalFiles: 0, currentFile: '', canCancel: false });
      await startDaemon(target);
      emit({ phase: 'done', copiedBytes: 0, totalBytes: 0, copiedFiles: 0, totalFiles: 0, currentFile: '', canCancel: false, path: target });
      return { ok: true, mode: 'rename', path: target };
    }

    // Cross-volume path: copy -> verify count/size/SQLite -> write meta & pointer -> delete source -> start daemon.
    const manifest = walkFiles(source, fsImpl);
    const needBytes = Math.max(Number(minFreeBytes) || 0, manifest.totalBytes);
    const freeBytes = getFreeBytesForPath(target, { fsImpl, statfsImpl, platform });
    if (freeBytes !== null && freeBytes < needBytes) {
      const err = new Error(
        t('所在磁盘可用空间不足（当前可用 {free}，至少需要 {required}）。', {
          free: formatBytes(freeBytes),
          required: formatBytes(needBytes),
        }),
      );
      err.code = 'LOW_DISK_SPACE';
      throw err;
    }

    fsImpl.mkdirSync(target, { recursive: true });
    createdTarget = !existedEmpty;
    for (const relDir of manifest.dirs) {
      fsImpl.mkdirSync(path.join(target, relDir), { recursive: true });
    }

    let copiedBytes = 0;
    let copiedFiles = 0;
    emit({
      phase: 'copying',
      copiedBytes: 0,
      totalBytes: manifest.totalBytes,
      copiedFiles: 0,
      totalFiles: manifest.files.length,
      currentFile: '',
      canCancel: true,
    });

    for (const item of manifest.files) {
      if (isCancelled()) {
        const err = new Error(t('已取消资产库迁移'));
        err.code = 'MOVE_CANCELLED';
        throw err;
      }
      const destFile = path.join(target, item.rel);
      emit({
        phase: 'copying',
        copiedBytes,
        totalBytes: manifest.totalBytes,
        copiedFiles,
        totalFiles: manifest.files.length,
        currentFile: item.rel,
        canCancel: true,
      });
      if (copyFileImpl) {
        await copyFileImpl(item.abs, destFile, item, (delta) => {
          copiedBytes += delta;
          emit({
            phase: 'copying',
            copiedBytes,
            totalBytes: manifest.totalBytes,
            copiedFiles,
            totalFiles: manifest.files.length,
            currentFile: item.rel,
            canCancel: true,
          });
        });
      } else {
        await copyFileWithProgress(
          item.abs,
          destFile,
          (delta) => {
            copiedBytes += delta;
            emit({
              phase: 'copying',
              copiedBytes,
              totalBytes: manifest.totalBytes,
              copiedFiles,
              totalFiles: manifest.files.length,
              currentFile: item.rel,
              canCancel: true,
            });
          },
          isCancelled,
          fsImpl,
        );
      }
      copiedFiles += 1;
    }

    if (isCancelled()) {
      const err = new Error(t('已取消资产库迁移'));
      err.code = 'MOVE_CANCELLED';
      throw err;
    }

    // Verify file count, total byte size, and SQLite integrity before committing pointer.
    emit({
      phase: 'verifying',
      copiedBytes: manifest.totalBytes,
      totalBytes: manifest.totalBytes,
      copiedFiles: manifest.files.length,
      totalFiles: manifest.files.length,
      currentFile: '',
      canCancel: true,
    });

    const copiedManifest = walkFiles(target, fsImpl);
    if (copiedManifest.files.length !== manifest.files.length || copiedManifest.totalBytes !== manifest.totalBytes) {
      const err = new Error(t('迁移校验失败：目标文件数量或总大小与原资产库不一致。'));
      err.code = 'VERIFY_MISMATCH';
      throw err;
    }

    const sqliteChecker = checkSqliteImpl || ((fp) => defaultCheckSqlite(fp, { coreExe, coreArgs }));
    for (const item of copiedManifest.files) {
      const ext = path.extname(item.rel).toLowerCase();
      if (!SQLITE_EXTS.has(ext)) continue;
      emit({
        phase: 'verifying',
        copiedBytes: manifest.totalBytes,
        totalBytes: manifest.totalBytes,
        copiedFiles: manifest.files.length,
        totalFiles: manifest.files.length,
        currentFile: item.rel,
        canCancel: true,
      });
      await sqliteChecker(item.abs);
    }

    if (isCancelled()) {
      const err = new Error(t('已取消资产库迁移'));
      err.code = 'MOVE_CANCELLED';
      throw err;
    }

    // Commit point: record previousRoot and write pointer atomically before entering non-cancellable delete phase.
    appendPreviousRoot(target, source, fsImpl, platform);
    writePointer(configDir, target, fsImpl, platform);
    pointerWritten = true;

    emit({
      phase: 'deleting',
      copiedBytes: manifest.totalBytes,
      totalBytes: manifest.totalBytes,
      copiedFiles: manifest.files.length,
      totalFiles: manifest.files.length,
      currentFile: '',
      canCancel: false,
    });

    let deleteWarning = null;
    try {
      fsImpl.rmSync(source, { recursive: true, force: true });
    } catch (err) {
      deleteWarning = t('新资产库已就绪，但旧目录未能完全删除，请稍后手动清理：{path}', { path: source });
    }

    emit({
      phase: 'starting',
      copiedBytes: manifest.totalBytes,
      totalBytes: manifest.totalBytes,
      copiedFiles: manifest.files.length,
      totalFiles: manifest.files.length,
      currentFile: '',
      canCancel: false,
    });
    await startDaemon(target);
    emit({
      phase: 'done',
      copiedBytes: manifest.totalBytes,
      totalBytes: manifest.totalBytes,
      copiedFiles: manifest.files.length,
      totalFiles: manifest.files.length,
      currentFile: '',
      canCancel: false,
      path: target,
      warning: deleteWarning,
    });
    return { ok: true, mode: 'copy', path: target, warning: deleteWarning };
  } catch (err) {
    if (!pointerWritten) {
      // Any failure before pointer commit: clean partial copy and keep old library intact and running.
      try {
        if (fsImpl.existsSync(target) && normForCompare(target, platform) !== normForCompare(source, platform)) {
          if (createdTarget) {
            fsImpl.rmSync(target, { recursive: true, force: true });
          } else {
            for (const entry of fsImpl.readdirSync(target)) {
              fsImpl.rmSync(path.join(target, entry), { recursive: true, force: true });
            }
          }
        }
      } catch {}
      let restartError = null;
      if (daemonStopped) {
        try {
          await startDaemon(source);
        } catch (restartErr) {
          restartError = restartErr?.message || String(restartErr);
        }
      }
      const baseError = err?.message || String(err);
      const fullError = restartError ? `${baseError} (${restartError})` : baseError;
      emit({
        phase: 'error',
        copiedBytes: 0,
        totalBytes: 0,
        copiedFiles: 0,
        totalFiles: 0,
        currentFile: '',
        canCancel: false,
        error: fullError,
        ...(restartError ? { restartError } : {}),
      });
      return {
        ok: false,
        code: err?.code || 'MOVE_FAILED',
        message: fullError,
        ...(restartError ? { restartError } : {}),
      };
    }
    emit({
      phase: 'error',
      copiedBytes: 0,
      totalBytes: 0,
      copiedFiles: 0,
      totalFiles: 0,
      currentFile: '',
      canCancel: false,
      error: err?.message || String(err),
    });
    return {
      ok: false,
      code: err?.code || 'MOVE_FAILED',
      message: err?.message || String(err),
    };
  }
}

module.exports = {
  MIN_FREE_BYTES,
  POINTER_FILE,
  LIBRARY_META_FILE,
  formatBytes,
  pointerPath,
  readPointer,
  writePointer,
  readLibraryMeta,
  isExistingLibrary,
  ensureLibraryMeta,
  appendPreviousRoot,
  listWindowsDrives,
  getFreeBytesForPath,
  suggestLibraryPath,
  validateLibraryPath,
  resolveStartupLibrary,
  defaultCheckSqlite,
  moveLibrary,
};

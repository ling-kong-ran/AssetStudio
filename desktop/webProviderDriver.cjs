'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {randomUUID} = require('node:crypto');
const {setTimeout: delay} = require('node:timers/promises');
const {app} = require('electron');
const {pageAction} = require('./providerPage.cjs');
const {attachProviderDebugger} = require('./providerDebugger.cjs');
const {t} = require('./i18n.cjs');

const origins = new Map(Object.entries(require('../core_daemon/data/websites.json')).map(([id, {url}]) => [id, new URL(url).origin]));
const pollMs = 350;
const retryMs = 6000;
// How long an image job looks for a description box before it goes on without one.
const describeMs = 4000;
const captured = Symbol('archived download');
const worldId = 1001;

function failure(code, message) {
  return Object.assign(new Error(message), {code});
}

// executeJavaScript and CDP commands can remain pending across navigation or a
// crashed renderer. Remove each waiter's abort listener as soon as it settles.
function interruptible(promise, signal) {
  return new Promise((resolve, reject) => {
    const abort = () => reject(signal.reason);
    Promise.resolve(promise).then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
    if (signal.aborted) abort();
    else signal.addEventListener('abort', abort, {once: true});
  });
}

async function loadRules(provider) {
  const map = JSON.parse(await fs.readFile(path.join(__dirname, 'providerSelectors.json'), 'utf8'));
  const rules = map[provider];
  // A per-user copy is editable even when the bundled defaults live in app.asar.
  if (app) {
    try {
      const override = JSON.parse(await fs.readFile(path.join(app.getPath('userData'), 'providerSelectors.json'), 'utf8'));
      const custom = override[provider] ?? {};
      const authWall = {};
      for (const [key, defaults] of Object.entries(rules.authWall)) {
        authWall[key] = [...new Set([...defaults, ...(custom.authWall?.[key] ?? [])])];
      }
      return {...rules, ...custom, authWall};
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
  }
  return rules;
}

function imageBuffer(bytes) {
  if (bytes == null) return null;
  const view = ArrayBuffer.isView(bytes)
    ? Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    : bytes instanceof ArrayBuffer ? Buffer.from(bytes) : null;
  if (!view?.length || view.length > 128 * 1024 * 1024) {
    throw failure('INVALID_IMAGE', t('参考图片必须为有效的二进制数据，且不超过 128 MiB'));
  }
  return view;
}

function imageFilename(name) {
  const leaf = path.win32.basename(String(name || 'reference.png')).replace(/[<>:"|?*\x00-\x1f]/g, '_');
  if (!/\.[a-z0-9]{1,8}$/i.test(leaf) || leaf.length > 160 || /^(?:con|prn|aux|nul|com\d|lpt\d)\./i.test(leaf)) {
    return 'reference.png';
  }
  return leaf;
}

class ProviderJob {
  constructor(options, dependencies) {
    Object.assign(this, dependencies);
    this.id = options.jobId ?? randomUUID();
    this.provider = options.provider;
    if (!origins.has(this.provider)) throw failure('INVALID_PROVIDER', t('未知模型供应商'));
    if (typeof this.id !== 'string' || !this.id.trim() || this.id.length > 128) {
      throw failure('INVALID_JOB', t('任务 ID 必须为 1 至 128 个字符'));
    }
    this.prompt = options.prompt == null ? '' : options.prompt;
    if (typeof this.prompt !== 'string') throw failure('INVALID_PROMPT', t('提示词必须为文本'));
    this.prompt = this.prompt.trim();
    this.bytes = imageBuffer(options.imageBytes);
    if (!this.prompt && !this.bytes) throw failure('INVALID_PROMPT', t('请输入模型描述或提供参考图片'));
    this.imageName = imageFilename(options.imageName);
    this.operation = {kind: this.provider + '_web_auto', provider: this.provider, prompt: this.prompt, automated: true};
    const metadata = JSON.stringify(this.operation);
    if (metadata.length > 8192 || new URLSearchParams({operation: metadata}).toString().length > 10240) {
      throw failure('INVALID_PROMPT', t('提示词过长，无法保存完整的模型来源记录'));
    }
    this.showWindow = options.showWindow !== false;
    this.timeoutMs = options.timeoutMs ?? 480000;
    if (!Number.isInteger(this.timeoutMs) || this.timeoutMs < 1 || this.timeoutMs > 2147483647) {
      throw failure('INVALID_TIMEOUT', t('超时时间必须为有效的正整数毫秒值'));
    }
    // How long a job waits for a person (a sign-in, a click it could not make) before anything was submitted;
    // without it the job waits until its own deadline.
    this.loginWaitMs = options.loginWaitMs ?? Infinity;
    if (typeof this.loginWaitMs !== 'number' || !(this.loginWaitMs >= 0)) {
      throw failure('INVALID_TIMEOUT', t('超时时间必须为有效的正整数毫秒值'));
    }
    this.controller = new AbortController();
    this.signal = this.controller.signal;
    this.stage = null;
    this.submissionStarted = false;
  }

  emit(stage, percent, message, extra) {
    // Only show a percentage supplied by the provider, or a completed import.
    if (stage !== 'generating' && stage !== 'succeeded') percent = null;
    if (this.stage?.stage === stage && this.stage.percent === percent && this.stage.message === message) return;
    this.stage = {jobId: this.id, provider: this.provider, stage, percent, message, ...extra};
    this.onProgress?.({...this.stage});
  }

  stop(reason) { this.controller.abort(reason); }

  async sleep(ms) {
    await delay(ms, undefined, {signal: this.signal}).catch(() => this.signal.throwIfAborted());
  }

  async attach() {
    this.rules = await loadRules(this.provider);
    this.signal.throwIfAborted();
    const view = await interruptible(this.getProviderView(this.provider), this.signal);
    this.view = view;
    this.wc = view.webContents;
    // trustedOrigin is supplied by the main-process view factory, never by IPC.
    this.origin = view.trustedOrigin ?? origins.get(this.provider);
    this.loginRoutes = this.rules.authWall.urlPatterns.map(pattern => new RegExp(pattern, 'i'));
    this.closed = () => this.stop(failure('VIEW_CLOSED', t('供应商窗口已关闭或页面进程已退出')));
    this.wc.once('destroyed', this.closed);
    this.wc.once('render-process-gone', this.closed);
    if (this.wc.isDestroyed()) this.closed();
    this.signal.throwIfAborted();
  }

  // Is the user signed in? Only looks at the page: nothing is clicked, typed or shown. An answer counts once the
  // page has given it for settleMs, because these pages draw their sign-in button some time after loading.
  async login(settleMs = 2500) {
    const timer = setTimeout(() => this.stop(failure('TIMEOUT', t('供应商自动化任务已超时'))), this.timeoutMs);
    try {
      await this.attach();
      let answer, since;
      for (;;) {
        const page = await this.evaluate('inspect');
        // A human check or an unexpected site says nothing about the sign-in.
        const now = page.loading ? undefined : page.blocked || page.reason === 'human_verification' ? null : !page.auth;
        if (now !== answer) [answer, since] = [now, Date.now()];
        else if (now != null && Date.now() - since >= settleMs) return {ok: true, loggedIn: now, reason: page.reason ?? null};
        await this.sleep(pollMs);
      }
    } catch (error) {
      const reason = this.signal.aborted ? this.signal.reason : error;
      return {ok: true, loggedIn: null, reason: reason?.code ?? 'UNKNOWN'};
    } finally {
      clearTimeout(timer);
      this.release();
    }
  }

  release() {
    if (!this.wc || !this.closed) return;
    this.wc.removeListener('destroyed', this.closed);
    this.wc.removeListener('render-process-gone', this.closed);
  }

  async open() {
    this.emit('opening', 0, t('正在打开模型供应商工作区'));
    await this.attach();
    if (this.showWindow) await interruptible(this.showProviderWindow(this.provider, {asked: true}), this.signal);
    this.emit('checking_auth', 3, t('正在检查登录和人机验证状态'));
    await this.page('inspect');
    this.debug = attachProviderDebugger(this.wc, this.origin, this.provider);
    await interruptible(this.debug.enable(), this.signal);
  }

  async evaluate(action, payload) {
    this.signal.throwIfAborted();
    if (this.wc.isDestroyed()) throw failure('VIEW_CLOSED', t('供应商窗口已关闭'));
    if (this.view.hasAuthPopup?.()) return {auth: true};
    // A cross-origin challenge inside a nested frame is invisible to the top
    // document's selector queries. Frame URLs can be inspected without entering it.
    for (const frame of this.wc.mainFrame?.framesInSubtree ?? []) {
      const url = URL.canParse(frame.url) ? new URL(frame.url) : null;
      if (!url || !['http:', 'https:'].includes(url.protocol)) continue;
      if (this.loginRoutes.some(route => route.test(url.origin + url.pathname)) ||
          /(?:^|\.)(?:challenges\.cloudflare\.com|hcaptcha\.com|recaptcha\.net)$/.test(url.hostname) ||
          /\/(?:turnstile|recaptcha)(?:\/|$)/i.test(url.pathname)) return {auth: true};
    }
    if (this.wc.isLoadingMainFrame()) return {loading: true};
    const args = JSON.stringify([this.rules, action, {trustedOrigin: this.origin, jobId: this.id, ...payload}]);
    const code = '(' + pageAction.toString() + ')(...' + args + ')';
    try {
      return await interruptible(this.wc.executeJavaScriptInIsolatedWorld(worldId, [{code}]), this.signal);
    } catch (err) {
      this.signal.throwIfAborted();
      if (this.wc.isLoadingMainFrame() || /context.*destroyed|was disposed|frame.*detached/i.test(err.message)) {
        // A click can navigate before its JS result reaches Electron. Never
        // replay a potentially billable submission on an ambiguous outcome.
        return ['submit', 'export', 'confirm', 'glb'].includes(action) ? {ok: true, uncertain: true} : {loading: true};
      }
      throw err;
    }
  }

  async page(action, payload = {}) {
    const previous = this.stage;
    const name = this.provider === 'tripo' ? 'Tripo' : 'Meshy';
    let waiting = false;
    for (;;) {
      const result = await this.evaluate(waiting ? 'inspect' : action, payload);
      if (result.loading) {
        await this.sleep(waiting ? 1500 : pollMs);
        continue;
      }
      if (result.auth || result.blocked) {
        if (!waiting) {
          this.debug?.pauseObserving();
          this.emit('awaiting_auth', previous.percent, t('检测到登录或人机验证，请在 {name} 窗口中完成后任务将自动继续', {name}));
          await interruptible(this.showProviderWindow(this.provider), this.signal);
          waiting = Date.now();
        }
        // Once a generation is on its way the sign-in is worth waiting for: giving up would lose a paid model.
        if (!this.submissionStarted && Date.now() - waiting >= this.loginWaitMs) {
          throw failure('LOGIN_REQUIRED', t('{name} 还没有登录，任务没有开始', {name}));
        }
        await this.sleep(1500);
        continue;
      }
      if (!waiting) return result;
      if (this.submissionStarted) this.debug?.startObserving();
      this.emit(previous.stage, previous.percent, previous.message);
      waiting = false; // Repeat the original action with its in-page auth guard.
    }
  }

  armCapture() {
    if (this.capture) return;
    this.capture = this.registerDownloadCapture(this.provider, this.id, this.operation);
    this.capture.promise.then(asset => {
      if (!asset?.id) return this.stop(failure('IMPORT_FAILED', t('资产库未返回模型 ID')));
      this.asset = asset;
      this.stop(captured);
    }, error => this.stop(error));
  }

  async attention(message) {
    this.armCapture();
    if (this.stage.stage === 'needs_attention' && this.stage.message === message) return;
    this.emit('needs_attention', this.stage.percent, message);
    await interruptible(this.showProviderWindow(this.provider), this.signal);
  }

  async captureDownload() {
    this.emit('capturing_download', 95, t('正在等待 GLB 下载并加入资产库'));
    const started = Date.now();
    for (;;) {
      if (this.capture.started) {
        await interruptible(this.capture.promise, this.signal);
        this.signal.throwIfAborted();
      }
      await this.page('inspect');
      if (Date.now() - started >= retryMs) {
        await this.attention(t('请在供应商窗口中点击下载 GLB，模型将自动加入资产库'));
      }
      await this.sleep(pollMs);
    }
  }

  async step(attempt, message) {
    const previous = this.stage;
    const started = Date.now();
    let asked;
    for (;;) {
      if (this.capture?.started) await this.captureDownload();
      if (await attempt()) {
        if (this.stage.stage === 'needs_attention') this.emit(previous.stage, previous.percent, previous.message);
        return;
      }
      if (Date.now() - started >= retryMs) {
        await this.attention(message);
        asked ??= Date.now();
        if (!this.submissionStarted && Date.now() - asked >= this.loginWaitMs) {
          throw failure('TIMEOUT', t('供应商自动化任务已超时，停在：{stage}', {stage: message}));
        }
      }
      await this.sleep(pollMs);
    }
  }

  async upload() {
    this.imageDir = await fs.mkdtemp(path.join(app.getPath('temp'), 'studio-reference-'));
    this.imagePath = path.join(this.imageDir, this.imageName);
    await fs.writeFile(this.imagePath, this.bytes, {flag: 'wx'});
    await this.step(async () => {
      if (this.stage.stage === 'needs_attention' &&
          (await this.page('inspect', {imageName: this.imageName})).fileAttached) return true;
      const input = await this.page('file');
      if (!input.ok) return false;
      try {
        // Check auth again after resolving the live CDP node. A replaced
        // document invalidates the node ID rather than retargeting the upload.
        return await interruptible(this.debug.setFile(input.selector, this.imagePath, async () => {
          const status = await this.evaluate('inspect');
          this.signal.throwIfAborted();
          return status.ok && !status.auth && !status.blocked;
        }), this.signal);
      } catch (error) {
        this.signal.throwIfAborted();
        if (this.wc.isDestroyed()) throw error;
        return false;
      }
    }, t('请在供应商窗口选择参考图片，上传完成后将自动继续'));
  }

  async prepare() {
    this.emit('preparing', 8, t('正在选择模型生成模式'));
    const image = Boolean(this.bytes);
    let workspaceAttempted = false;
    await this.step(async () => {
      const mode = await this.page('mode', {image, workspaceAttempted});
      workspaceAttempted ||= Boolean(mode.workspaceOpened);
      return mode.ok;
    }, image ? t('请在供应商窗口点击图生 3D 模式') : t('请在供应商窗口点击文生 3D 模式'));
    this.emit('filling_prompt', 15, image ? t('正在上传参考图片并填写模型描述') : t('正在填写模型描述'));
    if (image) await this.upload();
    this.described = Boolean(this.prompt);
    const started = Date.now();
    if (this.prompt) await this.step(async () => {
      if ((await this.page('fill', {prompt: this.prompt})).ok) return true;
      // The picture says what to build. A page without a description box for pictures (Tripo) needs no person.
      if (!image || Date.now() - started < describeMs) return false;
      this.described = false;
      return true;
    }, t('请在供应商窗口打开模型描述输入框，任务将自动填写提示词'));
  }

  async submit() {
    this.emit('submitting', 22, t('正在提交生成任务'));
    this.baseline = await this.page('snapshot');
    this.debug.startObserving();
    const started = Date.now();
    for (;;) {
      const result = await this.page('submit', {
        prompt: this.described ? this.prompt : '', image: Boolean(this.bytes), imageName: this.imageName,
      });
      if (result.ok) {
        this.submissionStarted = true;
        return;
      }
      if (result.reason === 'prompt_changed') await this.page('fill', {prompt: this.prompt});
      if (Date.now() - started >= 60000) throw failure('SUBMIT_UNAVAILABLE', t('未找到可用的生成按钮，没有提交任务。'));
      await this.sleep(pollMs);
    }
  }

  scope() { return {baseline: this.baseline.items, taskId: this.debug.state.id}; }

  snapshot() { return this.page('snapshot', this.scope()); }

  async generate() {
    this.emit('generating', null, t('正在等待供应商确认任务'));
    let sawProgress = false;
    const start = Date.now();
    for (;;) {
      if (this.capture?.started) await this.captureDownload();
      const status = await this.snapshot();
      const task = this.debug.state;
      if (task.failed || (status.failed && !this.baseline.failed)) throw failure('GENERATION_FAILED', t('供应商报告模型生成失败'));
      const progressChanged = status.percent != null && status.percent !== this.baseline.percent;
      sawProgress ||= (status.busy && !this.baseline.busy) || (progressChanged && status.percent < 100);
      // A new canvas, navigation, a history refresh, or disappearing progress
      // alone is not a completion receipt. Never replay an uncertain click.
      const accepted = Boolean(task.id || sawProgress || status.matchedTask);
      const complete = task.done || (accepted && (status.cardReady ||
        (status.exportReady && !this.baseline.exportReady && progressChanged && status.percent === 100)));
      if (complete && (!status.busy || status.percent === 100 || task.done)) return;
      const percent = task.percent ?? (progressChanged ? status.percent : null);
      if (percent != null || status.queued) {
        this.emit('generating', percent,
          status.queued ? t('模型正在排队') : t('正在生成模型 {percent}%', {percent: String(percent)}));
      } else if (accepted) {
        this.emit('generating', null, t('正在等待模型生成'));
      } else if (Date.now() - start >= 90000) {
        throw failure('OUTCOME_UNKNOWN', t('未收到生成回执，请检查网站任务记录。不会自动重提。'));
      }
      await this.sleep(pollMs);
    }
  }

  async export() {
    this.armCapture();
    this.emit('exporting_glb', null, t('正在导出 GLB 模型'));
    const scope = this.scope();
    await this.step(async () => {
      const state = await this.snapshot();
      return state.glbAvailable || state.confirmReady || (await this.page('export', scope)).ok;
    }, t('请在供应商窗口点击本次生成模型的导出按钮，任务将自动选择 GLB'));
    await this.step(async () => (await this.page('glb', scope)).ok, t('请在导出面板中选择 GLB 格式'));
    await this.step(async () => (await this.page('confirm', scope)).ok, t('请在供应商窗口确认下载 GLB'));
    await this.captureDownload();
  }

  async run() {
    const timer = setTimeout(() => {
      const signIn = this.stage?.stage === 'awaiting_auth';
      this.stop(failure(signIn ? 'LOGIN_REQUIRED' : 'TIMEOUT', this.stage?.message
        ? t('供应商自动化任务已超时，停在：{stage}', {stage: this.stage.message}) : t('供应商自动化任务已超时')));
    }, this.timeoutMs);
    try {
      await this.open();
      await this.prepare();
      await this.submit();
      await this.generate();
      await this.export();
    } catch (err) {
      const reason = this.signal.aborted ? this.signal.reason : err;
      if (reason === captured) {
        if (this.stage.stage !== 'capturing_download') this.emit('capturing_download', 95, t('已捕获 GLB 下载'));
        this.emit('succeeded', 100, t('模型已加入资产库'), {asset: this.asset});
        return {ok: true, asset: this.asset};
      }
      const error = reason instanceof Error ? reason : new Error(String(reason));
      error.submitted = this.submissionStarted;
      this.emit(error.code === 'CANCELED' ? 'canceled' : 'failed', this.stage?.percent ?? 0,
        error.message, {error: error.message, code: error.code ?? 'AUTOMATION_FAILED'});
      throw error;
    } finally {
      clearTimeout(timer);
      this.capture?.dispose();
      this.debug?.dispose();
      this.release();
      if (this.imageDir) {
        if (this.imagePath) await fs.rm(this.imagePath, {force: true});
        await fs.rmdir(this.imageDir);
      }
    }
  }
}

function createWebProviderDriver({getProviderView, showProviderWindow, registerDownloadCapture, onProgress}) {
  // registerDownloadCapture owns the session's will-download hook and its gateway upload.
  const active = new Map();
  return {
    async runAutomation(options = {}) {
      const job = new ProviderJob(options, {getProviderView, showProviderWindow, registerDownloadCapture, onProgress});
      if (active.has(job.id) || Array.from(active.values()).some(other => other.provider === job.provider)) {
        throw failure('BUSY', t('同一工作区已有活动任务'));
      }
      active.set(job.id, job);
      try { return await job.run(); }
      finally { active.delete(job.id); }
    },
    /** {loggedIn: true | false | null}; null when the page did not tell. */
    async checkLogin(provider, {timeoutMs = 40000, settleMs} = {}) {
      const running = Array.from(active.values()).find(job => job.provider === provider);
      if (running) return {ok: true, loggedIn: running.stage?.stage === 'awaiting_auth' ? false : null, reason: 'BUSY'};
      const job = new ProviderJob({provider, prompt: 'sign-in check', timeoutMs},
        {getProviderView, showProviderWindow, registerDownloadCapture});
      active.set(job.id, job);
      try { return await job.login(settleMs); }
      finally { active.delete(job.id); }
    },
    cancelAutomation(jobId) {
      const job = active.get(jobId);
      if (!job || job.signal.aborted) return false;
      job.stop(failure('CANCELED', t('自动化任务已取消')));
      return true;
    },
    getAutomationState() { return Array.from(active.values()).filter(job => job.stage).map(job => ({...job.stage})); },
  };
}

module.exports = {createWebProviderDriver};

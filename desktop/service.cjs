'use strict';
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const os = require('node:os');
const net = require('node:net');
const {stripVTControlCharacters} = require('node:util');
const {spawn} = require('node:child_process');
const {Readable, pipeline} = require('node:stream');
const {t, setLocale} = require('./i18n.cjs');

// Anything long goes into the body; Node refuses a request whose first lines pass 16 KiB.
function validRoute(route, method) {
  if (!['GET','POST','PUT','PATCH','DELETE'].includes(method) || typeof route !== 'string' || !route.startsWith('/') ||
      route.startsWith('//') || /[\\#\x00-\x1f]/.test(route) || route.length > 12000) return false;
  const url = new URL(route, 'http://localhost');
  return url.origin === 'http://localhost' && /^\/(?:health$|mcp(?:\/|$)|concept-drafts(?:\/|$)|projects(?:\/|$)|ui(?:\/|$)|assets(?:\/|$)|commands(?:\/|$)|production\/|public\/|requests\/|storage(?:\/|$)|vfx\/textures\/|notes(?:\/|$)|scenes(?:\/|$)|workflow(?:\/|$))/.test(url.pathname);
}
// How long an answer takes is up to the service: sending a large model to an engine takes many minutes. `fetch` gives up
// after five without one. The connection is used once, but the service may not close it while it still refuses a body.
function ask(url, {method, headers, body, signal}) {
  return new Promise((resolve, reject) => {
    const request = http.request(url, {method, headers: {...headers, connection: 'keep-alive'}, signal, agent: false}, answer => {
      const empty = [204, 304].includes(answer.statusCode);
      if (empty) answer.resume();
      resolve(new Response(empty ? null : Readable.toWeb(answer), {status: answer.statusCode, headers: Object.entries(answer.headers).map(([name, value]) => [name, String(value)])}));
    });
    request.on('error', reject);
    if (body?.stream) pipeline(Readable.fromWeb(body.stream), request, error => { if (error) reject(error); });
    else request.end(body);
  });
}
function preferredPort(desired) {
  return new Promise((resolve,reject) => {
    const server = net.createServer();
    server.once('error', () => {
      const fb = net.createServer();
      fb.once('error', reject);
      fb.listen(0, '127.0.0.1', () => { const p = fb.address().port; fb.close(() => resolve(p)); });
    });
    server.listen(desired, '127.0.0.1', () => { const p = server.address().port; server.close(() => resolve(p)); });
  });
}
// Frozen backend name per OS; keep in sync with build/platform.cjs.
const CORE_EXE = process.platform === 'win32' ? 'assetstudio-core.exe' : 'assetstudio-core';
// Account secrets (session token, device key) handed to the daemon on stdin and sealed by the caller
// (Electron safeStorage); the daemon prints changes as one marked line on stdout. Without `secrets`
// the daemon keeps them in an owner-only file in its data directory.
const SECRET_MARKER='@@assetstudio-secrets@@ ';
function loadInitialSecrets(secrets){
  const text=secrets.load();
  if(text==null || text==='') return '{}';
  const parsed=JSON.parse(text);
  if(!parsed || typeof parsed!=='object' || Array.isArray(parsed)){
    throw new Error('Encrypted account secrets payload is not a JSON object.');
  }
  return text;
}
function relaySecrets(proc,secrets,initial,onSecretError){
  proc.stdin.on('error',()=>{});
  proc.stdin.end(initial.replace(/\n/g,'')+'\n');
  let buffered='';
  proc.stdout.on('data',chunk=>{
    buffered=(buffered+chunk.toString()).slice(-65536);
    let nl;
    while((nl=buffered.indexOf('\n'))>=0){
      const line=buffered.slice(0,nl);buffered=buffered.slice(nl+1);
      if(!line.startsWith(SECRET_MARKER))continue;
      try{
        secrets.save(Buffer.from(line.slice(SECRET_MARKER.length).trim(),'base64').toString('utf8'));
      }catch(err){
        const wrapped=err instanceof Error ? err : new Error(String(err));
        if(typeof onSecretError==='function') onSecretError(wrapped);
        else throw wrapped;
      }
    }
  });
}
/** Of the output of a service that did not start the last lines that say something: no notices, no stack frames. */
function lastWords(output) {
  return output.split(/\r?\n/).filter(line => /^\S/.test(line) && !/^(INFO:|Traceback |During handling of |The above exception )/.test(line)).slice(-5).join('\n');
}
function startFailure(output, logDir, waited) {
  const file = path.join(logDir, 'asset-service-start.log'), said = [t('资产服务启动失败。'), lastWords(output)];
  if (waited) said.push(t('等了 {n} 秒，它没有回应，也没有退出。电脑很忙时会这样，过一会儿再试。', {n: waited}));
  try {
    fs.mkdirSync(logDir, {recursive:true});
    fs.writeFileSync(file, output);
    said.push(t('完整日志：{file}', {file}));
  } catch (error) { said.push(t('没能写下日志：{reason}', {reason: error.message})); }
  return Error(said.filter(Boolean).join('\n'));
}
function createGateway({root,resources,dataDir,secrets,onSecretError,beforeStart,logDir=os.tmpdir(),patience=180}) { // seconds for a start-up that neither ends nor answers. No setting: those are read from the service
  let data = dataDir || process.env.ASSET_STUDIO_DATA_DIR || (!resources ? path.join(root, '.cache', 'studio_core') : null);
  if (!data) throw Error(t('未指定资产库位置，请先选择资产库文件夹。'));
  let child, starting, closed = false;
  // A dev reload can overtake an earlier boot. Only callers still waiting to send
  // their request may join the newer start. A library switch or stop ends the session.
  let session = {}, revision = 0;
  function ensureStarted() {
    if (starting) return starting;
    const owner = session, turn = revision;
    const current = () => !closed && owner === session && turn === revision;
    const boot = start(current).then(result => {
      if (!current()) throw Error(t('资产服务已关闭'));
      return result;
    }).catch(error => {
      if (starting === boot) starting = undefined;
      if (!closed && session === owner && revision !== turn) return ensureStarted();
      throw error;
    });
    starting = boot;
    return boot;
  }
  async function start(current) {
    if (!current()) throw Error(t('资产服务已关闭'));
    if (beforeStart) await beforeStart();
    if (!current()) throw Error(t('资产服务已关闭'));
    const desiredPort = Number(process.env.ASSET_STUDIO_CORE_PORT || 4178) || 4178;
    // Reuse an already-running healthy core_daemon for the same data dir if present!
    try {
      const existingToken = process.env.ASSET_STUDIO_TOKEN || fs.readFileSync(path.join(data,'token'),'utf8').trim();
      const existingBase = 'http://127.0.0.1:' + desiredPort;
      const probe = await fetch(existingBase + '/assets', {
        headers: { authorization: 'Bearer ' + existingToken },
        signal: AbortSignal.timeout(700),
      });
      if (probe.ok) {
        await probe.body.cancel();
        return { base: existingBase, token: existingToken };
      }
    } catch {}
    if (!current()) throw Error(t('资产服务已关闭'));
    const port = await preferredPort(desiredPort);
    if (!current()) throw Error(t('资产服务已关闭'));
    const exe = resources ? path.join(resources,'core',CORE_EXE) : path.join(root,'.venv',process.platform === 'win32'?'Scripts/python.exe':'bin/python');
    if (!fs.existsSync(exe)) throw Error(t('缺少资产服务运行环境。请安装完整桌面版。'));
    const args = resources ? [] : ['-m','core_daemon'];
    const env={...process.env,PYTHONUTF8:'1'};
    if(secrets) env.ASSET_STUDIO_SECRET_CHANNEL='stdio'; else delete env.ASSET_STUDIO_SECRET_CHANNEL;
    const initialSecrets = secrets ? loadInitialSecrets(secrets) : null;
    const proc = spawn(exe,[...args,'serve','--port',String(port),'--data-dir',data],{cwd:resources||root,windowsHide:true,stdio:secrets?['pipe','pipe','pipe']:['ignore','ignore','pipe'],env});
    child = proc;
    if(secrets) relaySecrets(proc,secrets,initialSecrets,onSecretError);
    const output = [], keep = b => output.push(b); // until it answers
    proc.stderr.on('data', keep);
    proc.on('error', e => {output.push(Buffer.from(e.message));});
    proc.on('exit',() => {if(child===proc){child=undefined;starting=undefined;}});
    const base='http://127.0.0.1:'+port;
    try {
      const ended = () => !current() || proc.exitCode!==null || proc.signalCode!==null, last = Date.now()+patience*1000;
      while(!ended() && Date.now()<last){
        try {
          const token = process.env.ASSET_STUDIO_TOKEN || fs.readFileSync(path.join(data,'token'),'utf8').trim();
          const check=await fetch(base+'/assets',{headers:{authorization:'Bearer '+token},signal:AbortSignal.timeout(10000)});
          if(check.ok){await check.body.cancel();proc.stderr.off('data',keep).resume();return {base,token};}
        } catch {}
        await new Promise(resolve=>setTimeout(resolve,150));
      }
      if(!current()) throw Error(t('资产服务已关闭'));
      throw startFailure(stripVTControlCharacters(Buffer.concat(output).toString()),logDir,ended()?0:patience);
    } catch(e){proc.kill();throw e;}
  }
  async function stop() {
    session = {};
    const old = child;
    child = undefined;
    starting = undefined;
    if (!old || old.exitCode !== null || old.signalCode !== null) return;
    await new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(killTimer);
        resolve();
      };
      old.once('exit', finish);
      const killTimer = setTimeout(() => {
        try { old.kill('SIGKILL'); } catch {}
        setTimeout(finish, 500);
      }, 4000);
      try { old.kill(); } catch { finish(); }
    });
  }
  return {
    get data() { return data; },
    setDataDir(nextDir) {
      if (data !== nextDir) { session = {}; data = nextDir; }
    },
    ensureStarted,
    stop,
    // `body`: bytes, text, or {stream, size} for one that is too large to hold.
    request:async function(route,method='GET',body,contentType='application/json',signal,opsToken,locale,project){
    // The renderer reports its interface language with every request; the shell follows it.
    const validLocale=typeof locale==='string' && /^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})?$/.test(locale);
    const validProject=typeof project==='string' && /^[A-Za-z0-9_-]{1,64}$/.test(project);
    if(validLocale) setLocale(locale);
    if(!validRoute(route,method)) throw Error(t('不支持的资产请求'));
    const serving=ensureStarted();
    const {base,token}=await serving;
    const headers={authorization:'Bearer '+token,'content-type':contentType};
    if(opsToken) headers['x-ops-token']=String(opsToken);
    // Interface language of the app; the daemon writes user-facing messages in it.
    if(validLocale) headers['x-studio-locale']=locale;
    if(validProject) headers['x-studio-project']=project;
    const sent=method==='GET'||method==='DELETE'?undefined:body;
    // With the size the daemon can say at once that the disk has no room for the file.
    if(sent?.stream) headers['content-length']=String(sent.size);
    return ask(base+route,{method,body:sent,headers,signal}).catch(e=>{
      if(signal?.aborted) throw e;
      // The connection broke. A daemon found running is nobody's child here, so its end is noticed only now.
      if(!child && starting===serving) starting=undefined;
      throw Error(t('资产服务中断了，没有收到这次请求的结果。请检查后重试。'),{cause:e});
    });
  },restart(){revision++;const old=child;child=undefined;starting=undefined;if(old){try{old.kill();}catch{}}},close(){closed=true;child?.kill();}};
}
module.exports={createGateway,validRoute,loadInitialSecrets,relaySecrets,CORE_EXE};

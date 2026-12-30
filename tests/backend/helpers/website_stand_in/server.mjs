// Two invented websites that make models, for tests of whoever operates such a site: other layout, other words, other
// language, other ways to upload and to download. They count what was started on them. Nothing outside this folder may
// know anything about them that a person could not see on the page.
//
//   kiln    English, plain JavaScript: a drop area without a file field, a question before it starts, icons without any
//           name, and the download in a menu that opens under the mouse. The file lies on another host and has no ending.
//   garden  Japanese, React: a hidden file field, a list of the system for the format, a table of earlier works, and a
//           download that opens a new window, which sends on to another host.
//
// Run directly it stands in for the real sites, to try the whole app: it prints how to start it.
import "../../../test-temp.mjs";
import {execFileSync} from 'node:child_process';
import {once} from 'node:events';
import fs from 'node:fs';
import https from 'node:https';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

import {root} from '../places.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const python = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const FILES = 'files.depot.test';  // where both keep the finished models
const GLB = `import sys; sys.path.insert(0, 'tests/backend/helpers'); from glb_fixture import sample_glb; sys.stdout.buffer.write(sample_glb())`;
const CERTIFICATE = `
import datetime, sys
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
key = ec.generate_private_key(ec.SECP256R1())
name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "stand-in")])
now = datetime.datetime.now(datetime.timezone.utc)
cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=2)).sign(key, hashes.SHA256()))
sys.stdout.buffer.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
sys.stdout.buffer.write(cert.public_bytes(serialization.Encoding.PEM))
`;

// The second list of each says the same thing with other words. Who works by what the page shows is not bothered by it.
const WORDS = {
  kiln: [
    {title: 'Kiln Yard', left: 'clay left', drop: 'Drop a picture here or pick one', tell: 'Tell us about the piece', raw: 'Raw', glazed: 'Glazed',
      start: 'Fire it', ask: 'One firing takes 20 clay.', yes: 'Go ahead', no: 'Not now', busy: 'Firing', done: 'Your piece is ready',
      bundle: 'Bundle', enter: 'Come in', mail: 'Mail', secret: 'Pass phrase', code: 'Code from your phone'},
    {title: 'Yard', left: 'spoons left', drop: 'A photo goes in this box', tell: 'What do you wish for', raw: 'Bare', glazed: 'Shiny',
      start: 'Begin', ask: 'This costs 20 spoons.', yes: 'Fine', no: 'Later', busy: 'Working', done: 'Here it is',
      bundle: 'Everything', enter: 'Open the door', mail: 'Address', secret: 'Secret', code: 'Number'},
  ],
  garden: [
    {title: '土の庭', works: '作品', talk: '広場', picture: '画像を選ぶ', tell: '説明', format: '形式', start: '作る', cost: '20 枚',
      left: '残り', busy: '制作中', save: '保存', failed: '失敗', enter: '入る', mail: 'メール', secret: '合言葉', code: '確認番号'},
    {title: '石の庭', works: '一覧', talk: '集まり', picture: '写真', tell: '内容', format: '種類', start: '始める', cost: '20 粒',
      left: '手持ち', busy: '作業中', save: '受け取る', failed: 'だめでした', enter: '進む', mail: '宛先', secret: '秘密', code: '番号'},
  ],
};

/**
 * `hosts` maps a host name to 'kiln' or 'garden'. `pages` adds pages of a test, {'/path': html}, to both of them;
 * null is an address that never answers, {html, seconds} one that takes its time.
 * `seconds` is how long a model takes. Every host name has to lead to `port` (see `rules`), so nothing real is reached.
 */
export async function startStandIns({hosts, pages = {}, seconds = 1.2}) {
  const [key, cert] = String(execFileSync(python, ['-c', CERTIFICATE])).split(/(?=-----BEGIN CERT)/);
  const glb = execFileSync(python, ['-B', '-c', GLB], {cwd: root});
  const {buildSync} = createRequire(import.meta.url)('esbuild');
  /** Every work is a file of its own: one model is the result of one task only. */
  function model(ident) {
    const size = glb.readUInt32LE(12), scene = JSON.parse(glb.subarray(20, 20 + size));
    scene.asset.generator = ident;
    const text = Buffer.from(JSON.stringify(scene).padEnd(Math.ceil(JSON.stringify(scene).length / 4) * 4));
    const head = Buffer.from(glb.subarray(0, 20));
    head.writeUInt32LE(glb.length - size + text.length, 8);
    head.writeUInt32LE(text.length, 12);
    return Buffer.concat([head, text, glb.subarray(20 + size)]);
  }
  const garden = buildSync({entryPoints: [path.join(here, 'garden.jsx')], bundle: true, write: false, platform: 'browser',
    define: {'process.env.NODE_ENV': '"production"'}, logLevel: 'error'}).outputFiles[0].text;
  const works = {kiln: [], garden: [{id: 'old-1', text: '古い壺', ready: 0}, {id: 'old-2', text: '古い皿', ready: 0}]};
  const audit = {words: 0, started: {kiln: [], garden: []}, visited: [], files: 0};

  function answer(req, res, body) {
    const {host} = req.headers;
    const url = new URL(req.url, 'https://' + host);
    const site = hosts[host];
    const send = (type, content, more = {}) => res.writeHead(200, {'content-type': type, 'cache-control': 'no-store', ...more}).end(content);
    const signedIn = /(?:^|;\s*)seat=1/.test(req.headers.cookie ?? '');
    if (host === FILES) {
      audit.files++;
      const name = url.searchParams.get('name');
      if (url.pathname === '/gone') return res.writeHead(404, {'content-type': 'text/html'}).end('gone');
      return send('binary/octet-stream', model(url.pathname.slice(1)), {'content-disposition': name ? `attachment; filename*=UTF-8''${encodeURIComponent(name)}` : 'attachment'});
    }
    if (!site) {
      audit.visited.push(url.href);
      return send('text/html; charset=utf-8', '<title>Elsewhere</title>Another website');
    }
    if (pages[url.pathname] === null) return undefined;
    const page = pages[url.pathname];
    if (page?.seconds) return setTimeout(send, page.seconds * 1000, 'text/html; charset=utf-8', page.html);
    if (page) return send('text/html; charset=utf-8', page);
    if (url.pathname === '/check') return send('text/html; charset=utf-8', '<label><input type=checkbox>?</label>');
    if (url.pathname === '/enter' && req.method === 'POST') {
      return res.writeHead(302, {location: '/', 'set-cookie': 'seat=1; Max-Age=86400; Path=/; Secure; HttpOnly; SameSite=Lax'}).end();
    }
    const words = WORDS[site][audit.words];
    if (!signedIn) {
      return send('text/html; charset=utf-8', `<!doctype html><title>${words.title}</title><h1>${words.title}</h1><form method=post action=/enter>
        <p><label>${words.mail} <input type=email name=mail></label> <p><label>${words.secret} <input type=password name=secret></label>
        <p><label>${words.code} <input name=code autocomplete=one-time-code></label> <p><button>${words.enter}</button></form><iframe src=/check></iframe>`);
    }
    const list = works[site];
    const find = ident => list.find(work => work.id === ident);
    if (url.pathname === '/api/works' && req.method === 'POST') {
      const wish = JSON.parse(body);
      audit.started[site].push(wish);
      list.unshift({id: site + audit.started[site].length, text: wish.text, ready: Date.now() + seconds * 1000});
      return send('application/json', '{}');
    }
    if (url.pathname === '/api/works') {
      return send('application/json', JSON.stringify(list.map(({ready, ...work}) =>
        ({...work, done: Math.min(100, Math.round(100 - (ready - Date.now()) / seconds / 10))}))));
    }
    const [, what, ident, how] = url.pathname.split('/');
    if (what === 'bundle' && find(ident)) {  // says that it is a model, and is not
      return send('model/gltf-binary', 'PK\x03\x04 not a model', {'content-disposition': 'attachment; filename="piece.glb"'});
    }
    if (what === 'works' && how === 'save' && find(ident)) {
      const format = url.searchParams.get('format');
      if (format !== 'glb') return send('text/plain', 'v 0 0 0', {'content-disposition': `attachment; filename="work.${format}"`});
      return res.writeHead(302, {location: `https://${FILES}/${ident}?name=${encodeURIComponent('作品.glb')}`}).end();
    }
    if (url.pathname === '/garden.js') return send('text/javascript; charset=utf-8', garden);
    const own = site === 'kiln' ? fs.readFileSync(path.join(here, 'kiln.html'), 'utf8')
      : `<!doctype html><meta charset=utf-8><title>${words.title}</title><div id=root></div><script src=/garden.js></script>`;
    return send('text/html; charset=utf-8', own.replace('<script', () => `<script>const WORDS = ${JSON.stringify(words)}, FILES = ${JSON.stringify(FILES)};</script><script`));
  }

  const server = https.createServer({key, cert}, (req, res) => {
    const parts = [];
    req.on('data', part => parts.push(part));
    req.on('end', () => {
      try { answer(req, res, Buffer.concat(parts).toString()); }
      catch (error) { res.writeHead(500).end(String(error)); }
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const {port} = server.address();
  return {audit, port, files: FILES,
    /** The file of the work that was started last on a site. */
    lastModel: site => model(works[site][0].id),
    /** What Chromium has to be started with. A proxy of the computer does not know these hosts. */
    switches: {'host-resolver-rules': `MAP * 127.0.0.1:${port}, EXCLUDE 127.0.0.1`, 'ignore-certificate-errors': '', 'no-proxy-server': ''},
    close: () => { server.closeAllConnections(); return new Promise(resolve => server.close(resolve)); }};
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const sites = JSON.parse(fs.readFileSync(path.join(root, 'core_daemon', 'data', 'websites.json'), 'utf8'));
  const kinds = Object.keys(WORDS);
  const hosts = Object.fromEntries(Object.values(sites).map(({url}, index) => [new URL(url).host, kinds[index % kinds.length]]));
  const {switches} = await startStandIns({hosts, seconds: 8});
  const args = Object.entries(switches).map(([name, value]) => value ? `'--${name}=${value}'` : '--' + name);
  console.log(`Standing in for: ${JSON.stringify(hosts)}\nStart the app with a profile of its own:\n  npx electron . ${args.join(' ')} '--user-data-dir=${path.join(os.tmpdir(), 'stand-in-profile')}'`);
}

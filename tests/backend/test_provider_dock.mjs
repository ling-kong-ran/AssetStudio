import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {createRequire} from 'node:module';

const {createProviderDock} = createRequire(import.meta.url)('../../desktop/providerDock.cjs');

class Window extends EventEmitter {
  visible = false;
  gone = false;
  isVisible() { return this.visible; }
  isDestroyed() { return this.gone; }
  show() { this.visible = true; this.emit('show'); }
  hide() { this.visible = false; this.emit('hide'); }
  close() {
    let stopped = false;
    this.emit('close', {preventDefault: () => { stopped = true; }});
    if (!stopped) { this.gone = true; this.emit('closed'); }
  }
}

const windows = new Map(), sent = [], alerts = [];
let working = true;
const dock = createProviderDock({windows, providers: new Map([['tripo', {name: 'Tripo'}]]), busy: () => working,
  send: list => sent.push(list), alert: (...args) => alerts.push(args)});
const window = new Window();
windows.set('tripo', {window, page: {visible: () => window.visible}});
dock.watch('tripo', {window});

dock.note({provider: 'tripo', stage: 'generating', message: 'm', percent: 40});
assert.deepEqual(sent.at(-1), [{provider: 'tripo', name: 'Tripo', visible: false, stage: 'generating', message: 'm', percent: 40}]);
assert.equal(window.visible, false);

dock.note({provider: 'tripo', stage: 'awaiting_auth', message: 'sign in'});
dock.note({provider: 'tripo', stage: 'awaiting_auth', message: 'sign in'});
assert.deepEqual(alerts, [['tripo', 'sign in']], 'the user is told once, and the window stays hidden');
assert.equal(window.visible, false);

window.show();
assert.equal(sent.at(-1)[0].visible, true);
window.emit('minimize');
assert.equal(window.visible, false, 'minimising puts it back into the corner');
window.show();
window.close();
assert.deepEqual([window.gone, window.visible], [false, false], 'closing the window of a running job only hides it');

dock.note({provider: 'tripo', stage: 'succeeded'});
assert.equal(sent.at(-1)[0].stage, null);
windows.get('tripo').checking = true;
assert.deepEqual(dock.list(), [], 'a sign-in check shows no icon');
windows.get('tripo').checking = false;

dock.leave(true);
window.close();
assert.equal(window.gone, true, 'a running job does not hold the app open');
assert.deepEqual(sent.at(-1), []);
console.log('PASS: model websites stay in the corner until the user opens them');

import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);
const {createProviderDock} = require('../../../desktop/providerDock.cjs');
const contract = require('../helpers/fixtures/website_contract.json');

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

const windows = new Map(), sent = [];
let working = true;
const dock = createProviderDock({windows, providers: new Map([['tripo', {name: 'Tripo'}]]), busy: () => working, send: list => sent.push(list)});
const window = new Window();
windows.set('tripo', {window, page: {visible: () => window.visible}});
dock.watch('tripo', {window});

dock.changed();
assert.deepEqual(sent.at(-1), [{provider: 'tripo', name: 'Tripo', visible: false, working: true}]);
assert.deepEqual(Object.keys(sent.at(-1)[0]), Object.keys(contract.windows[0]), 'as the interface expects it');
window.show();
assert.equal(sent.at(-1)[0].visible, true);
window.emit('minimize');
assert.equal(window.visible, false, 'minimising puts it back into the corner');
window.show();
window.close();
assert.deepEqual([window.gone, window.visible], [false, false], 'closing the window of a page a task has only hides it');

working = false;
dock.changed();
assert.equal(sent.at(-1)[0].working, false);
windows.get('tripo').checking = true;
assert.deepEqual(dock.list(), [], 'a sign-in check shows no icon');
windows.get('tripo').checking = false;

working = true;
dock.leave(true);
window.close();
assert.equal(window.gone, true, 'a task does not hold the app open');
assert.deepEqual(sent.at(-1), []);
console.log('PASS: model websites stay in the corner until the user opens them');

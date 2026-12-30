import "../../test-temp.mjs";
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, writeFile, utimes, readFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createTextureEditor} from '../../../desktop/textureEditor.cjs';

const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==', 'base64');

test('external PNG edits wait for a complete save and stay pending until imported', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'studio-texture-'));
  t.after(() => rm(dir, {recursive: true, force: true}));
  const file = join(dir, 'test.png');
  const editor = createTextureEditor({choose: async () => file, open: async path => {
    assert.equal(path, file);
    assert.deepEqual(await readFile(path), png);
    return '';
  }});
  await assert.rejects(editor.start(Buffer.from('not an image')), /INVALID_PNG/);
  const id = await editor.start(png);
  assert.equal(await editor.read(id), null);
  await writeFile(file, png.subarray(0, 40));
  await utimes(file, 1, 1);
  assert.equal(await editor.read(id), null);
  await writeFile(file, png);
  await utimes(file, 2, 2);
  const update = await editor.read(id);
  assert.deepEqual(update.bytes, png);
  assert.deepEqual(await editor.read(id), update);
  editor.accept(id, update.stamp);
  assert.equal(await editor.read(id), null);
  editor.stop(id);
  await utimes(file, 3, 3);
  assert.equal(await editor.read(id), null);
  assert.equal(await editor.read(file), null);
});

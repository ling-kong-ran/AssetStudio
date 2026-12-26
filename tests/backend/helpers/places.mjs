// Where the checkout is, for tests that run with Node (places.py is the same for Python).
import path from 'node:path';
import {fileURLToPath} from 'node:url';

export const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

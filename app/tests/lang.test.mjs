// every text wrapped in t('...') has both translations, and every placeholder survives translation
import test from 'node:test'; import assert from 'node:assert/strict'; import { readFileSync } from 'node:fs';
import { DICT, missing } from '../src/lang.js'; import { OCCASIONS, METHODS } from '../src/core.js'; import { DEMO } from '../src/seed.js';
const src = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8'), used = new Set();
for (const m of src.matchAll(/\bt\(([^()]*?)(?:, \{|\)[^(])/g)) for (const q of m[1].matchAll(/'((?:[^'\\]|\\.)*)'/g)) used.add(JSON.parse('"' + q[1].replace(/"/g, '\\"') + '"'));
test('no text is left in English only', () => { const plain = [...used, ...Object.values(OCCASIONS).flatMap(o => [o.name, o.sub, o.hello]), ...DEMO.map(a => a[5])].filter(s => /[a-z]{2}/i.test(s)); assert.ok(plain.length > 110, String(plain.length)); assert.deepEqual(missing(plain).filter(s => !['unreadable', 'lucky', 'ap-nick', 'DuitNow QR', 'FPX'].includes(s)), []); });
test('placeholders are the same in every language', () => { const ph = s => [...s.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort().join(); for (const [k, v] of Object.entries(DICT)) { assert.equal(v.length, 2, k); for (const x of v) assert.equal(ph(x), ph(k), k); } });

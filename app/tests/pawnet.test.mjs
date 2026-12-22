import test from 'node:test'; import assert from 'node:assert/strict'; import { readFileSync, existsSync } from 'node:fs'; import { loadPawNet } from '../src/pawnet.js';
const P = new URL('.', import.meta.url).pathname, ab = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
test('the browser runtime gives the same answer as PyTorch running the same file', { skip: !existsSync(P + 'fixtures/in.u8') }, async () => {
  const net = await loadPawNet(ab(readFileSync(P + '../public/pawnet.wasm')), ab(readFileSync(P + '../public/pawcut.paw')));
  const X = readFileSync(P + 'fixtures/in.u8'), M = new Float32Array(ab(readFileSync(P + 'fixtures/mask.f32'))), C = new Float32Array(ab(readFileSync(P + 'fixtures/cls.f32')));
  const n = X.length / (256 * 256 * 4), A = 128 * 128; let flip = 0, sum = 0, t = 0, dc = 0;
  for (let k = 0; k < n; k++) {
    const t0 = performance.now(), r = net.run(X.subarray(k * 256 * 256 * 4, (k + 1) * 256 * 256 * 4)); if (k) t += performance.now() - t0;
    for (let i = 0; i < A; i++) { const p = M[k * 2 * A + i]; sum += Math.abs(p - r.mask[i]); if ((p > 0) !== (r.mask[i] > 0)) flip++; }
    dc = Math.max(dc, Math.abs(1 / (1 + Math.exp(-C[2 * k])) - r.pet), Math.abs(1 / (1 + Math.exp(-C[2 * k + 1])) - r.dog));
  }
  console.log(`pixels that change side: ${(100 * flip / n / A).toFixed(3)}%  mean |logit diff|: ${(sum / n / A).toFixed(4)}  max prob diff: ${dc.toFixed(4)}  ${(t / (n - 1)).toFixed(0)} ms per picture`);
  assert.ok(flip / n / A < 0.0005); assert.ok(dc < 0.002);
});

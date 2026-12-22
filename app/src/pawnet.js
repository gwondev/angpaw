// Loads the .paw weights into the PawNet runtime and runs one 256x256 picture.
const MEAN = [0.485 * 255, 0.456 * 255, 0.406 * 255], STD = [0.229 * 255, 0.224 * 255, 0.225 * 255];
export async function loadPawNet(wasm, model) {
  const { instance } = await WebAssembly.instantiate(wasm, {});
  const x = instance.exports, dv = new DataView(model);
  if (dv.getUint32(0, false) !== 0x50415731) throw new Error('Not a PAW1 model file');
  const hl = dv.getUint32(4, true), fl = dv.getUint32(8, true), H = JSON.parse(new TextDecoder().decode(new Uint8Array(model, 16, hl)));
  const f32 = new Float32Array(model.slice(16 + hl, 16 + hl + fl)), i8 = new Int8Array(model, 16 + hl + fl);
  const base = x.alloc(H.floats * 4), scratch = x.alloc(Math.max(...H.w.map(w => w[1] * w[2])) * 5 + 4096), prog = x.alloc(H.prog.length * 48), plain = x.alloc(Math.max(...H.w.filter(w => w[3]).map(w => w[1] * w[2])) * 4);
  if (!base || !scratch || !prog || !plain) throw new Error('Not enough memory for the picture model');
  const F = () => new Float32Array(x.memory.buffer);
  for (const [off, rows, cols, pw, so, qo] of H.w) {
    const n = rows * cols, q = scratch, s = (scratch + n + 63) & ~63, tmp = s + ((rows * 4 + 63) & ~63);
    new Int8Array(x.memory.buffer).set(i8.subarray(qo, qo + n), q); F().set(f32.subarray(so, so + rows), s / 4);
    if (pw) { x.unpack(q, s, plain, rows, cols); x.packpw(plain, base + off * 4, rows, cols); }
    else x.unpack(q, s, base + off * 4, rows, cols);
  }
  for (const [off, n, so] of H.b) F().set(f32.subarray(so, so + n), base / 4 + off);
  new Int32Array(x.memory.buffer).set(H.prog.flat(), prog / 4);
  const N = H.size, half = N / 2;
  return {
    size: N,
    run(rgba) {
      const f = F(), o = base / 4 + H.input, A = N * N;
      for (let i = 0, j = 0; i < A; i++, j += 4) { f[o + i] = (rgba[j] - MEAN[0]) / STD[0]; f[o + A + i] = (rgba[j + 1] - MEAN[1]) / STD[1]; f[o + 2 * A + i] = (rgba[j + 2] - MEAN[2]) / STD[2]; }
      x.run(base, prog, H.prog.length);
      const g = F(), m = base / 4 + H.mask, c = base / 4 + H.cls, sg = v => 1 / (1 + Math.exp(-v));
      return { w: half, h: half, mask: g.slice(m, m + half * half), head: g.slice(m + half * half, m + 2 * half * half), pet: sg(g[c]), dog: sg(g[c + 1]), cut: H.dogCut ?? 0.3 };
    },
  };
}

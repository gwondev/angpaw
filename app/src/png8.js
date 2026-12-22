// Safari cannot save WebP from a canvas and falls back to a full-colour PNG four to eight times larger.
// This writes a small palette PNG instead: 240 colours chosen from the picture, plus 16 steps of see-through white for the sticker's edge.
const table = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
const crc = b => { let c = ~0; for (const x of b) c = table[(c ^ x) & 255] ^ (c >>> 8); return ~c >>> 0; };
const chunk = (type, body) => { const o = new Uint8Array(12 + body.length), v = new DataView(o.buffer); v.setUint32(0, body.length); for (let i = 0; i < 4; i++) o[4 + i] = type.charCodeAt(i); o.set(body, 8); v.setUint32(8 + body.length, crc(o.subarray(4, 8 + body.length))); return o; };
const deflate = async raw => new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());

function palette(D, size) { // median cut on a 5-6-5 bit histogram of the solid pixels
  const n = new Uint32Array(65536), S = [0, 1, 2].map(() => new Float64Array(65536)), key = i => ((D[i] >> 3) << 11) | ((D[i + 1] >> 2) << 5) | (D[i + 2] >> 3);
  for (let i = 0; i < D.length; i += 4) if (D[i + 3] > 249) { const k = key(i); n[k]++; for (let c = 0; c < 3; c++) S[c][k] += D[i + c]; }
  const bins = []; for (let k = 0; k < 65536; k++) if (n[k]) bins.push({ k, n: n[k], v: [S[0][k] / n[k], S[1][k] / n[k], S[2][k] / n[k]] });
  const make = b => { const t = b.reduce((s, x) => s + x.n, 0), m = [0, 1, 2].map(c => b.reduce((s, x) => s + x.n * x.v[c], 0) / t), e = [0, 1, 2].map(c => b.reduce((s, x) => s + x.n * (x.v[c] - m[c]) ** 2, 0)), ax = e.indexOf(Math.max(...e)); return { b, m, ax, err: b.length > 1 ? e[ax] : 0 }; };
  const box = bins.length ? [make(bins)] : [];
  while (box.length < size) { let w = -1, top = 0; box.forEach((x, i) => { if (x.err > top) { top = x.err; w = i; } }); if (w < 0) break; const { b, ax, m } = box[w], l = b.filter(x => x.v[ax] <= m[ax]), r = b.filter(x => x.v[ax] > m[ax]); if (!l.length || !r.length) { box[w].err = 0; continue; } box.splice(w, 1, make(l), make(r)); }
  return box.map(x => x.m);
}
export async function png8(canvas) {
  const w = canvas.width, h = canvas.height, D = canvas.getContext('2d').getImageData(0, 0, w, h).data, P = palette(D, 240), near = new Int16Array(65536).fill(-1), raw = new Uint8Array((w + 1) * h);
  const find = (r, g, b) => { const k = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3); if (near[k] < 0) { let best = 0, d = 1e9; for (let i = 0; i < P.length; i++) { const x = P[i][0] - r, y = P[i][1] - g, z = P[i][2] - b, q = 2 * x * x + 4 * y * y + 3 * z * z; if (q < d) { d = q; best = i; } } near[k] = best; } return near[k]; };
  const lim = v => (v < 0 ? 0 : v > 255 ? 255 : v | 0); let E = new Float32Array((w + 2) * 3), F = new Float32Array((w + 2) * 3);
  for (let y = 0; y < h; y++) { raw[y * (w + 1)] = 0; for (let x = 0; x < w; x++) { const i = 4 * (y * w + x), a = D[i + 3], o = y * (w + 1) + x + 1; if (a <= 249) { raw[o] = Math.round(a / 17); continue; }
    const j = 3 * (x + 1), r = lim(D[i] + E[j]), g = lim(D[i + 1] + E[j + 1]), b = lim(D[i + 2] + E[j + 2]), p = find(r, g, b); raw[o] = 16 + p; // a little error diffusion hides the banding without spoiling the compression
    for (let c = 0; c < 3; c++) { const e = ([r, g, b][c] - P[p][c]) * 0.55; E[j + 3 + c] += (e * 7) / 16; F[j - 3 + c] += (e * 3) / 16; F[j + c] += (e * 5) / 16; F[j + 3 + c] += e / 16; } } [E, F] = [F, E]; F.fill(0); }
  const plte = new Uint8Array(3 * (16 + P.length)).fill(255); P.forEach((c, i) => c.forEach((v, k) => { plte[48 + 3 * i + k] = Math.round(v); })); const head = new Uint8Array(13), v = new DataView(head.buffer); v.setUint32(0, w); v.setUint32(4, h); head.set([8, 3, 0, 0, 0], 8);
  const parts = [Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', head), chunk('PLTE', plte), chunk('tRNS', Uint8Array.from({ length: 16 }, (_, i) => i * 17)), chunk('IDAT', await deflate(raw)), chunk('IEND', new Uint8Array())];
  let s = ''; for (const p of parts) for (let i = 0; i < p.length; i += 8192) s += String.fromCharCode(...p.subarray(i, i + 8192)); return 'data:image/png;base64,' + btoa(s);
}

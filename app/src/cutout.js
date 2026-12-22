// Photo in, sticker out. Everything happens on the visitor's device: the photo itself is never uploaded, only the finished sticker is.
import { loadPawNet } from './pawnet.js'; import { png8 } from './png8.js';
let net;
const bytes = async u => { const r = await fetch(u); if (!r.ok) throw new Error('model'); return r.arrayBuffer(); };
const un = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
export const getNet = (urls = globalThis.__PAW__ || { wasm: 'pawnet.wasm', model: 'pawcut.paw' }) => (net ||= (globalThis.__PAWB__ ? Promise.resolve(globalThis.__PAWB__.map(un)) : Promise.all([bytes(urls.wasm), bytes(urls.model)])).then(([w, m]) => loadPawNet(w, m)).catch(e => { net = null; throw e; }));
const canvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
const sig = v => 1 / (1 + Math.exp(-v));

function box(src, w, h, r) { // mean filter, two passes, O(1) per pixel
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { let s = 0, n = 0; const k = y * w; for (let x = 0; x < r && x < w; x++) { s += src[k + x]; n++; } for (let x = 0; x < w; x++) { if (x + r < w) { s += src[k + x + r]; n++; } if (x - r - 1 >= 0) { s -= src[k + x - r - 1]; n--; } t[k + x] = s / n; } }
  for (let x = 0; x < w; x++) { let s = 0, n = 0; for (let y = 0; y < r && y < h; y++) { s += t[y * w + x]; n++; } for (let y = 0; y < h; y++) { if (y + r < h) { s += t[(y + r) * w + x]; n++; } if (y - r - 1 >= 0) { s -= t[(y - r - 1) * w + x]; n--; } o[y * w + x] = s / n; } }
  return o;
}
function guided(p, I, w, h, r, eps) { // snaps the soft mask to edges in the photo
  const mul = (a, b) => { const o = new Float32Array(a.length); for (let i = 0; i < o.length; i++) o[i] = a[i] * b[i]; return o; };
  const mI = box(I, w, h, r), mp = box(p, w, h, r), cI = box(mul(I, I), w, h, r), cp = box(mul(I, p), w, h, r), a = new Float32Array(w * h), b = new Float32Array(w * h);
  for (let i = 0; i < a.length; i++) { a[i] = (cp[i] - mI[i] * mp[i]) / (cI[i] - mI[i] * mI[i] + eps); b[i] = mp[i] - a[i] * mI[i]; }
  const A = box(a, w, h, r), B = box(b, w, h, r), o = new Float32Array(w * h); for (let i = 0; i < o.length; i++) o[i] = A[i] * I[i] + B[i]; return o;
}
export function mainBlob(m, w, h, keep = 0.3) { // keep the largest region and any other that is nearly as large
  const id = new Int32Array(w * h), size = [0], q = new Int32Array(w * h);
  for (let s = 0; s < id.length; s++) if (m[s] > 0 && !id[s]) { const c = size.length; let a = 0, b = 0; q[b++] = s; id[s] = c; while (a < b) { const i = q[a++], x = i % w; for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (j >= 0 && j < id.length && m[j] > 0 && !id[j]) { id[j] = c; q[b++] = j; } } size.push(b); }
  const top = Math.max(...size); return { on: i => id[i] > 0 && size[id[i]] >= keep * top, top };
}
const MAX = 155000;   // characters; the server refuses anything over 160,000
async function open(file) { // an <img> turns phone photos the right way up in every browser; the bitmap call is the fallback
  const u = URL.createObjectURL(file); try { const im = new Image(); im.src = u; await im.decode(); if (im.naturalWidth) return im; } catch {} finally { setTimeout(() => URL.revokeObjectURL(u), 3e4); }
  try { return await createImageBitmap(file); } catch { throw new Error('unreadable'); }
}
async function save(c) { // WebP where the browser can write it, a small palette PNG where it cannot (Safari), and a smaller picture if all else fails
  for (const q of [0.86, 0.6]) { const u = c.toDataURL('image/webp', q); if (!u.startsWith('data:image/webp')) break; if (u.length <= MAX) return u; }
  for (let k = 1; k > 0.3; k *= 0.82) { const s = canvas(Math.round(c.width * k), Math.round(c.height * k)), x = s.getContext('2d', { willReadFrequently: true }); x.imageSmoothingQuality = 'high'; x.drawImage(c, 0, 0, s.width, s.height); const u = await png8(s).catch(() => s.toDataURL('image/png')); if (u.length <= MAX) return u; }
  throw new Error('unreadable');
}
// `dog` is the strict answer for Raya packets (at most 1 dog in 200 taken for a cat); `kind` is the best guess.
export async function cutOut(source) {
  const N = await getNet(), t0 = performance.now(), bmp = source instanceof Blob ? await open(source) : source;
  const W0 = bmp.width || bmp.naturalWidth, H0 = bmp.height || bmp.naturalHeight, sc = Math.min(1, 560 / Math.max(W0, H0)), w = Math.max(8, Math.round(W0 * sc)), h = Math.max(8, Math.round(H0 * sc));
  const pic = canvas(w, h), px = pic.getContext('2d', { willReadFrequently: true }); px.drawImage(bmp, 0, 0, w, h);
  const S = N.size, k = S / Math.max(w, h), ox = (S - w * k) / 2, oy = (S - h * k) / 2, sm = canvas(S, S), sx = sm.getContext('2d', { willReadFrequently: true }); sx.fillStyle = '#000'; sx.fillRect(0, 0, S, S); sx.imageSmoothingQuality = 'high'; sx.drawImage(pic, ox, oy, w * k, h * k);
  const r = N.run(sx.getImageData(0, 0, S, S).data), M = r.w, blob = mainBlob(r.mask, M, M);
  if (r.pet < 0.5 || blob.top < 60) return { ok: false, pet: r.pet };
  const lo = new Float32Array(M * M); for (let i = 0; i < lo.length; i++) lo[i] = blob.on(i) || r.mask[i] <= 0 ? r.mask[i] : -6;
  const at = (g, X, Y) => { X = Math.max(0, Math.min(M - 1.001, X)); Y = Math.max(0, Math.min(M - 1.001, Y)); const x = X | 0, y = Y | 0, a = X - x, b = Y - y; return (g[y * M + x] * (1 - a) + g[y * M + x + 1] * a) * (1 - b) + (g[(y + 1) * M + x] * (1 - a) + g[(y + 1) * M + x + 1] * a) * b; };
  const rgb = px.getImageData(0, 0, w, h), D = rgb.data, p = new Float32Array(w * h), I = new Float32Array(w * h), q = (M / S) * k;
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) { p[i] = sig(1.4 * at(lo, (x + 0.5) * q + (ox * M) / S - 0.5, (y + 0.5) * q + (oy * M) / S - 0.5)); I[i] = (0.299 * D[4 * i] + 0.587 * D[4 * i + 1] + 0.114 * D[4 * i + 2]) / 255; }
  const g = guided(p, I, w, h, Math.max(2, Math.round(Math.max(w, h) / 90)), 0.0012); let x0 = w, y0 = h, x1 = 0, y1 = 0, solid = 0;
  for (let i = 0; i < g.length; i++) { const v = 0.65 * g[i] + 0.35 * p[i], a = Math.max(0, Math.min(1, (v - 0.38) / 0.3)); D[4 * i + 3] = Math.round(255 * a); if (a > 0.5) { solid++; const x = i % w, y = (i / w) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } }
  px.putImageData(rgb, 0, 0);
  // head box: extent of the head region inside the photo
  const hb = mainBlob(r.head, M, M, 0.6); let hx0 = 1e9, hy0 = 1e9, hx1 = -1, hy1 = -1; if (hb.top > 20) for (let i = 0; i < r.head.length; i++) if (hb.on(i)) { const x = i % M, y = (i / M) | 0; hx0 = Math.min(hx0, x); hx1 = Math.max(hx1, x + 1); hy0 = Math.min(hy0, y); hy1 = Math.max(hy1, y + 1); }
  const un = (v, o) => (v * (S / M) - o) / k, found = hx1 > 0, H = found ? { x: un(hx0, ox), y: un(hy0, oy), w: (un(hx1, ox) - un(hx0, ox)), h: (un(hy1, oy) - un(hy0, oy)) } : { x: x0 + (x1 - x0) * 0.25, y: y0, w: (x1 - x0) * 0.5, h: (y1 - y0) * 0.4 };
  // white sticker edge
  const e = Math.max(3, Math.round(Math.max(x1 - x0, y1 - y0) / 55)), cw = x1 - x0 + 1 + 2 * e, ch = y1 - y0 + 1 + 2 * e, out = canvas(cw, ch), c = out.getContext('2d'), sil = canvas(w, h), sc2 = sil.getContext('2d'); sc2.drawImage(pic, 0, 0); sc2.globalCompositeOperation = 'source-in'; sc2.fillStyle = '#fff'; sc2.fillRect(0, 0, w, h);
  for (let a = 0; a < 20; a++) c.drawImage(sil, e - x0 + e * Math.cos((a / 20) * 6.2832), e - y0 + e * Math.sin((a / 20) * 6.2832)); c.drawImage(pic, e - x0, e - y0);
  const f = Math.min(1, 420 / Math.max(cw, ch)), fin = canvas(Math.round(cw * f), Math.round(ch * f)), fc = fin.getContext('2d'); fc.imageSmoothingQuality = 'high'; fc.drawImage(out, 0, 0, fin.width, fin.height);
  const url = await save(fin);
  // fur colour just under the chin, for the two paws on the rim
  const X = Math.max(0, Math.min(w - 1, Math.round(H.x + H.w / 2))), Y = Math.max(0, Math.min(h - 1, Math.round(H.y + H.h * 0.95))); let R = 0, G = 0, B = 0, n = 0; for (let y = Math.max(0, Y - 14); y < Math.min(h, Y + 14); y += 2) for (let x = Math.max(0, X - 22); x < Math.min(w, X + 22); x += 2) { const i = 4 * (y * w + x); if (D[i + 3] > 200) { R += D[i]; G += D[i + 1]; B += D[i + 2]; n++; } }
  return { ok: true, url, w: fin.width, h: fin.height, head: { x: ((H.x - x0 + e) * f) / fin.width, y: ((H.y - y0 + e) * f) / fin.height, w: (H.w * f) / fin.width, h: (H.h * f) / fin.height }, found, dog: r.dog > r.cut, kind: r.dog > 0.5 ? 'dog' : 'cat', dogP: r.dog, pet: r.pet, fur: n ? [R / n, G / n, B / n].map(Math.round) : [230, 200, 160], ms: Math.round(performance.now() - t0), at: [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h], fills: solid / (w * h) };
}

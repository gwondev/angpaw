// Talks to the server when there is one. Without a server the same service runs inside this browser (static hosting, previews).
import { MemStore } from './store.js'; import { api } from './api.js'; import { seedDemo } from './seed.js';
let local = null, mode = null; const KEY = 'angpaw-demo-3';
const demo = async () => globalThis.__DEMO__ || fetch('demo.json').then(r => r.json()).catch(() => ({}));
const nap = ms => new Promise(f => setTimeout(f, ms)), safe = (m, p) => m === 'GET' || /\/(open|choose)$/.test(p);   // these can be asked twice without doing anything twice
async function boot() { let saved = null; try { saved = JSON.parse(localStorage.getItem(KEY)); } catch {} const S = new MemStore(saved || undefined); await seedDemo(S, await demo()); let t; S.onchange = () => { clearTimeout(t); t = setTimeout(() => { try { localStorage.setItem(KEY, JSON.stringify(S.dump())); } catch {} }, 250); }; return S; }
export async function ready() { if (mode) return mode; if (!globalThis.__LOCAL__) for (let i = 0; i < 4; i++) { try { const r = await fetch('api/animals'), json = (r.headers.get('content-type') || '').includes('json'); if (r.ok && json) return (mode = 'server'); if (!json) break; } catch {} await nap(400 * (i + 1)); } local = await boot(); return (mode = 'browser'); }
export async function call(method, path, body, ctx) {
  await ready(); let r;
  if (mode === 'browser') { r = await api(local, method, path, body, { trustMs: true, demo: true, sample: () => fetch('mochi.json').then(q => q.json()), ...ctx }); await new Promise(f => setTimeout(f, 60)); }
  else { let q; for (let i = 0; i < (safe(method, path) ? 3 : 1); i++) { q = null; if (i) await nap(500 * i); try { q = await fetch('api' + path, { method, headers: { 'content-type': 'application/json' }, body: method === 'GET' ? undefined : JSON.stringify(body || {}) }); if (q.status < 500) break; } catch {} } if (!q) throw new Error('No connection. Check your internet and try again.'); r = { status: q.status, body: await q.json().catch(() => ({ error: 'The server sent something we could not read. Please try again.' })) }; }
  if (r.status !== 200) throw new Error(r.body.error || 'That did not work. Please try again.'); return r.body;
}
export const isLocal = () => mode === 'browser';
export function reset() { try { localStorage.removeItem(KEY); } catch {} location.reload(); }
let mem = {}; export const keep = { get: k => { try { return JSON.parse(localStorage.getItem('ap-' + k)) ?? mem[k]; } catch { return mem[k]; } }, set: (k, v) => { mem[k] = v; try { localStorage.setItem('ap-' + k, JSON.stringify(v)); } catch {} } };
export function device() { let d = keep.get('device'); if (!d) { d = [...crypto.getRandomValues(new Uint8Array(12))].map(x => x.toString(16).padStart(2, '0')).join(''); keep.set('device', d); } return d; }

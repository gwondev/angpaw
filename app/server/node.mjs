// Small self-hosted server: static files + the API on SQLite. For Docker or any machine with Node 22.
import { createServer } from 'node:http'; import { readFile } from 'node:fs/promises'; import { extname, join, normalize } from 'node:path'; import { DatabaseSync } from 'node:sqlite';
import { SqlStore } from '../src/store.js'; import { api, housekeeping } from '../src/api.js'; import { seedDemo } from '../src/seed.js';
export function d1(db) { // the slice of Cloudflare's D1 interface that SqlStore uses, on node:sqlite
  const prep = sql => ({ bind: (...a) => { const st = () => db.prepare(sql); return { first: async () => st().get(...a) ?? null, all: async () => ({ results: st().all(...a) }), run: async () => ({ meta: { changes: Number(st().run(...a).changes) } }), _run: () => st().run(...a) }; } });
  return { prepare: prep, batch: async list => { db.exec('BEGIN IMMEDIATE'); try { for (const s of list) s._run(); db.exec('COMMIT'); } catch (e) { db.exec('ROLLBACK'); throw e; } } };
}
export async function open(file = ':memory:', seed = {}) { const db = new DatabaseSync(file); db.exec('PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL'); const S = new SqlStore(d1(db)); await S.init(); await seedDemo(S, seed); return S; }
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.paw': 'application/octet-stream', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.png': 'image/png', '.svg': 'image/svg+xml', '.json': 'application/json', '.woff2': 'font/woff2' };
export const HEADERS = { 'x-content-type-options': 'nosniff', 'referrer-policy': 'strict-origin-when-cross-origin' };
export function serve(S, root, port = 8787) {
  return createServer(async (req, res) => {
    const u = new URL(req.url, 'http://x');
    try {
      if (u.pathname.startsWith('/api/')) {
        let raw = ''; for await (const c of req) { raw += c; if (raw.length > 400000) { res.writeHead(413).end('{"error":"Too large."}'); return; } }
        let body = {}; try { body = raw ? JSON.parse(raw) : {}; } catch { res.writeHead(400, { 'content-type': 'application/json' }).end('{"error":"That request was not readable."}'); return; }
        const r = await api(S, req.method, u.pathname.slice(4), body, { ip: String(req.headers['cf-connecting-ip'] || req.socket.remoteAddress), demo: process.env.DEMO !== '0', sample: () => readFile(join(root, 'mochi.json')).then(JSON.parse) }); res.writeHead(r.status, { 'content-type': 'application/json', 'cache-control': 'no-store', ...HEADERS }).end(JSON.stringify(r.body)); return;
      }
      let f = normalize(join(root, decodeURIComponent(u.pathname))); if (!f.startsWith(root)) { res.writeHead(404).end(); return; } if (f.endsWith('/')) f += 'index.html';
      const data = await readFile(f).catch(() => readFile(join(root, 'index.html'))); res.writeHead(200, { 'content-type': TYPES[extname(f)] || TYPES['.html'], 'cache-control': /\.(wasm|paw|woff2|jpg)$/.test(f) ? 'public, max-age=604800' : 'no-cache', ...HEADERS }).end(data);
    } catch (e) { console.error(e); res.writeHead(500, { 'content-type': 'application/json' }).end('{"error":"Something broke on our side. Your packet is safe; please try again."}'); }
  }).listen(port);
}
if (import.meta.url === `file://${process.argv[1]}`) {
  const root = new URL('../dist/', import.meta.url).pathname, seed = await readFile(new URL('../public/demo.json', import.meta.url)).then(JSON.parse).catch(() => ({}));
  const S = await open(process.env.DB || './angpaw.db', seed), tidy = () => housekeeping(S, Date.now(), 200, process.env.DEMO !== '0').catch(e => console.error('housekeeping', e)); await tidy(); setInterval(tidy, 3e5);
  serve(S, root, +(process.env.PORT || 8787)); console.log('AngPaw on http://localhost:' + (process.env.PORT || 8787));
}

// Cloudflare Worker entry: static files come from the asset binding, the API runs on D1. One deploy, no servers to look after.
import { SqlStore } from '../src/store.js'; import { api, housekeeping } from '../src/api.js'; import { seedDemo } from '../src/seed.js';
const BOOK = '_2'; // a new name starts a clean book; the tables of the old one stay where they are
let ready, swept = 0; // where there is no timer (Cloudflare Pages), visits do the two-minute housekeeping instead
export default {
  async fetch(req, env, ctx) {
    const u = new URL(req.url); if (!u.pathname.startsWith('/api/')) return env.ASSETS.fetch(req);
    const S = new SqlStore(env.DB, BOOK), J = (o, s = 200) => new Response(JSON.stringify(o), { status: s, headers: { 'content-type': 'application/json', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' } });
    try {
      ready ||= (async () => { await S.init(); const demo = await env.ASSETS.fetch(new Request(new URL('/demo.json', u))).then(r => r.json()).catch(() => ({})); await seedDemo(S, demo); })().catch(e => { ready = null; throw e; }); await ready;
      if (Date.now() - swept > 12e4) { swept = Date.now(); ctx.waitUntil(housekeeping(S, Date.now(), 3, env.DEMO !== '0').catch(console.error)); }
      if (+(req.headers.get('content-length') || 0) > 400000) return J({ error: 'Too large.' }, 413);
      if (env.LIMIT) { const { success } = await env.LIMIT.limit({ key: req.headers.get('cf-connecting-ip') || 'x' }); if (!success) return J({ error: 'Too many requests. Wait a minute and try again.' }, 429); }
      const body = req.method === 'GET' ? {} : await req.json().catch(() => null); if (!body) return J({ error: 'That request was not readable.' }, 400);
      const r = await api(S, req.method, u.pathname.slice(4), body, { ip: req.headers.get('cf-connecting-ip') || 'x', demo: env.DEMO !== '0', sample: () => env.ASSETS.fetch(new Request(new URL('/mochi.json', u))).then(r => r.json()) }); return J(r.body, r.status);
    } catch (e) { console.error(e); return J({ error: 'Something broke on our side. Your packet is safe; please try again.' }, 500); }
  },
  // every two minutes: closed packets are emptied for the animals with the greatest need, and drops are checked for steering
  async scheduled(_, env) { await housekeeping(new SqlStore(env.DB, BOOK), Date.now(), 3, env.DEMO !== '0'); },
};

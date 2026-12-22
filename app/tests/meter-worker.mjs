import W from '../server/worker.mjs';
const M = { calls: 0, statements: 0, rowsRead: 0, rowsWritten: 0 }; const add = m => { M.statements++; M.rowsRead += m?.rows_read || 0; M.rowsWritten += m?.rows_written || 0; };
const wrapSt = st => ({ _s: st, bind: (...a) => wrapSt(st.bind(...a)), all: async () => { M.calls++; const r = await st.all(); add(r.meta); return r; }, run: async () => { M.calls++; const r = await st.run(); add(r.meta); return r; }, first: async () => { M.calls++; const r = await st.all(); add(r.meta); return r.results[0] ?? null; } });
const wrapEnv = env => ({ ...env, DB: { prepare: s => wrapSt(env.DB.prepare(s)), batch: async l => { M.calls++; const r = await env.DB.batch(l.map(x => x._s)); r.forEach(x => add(x.meta)); return r; } } });
export default { async fetch(req, env, ctx) { const u = new URL(req.url); if (u.pathname === '/api/_meter') { const o = { ...M }; for (const k in M) M[k] = 0; return Response.json(o); }
  if (u.pathname === '/api/_age') { await env.DB.prepare("UPDATE docs SET d = json_set(d, '$.ends', 1000) WHERE t = 'packet'").run(); await env.DB.prepare("UPDATE docs SET id = '0000000001000:' || substr(id, instr(id, ':') + 1) WHERE t = 'due'").run(); return Response.json({}); }
  if (u.pathname === '/api/_cron') { await W.scheduled({}, wrapEnv(env)); return Response.json({}); }
  return W.fetch(req, wrapEnv(env), ctx); } };

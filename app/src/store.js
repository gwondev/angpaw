// Two interchangeable stores with the same behaviour: in memory (browser, tests) and SQL (Cloudflare D1 or SQLite).
// Documents use compare-and-swap; money uses an append-only ledger with idempotency keys and running balances.
export class MemStore {
  constructor(saved) { this.docs = new Map(saved?.docs || []); this.led = saved?.led || []; this.keys = new Set(this.led.map(r => r.key)); this.bal = new Map(saved?.bal || []); this.onchange = null; }
  dump() { return { docs: [...this.docs], led: this.led, bal: [...this.bal] }; }
  async get(t, id) { const r = this.docs.get(t + '/' + id); return r ? structuredClone(r) : null; }
  async put(t, id, d, v = null, a = null) {
    const k = t + '/' + id, cur = this.docs.get(k); if (v === null ? cur : !cur || cur.v !== v) return false;
    this.docs.set(k, { v: (v ?? 0) + 1, d: structuredClone(d), a }); this.onchange?.(); return true;
  }
  async bump(id) { const k = 'n/' + id, v = (this.docs.get(k)?.v || 0) + 1; this.docs.set(k, { v, d: {}, a: null }); return v; }
  async list(t, a) { const out = []; for (const [k, r] of this.docs) if (k.startsWith(t + '/') && (a === undefined || r.a === a)) out.push({ id: k.slice(t.length + 1), ...structuredClone(r) }); return out; }
  async move(rows) { if (rows.some(r => this.keys.has(r.key))) return false; for (const r of rows) { this.keys.add(r.key); this.led.push({ n: this.led.length + 1, at: Date.now(), ...r }); this.bal.set(r.from, (this.bal.get(r.from) || 0) - r.sen); this.bal.set(r.to, (this.bal.get(r.to) || 0) + r.sen); } this.onchange?.(); return true; }
  // documents and money together, or neither: used to empty a closed packet in one step
  async settle(docs, rows) { if (rows.some(r => this.keys.has(r.key))) return false; for (const x of docs) { const k = x.t + '/' + x.id; this.docs.set(k, { v: (this.docs.get(k)?.v || 0) + 1, d: structuredClone(x.d), a: x.a ?? null }); } return rows.length ? this.move(rows) : (this.onchange?.(), true); }
  async paid(keys) { return new Set(keys.filter(k => this.keys.has(k))); }
  async before(t, id, limit) { return (await this.list(t)).filter(r => r.id < id).sort((x, y) => (x.id < y.id ? -1 : 1)).slice(0, limit); }
  async del(t, id) { this.docs.delete(t + '/' + id); this.onchange?.(); }
  async balances(prefix) { return Object.fromEntries([...this.bal].filter(([k]) => k.startsWith(prefix))); }
  async ledger({ acct, limit = 50 } = {}) { return this.led.filter(r => !acct || r.from === acct || r.to === acct).slice(-limit).reverse(); }
}
// `book` names a set of tables, so a site can start a clean book and leave the old one untouched
const schema = b => [
  `CREATE TABLE IF NOT EXISTS docs${b} (t TEXT NOT NULL, id TEXT NOT NULL, v INTEGER NOT NULL, a TEXT, d TEXT NOT NULL, PRIMARY KEY (t, id))`,
  `CREATE INDEX IF NOT EXISTS docs${b}_a ON docs${b} (t, a)`,
  `CREATE TABLE IF NOT EXISTS ledger${b} (n INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL UNIQUE, at INTEGER NOT NULL, src TEXT NOT NULL, dst TEXT NOT NULL, sen INTEGER NOT NULL CHECK (sen > 0), memo TEXT)`,
  `CREATE INDEX IF NOT EXISTS led${b}_src ON ledger${b} (src)`, `CREATE INDEX IF NOT EXISTS led${b}_dst ON ledger${b} (dst)`,
  `CREATE TABLE IF NOT EXISTS bal${b} (acct TEXT PRIMARY KEY, sen INTEGER NOT NULL)`,
];
// `db` follows the D1 shape: prepare(sql).bind(...).first() / .all() / .run() and batch([...]) as one transaction
export class SqlStore {
  constructor(db, book = '') { this.db = db; this.b = book; }
  async init() { await this.db.batch(schema(this.b).map(s => this.db.prepare(s).bind())); }
  async get(t, id) { const r = await this.db.prepare(`SELECT v, a, d FROM docs${this.b} WHERE t = ? AND id = ?`).bind(t, id).first(); return r ? { v: r.v, a: r.a, d: JSON.parse(r.d) } : null; }
  async put(t, id, d, v = null, a = null) {
    const r = v === null ? await this.db.prepare(`INSERT OR IGNORE INTO docs${this.b} (t, id, v, a, d) VALUES (?, ?, 1, ?, ?)`).bind(t, id, a, JSON.stringify(d)).run()
      : await this.db.prepare(`UPDATE docs${this.b} SET d = ?, a = ?, v = v + 1 WHERE t = ? AND id = ? AND v = ?`).bind(JSON.stringify(d), a, t, id, v).run();
    return r.meta.changes === 1;
  }
  // counts up in one statement, so any number of phones can do it at once
  async bump(id) { return (await this.db.prepare(`INSERT INTO docs${this.b} (t, id, v, a, d) VALUES ('n', ?, 1, NULL, '{}') ON CONFLICT (t, id) DO UPDATE SET v = v + 1 RETURNING v`).bind(id).first()).v; }
  async list(t, a) { const q = a === undefined ? this.db.prepare(`SELECT id, v, a, d FROM docs${this.b} WHERE t = ?`).bind(t) : this.db.prepare(`SELECT id, v, a, d FROM docs${this.b} WHERE t = ? AND a = ?`).bind(t, a); return (await q.all()).results.map(r => ({ id: r.id, v: r.v, a: r.a, d: JSON.parse(r.d) })); }
  // two statements however many rows there are, sent as one transaction
  _money(rows) {
    const J = JSON.stringify(rows.map(r => [r.key, Date.now(), r.from, r.to, r.sen, r.memo || null])), at = n => `json_extract(value, '$[${n}]')`;
    return [this.db.prepare(`INSERT INTO ledger${this.b} (key, at, src, dst, sen, memo) SELECT ${[0, 1, 2, 3, 4, 5].map(at).join(', ')} FROM json_each(?)`).bind(J),
      this.db.prepare(`INSERT INTO bal${this.b} (acct, sen) SELECT acct, SUM(x) FROM (SELECT ${at(2)} AS acct, -${at(4)} AS x FROM json_each(?1) UNION ALL SELECT ${at(3)}, ${at(4)} FROM json_each(?1)) WHERE true GROUP BY acct ON CONFLICT (acct) DO UPDATE SET sen = sen + excluded.sen`).bind(J)];
  }
  async _all(b) { try { await this.db.batch(b); return true; } catch (e) { if (/unique/i.test(String(e?.message))) return false; throw e; } }
  async move(rows) { return this._all(this._money(rows)); }
  async settle(docs, rows) { const J = JSON.stringify(docs.map(x => [x.t, x.id, x.a ?? null, JSON.stringify(x.d)])); return this._all([this.db.prepare(`INSERT INTO docs${this.b} (t, id, v, a, d) SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]'), 1, json_extract(value, '$[2]'), json_extract(value, '$[3]') FROM json_each(?) WHERE true ON CONFLICT (t, id) DO UPDATE SET d = excluded.d, v = v + 1`).bind(J), ...(rows.length ? this._money(rows) : [])]); }
  async paid(keys) { return new Set((await this.db.prepare(`SELECT key FROM ledger${this.b} WHERE key IN (SELECT value FROM json_each(?))`).bind(JSON.stringify(keys)).all()).results.map(r => r.key)); }
  async before(t, id, limit) { return (await this.db.prepare(`SELECT id, v, a, d FROM docs${this.b} WHERE t = ? AND id < ? ORDER BY id LIMIT ?`).bind(t, id, limit).all()).results.map(r => ({ id: r.id, v: r.v, a: r.a, d: JSON.parse(r.d) })); }
  async del(t, id) { await this.db.prepare(`DELETE FROM docs${this.b} WHERE t = ? AND id = ?`).bind(t, id).run(); }
  async balances(prefix) { return Object.fromEntries((await this.db.prepare(`SELECT acct, sen FROM bal${this.b} WHERE acct >= ? AND acct < ?`).bind(prefix, prefix + '\uffff').all()).results.map(r => [r.acct, r.sen])); }
  async ledger({ acct, limit = 50 } = {}) { const q = acct ? this.db.prepare(`SELECT * FROM ledger${this.b} WHERE src = ?1 OR dst = ?1 ORDER BY n DESC LIMIT ?2`).bind(acct, limit) : this.db.prepare(`SELECT * FROM ledger${this.b} ORDER BY n DESC LIMIT ?`).bind(limit); return (await q.all()).results.map(r => ({ n: r.n, key: r.key, at: r.at, from: r.src, to: r.dst, sen: r.sen, memo: r.memo })); }
}

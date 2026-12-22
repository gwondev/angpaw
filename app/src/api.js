// The whole AngPaw service as one function: api(store, method, path, body, ctx) -> { status, body }.
import { LIMITS, METHODS, OCCASIONS, PRINT, cleanText, dealHand, gatewayFee, hashSeed, learnPick, openCheck, pickOdds, quote, rng, splitPacket, steeringTest, needWeight } from './core.js'; import { dealScore, traits } from './wait.js';
const id = (n = 10) => { const a = crypto.getRandomValues(new Uint8Array(n)); return [...a].map(x => 'abcdefghjkmnpqrstuvwxyz23456789'[x % 31]).join(''); };
const enc = new TextEncoder();
const sha = async s => [...new Uint8Array(await crypto.subtle.digest('SHA-256', enc.encode(s)))].slice(0, 12).map(x => x.toString(16).padStart(2, '0')).join('');
class Oops extends Error { constructor(status, msg) { super(msg); this.status = status; } }
const need = (ok, status, msg) => { if (!ok) throw new Oops(status, msg); };
const num = (v, a, b, d) => (Number.isFinite(+v) ? Math.max(a, Math.min(b, +v)) : d);
const stick = s => (s ? { w: num(s.w, 8, 900, 300), h: num(s.h, 8, 900, 360), head: { x: num(s.head?.x, -.5, 1.5, .2), y: num(s.head?.y, -.5, 1.5, .05), w: num(s.head?.w, .05, 1.5, .6), h: num(s.head?.h, .05, 1.5, .4) }, fur: [0, 1, 2].map(i => Math.round(num(s.fur?.[i], 0, 255, 200))) } : null);
const day = t => new Date(t).toISOString().slice(0, 10);

// One network can only do so much in an hour, so nobody can fill the free database for fun.
const slow = async (S, ctx, what, most) => { if (ctx.ip) need((await S.bump(`${what}:${await sha('net' + ctx.ip + day(ctx.now))}:${Math.floor(ctx.now / 36e5)}`)) <= most, 429, 'That is a lot of packets from one place. Please try again in an hour.'); };
export async function api(S, method, path, body = {}, ctx = {}) {
  try { const out = await route(S, method, path.split('?')[0].split('/').filter(Boolean), body || {}, { now: Date.now(), ip: 'local', ...ctx }); return { status: 200, body: out }; }
  catch (e) { if (e instanceof Oops) return { status: e.status, body: { error: e.message } }; throw e; }
}
// Animals that a visitor adds to the demo are dealt only in packets made on the same phone, so nobody else meets photos or text that no volunteer has seen.
async function animals(S, own) {
  const [A, B, Q, G] = await Promise.all([S.list('animal'), S.balances('need:'), S.list('rescuer'), own ? S.list('guest', own) : []]), R = new Map(Q.map(r => [r.id, r.d]));
  return [...A.map(({ id, d }) => ({ id, ...d, raised: B['need:' + id] || 0, open: d.open !== false && R.get(d.rescuer)?.checked !== false, held: !!R.get(d.rescuer)?.held, rescuerName: R.get(d.rescuer)?.name, area: R.get(d.rescuer)?.area })), ...G.map(({ id, d }) => ({ id, ...d, raised: B['need:' + id] || 0, open: d.checked, held: false }))];
}
const card = a => ({ id: a.id, name: a.name, species: a.species, months: a.months, sex: a.sex, line: a.line, photo: a.photo, need: a.need, target: a.target, raised: Math.min(a.raised, a.target), rescuer: a.rescuerName, area: a.area });
async function save(S, t, key, fn, a) { for (let i = 0; i < 12; i++) { const r = await S.get(t, key); const d = await fn(r?.d); if (d === undefined) return r?.d; if (await S.put(t, key, d, r ? r.v : null, a ?? r?.a ?? null)) return d; } throw new Oops(409, 'Busy. Please try again.'); }

// The packet in the demo video keeps one address. Once it has closed, or every share is gone, the next visitor finds a fresh one there.
const SAMPLE = 'mochi';
async function current(S, pid, ctx) {
  if (pid !== SAMPLE) return pid;
  for (let i = 0; i < 5; i++) {
    const a = await S.get('alias', SAMPLE), P = a && (await S.get('packet', a.d.pid)); if (P && ctx.now < P.d.ends - 36e5 && (await S.list('share', a.d.pid)).length < P.d.n) return a.d.pid;
    const body = await Promise.resolve(ctx.sample?.()).catch(() => null); need(body, 404, 'This packet does not exist, or the link was cut short.');
    const made = await makePacket(S, body, ctx); if (await S.put('alias', SAMPLE, { pid: made.id }, a ? a.v : null)) return made.id;   // two visitors at once: one makes it, the other looks again
  }
  throw new Oops(409, 'Busy. Please try again.');
}
async function route(S, method, p, b, ctx) {
  if (p[0] === 'packets' && p[1]) p = [p[0], await current(S, p[1], ctx), ...p.slice(2)];
  const key = method + ' ' + (p[0] || '') + (p[1] ? '/:id' : '') + (p[2] ? '/' + p[2] : '');
  switch (key) {
    case 'GET animals': return { animals: (await animals(S)).map(card) };
    case 'GET animals/:id': { const a = (await animals(S)).find(x => x.id === p[1]); need(a, 404, 'We could not find that animal.'); return { animal: card(a), gifts: (await S.ledger({ acct: 'need:' + a.id, limit: 30 })).map(r => ({ at: r.at, sen: r.sen, memo: r.memo })) }; }
    case 'POST quote': return quote(check(b));
    case 'POST packets': await slow(S, ctx, 'make', 60); return makePacket(S, b, ctx);
    case 'GET packets/:id': return seePacket(S, p[1], ctx);
    case 'POST packets/:id/open': return openPacket(S, p[1], b, ctx);
    case 'POST shares/:id/choose': return choose(S, p[1], b, ctx);
    case 'POST shares/:id/topup': return topUp(S, p[1], b, ctx);
    case 'POST packets/:id/sweep': return sweep(S, p[1], ctx);
    case 'POST packets/:id/print': return printFile(S, p[1], b, ctx);
    case 'POST shares/:id/answer': return answer(S, p[1], b, ctx);
    case 'GET drops': { const now = ctx.now, D = (await S.list('packet', 'drop')).filter(d => d.d.ends > now).sort((x, y) => y.d.at - x.d.at).slice(0, 6), zoo = D.length ? await animals(S) : []; return { drops: await Promise.all(D.map(d => seePacket(S, d.id, ctx, zoo, true))) }; }
    case 'POST drops/:id/crowd': await slow(S, ctx, 'crowd', 500); return crowd(S, p[1], b, ctx);
    case 'GET ledger': { const B = await S.balances(''); const sum = Object.values(B).reduce((x, y) => x + y, 0), g = q => Object.entries(B).filter(([k]) => k.startsWith(q)).reduce((s, [, v]) => s + v, 0); return { rows: await S.ledger({ limit: 30 }), totals: { paidIn: -g('payer'), toAnimals: g('need:') + g('bill:'), held: g('hold:'), platform: g('platform'), bank: g('bank'), waiting: g('packet:') }, balanced: sum === 0 }; }
    case 'GET guard': return guard(S);
    case 'GET stats': return stats(S, ctx);
    case 'GET pilot': return stats(S, ctx, true);
    case 'POST animals': await slow(S, ctx, 'list', 15); return addGuest(S, b, ctx);
    case 'POST animals/:id/check': return checkGuest(S, p[1], b, ctx);
  }
  throw new Oops(404, 'There is nothing at this address.');
}
function check(b) {
  const amount = Math.round(+b.amount), tipPct = +b.tipPct, method = b.method;
  need(Number.isInteger(amount) && amount >= LIMITS.minPacket && amount <= LIMITS.maxPacket, 400, 'A packet holds between RM 5 and RM 500.');
  need(tipPct >= 0 && tipPct <= 50, 400, 'The PetFinder.my share must be between 0% and 50%.'); need(METHODS[method], 400, 'Pick a way to pay.');
  return { amount, tipPct, method };
}
const ownerOf = device => sha('own' + String(device));
async function makePacket(S, b, ctx) {
  const q0 = check(b), q = quote(q0), n = Math.round(+b.friends), drop = b.kind === 'drop';
  need(n >= 1 && n <= (drop ? 500 : LIMITS.maxFriends), 400, `Pick between 1 and ${LIMITS.maxFriends} friends.`); need(q.toAnimals >= n * LIMITS.minShare, 400, 'Each friend needs at least RM 0.50 to give. Add money or invite fewer friends.');
  need(OCCASIONS[b.occasion], 400, 'Pick an occasion.'); const st = String(b.sticker || ''); need(st === '' || (/^data:image\/(webp|png);base64,[A-Za-z0-9+/=]+$/.test(st) && st.length <= LIMITS.stickerBytes), 400, 'That picture is too large. Try another photo.');
  need(!(b.isDog && !OCCASIONS[b.occasion].dogs), 400, 'Raya packets are for cats. Pick another occasion for your dog.');
  const par = b.parent ? await current(S, String(b.parent).slice(0, 12), ctx).catch(() => null) : null, up = par ? (await S.get('packet', par))?.d : null, mine = b.device ? await ownerOf(b.device) : null, own = mine && (await S.list('guest', mine)).some(g => g.d.checked) ? mine : null;
  const pid = id(), seed = hashSeed(pid + id()), shares = splitPacket(q.toAnimals, n, b.split === 'equal' ? 'equal' : 'lucky', rng(seed));
  const d = { kind: drop ? 'drop' : 'gift', from: cleanText(b.from, 24) || 'A friend', pet: cleanText(b.pet, 18), msg: cleanText(b.msg, 90), occasion: b.occasion, pic: !!st, stick: st ? stick(b.stick || {}) : null, sponsor: drop ? cleanText(b.sponsor, 28) || 'A sponsor' : null, parent: par, own, pilot: !drop && (b.pilot === true || !!up?.pilot), q, n, split: b.split === 'equal' ? 'equal' : 'lucky', amounts: shares, at: ctx.now, ends: ctx.now + LIMITS.hours * 36e5, swept: false };
  need(await S.put('packet', pid, d, null, d.kind), 409, 'Please try again.'); await S.settle([{ t: 'due', id: `${d.ends}:${pid}`, d: {} }, ...(st ? [{ t: 'pic', id: pid, d: { st } }] : [])], []);
  const rows = [{ key: `pay:${pid}`, from: 'payer:' + pid, to: 'packet:' + pid, sen: q.toAnimals, memo: `${d.from} filled a packet` }];
  if (q.toPlatform) rows.push({ key: `tip:${pid}`, from: 'payer:' + pid, to: 'platform', sen: q.toPlatform, memo: 'Share for running PetFinder.my' });
  if (q.fee) rows.push({ key: `fee:${pid}`, from: 'payer:' + pid, to: 'bank', sen: q.fee, memo: METHODS[q0.method].name + ' fee' });
  await S.move(rows);
  return { id: pid, ...q, ends: d.ends };
}
// Each opened share is a document of its own, so friends who tap at the same moment never wait for each other.
const sharesOf = async (S, pid) => (await S.list('share', pid)).sort((x, y) => x.d.i - y.d.i), nap = ms => new Promise(f => setTimeout(f, ms));
const give = (sid, pid, s, name) => ({ key: 'give:' + sid, from: 'packet:' + pid, to: s.to, sen: s.sen, memo: s.swept ? 'Unopened share, sent to the greatest need' : `${s.nick || 'Someone'} fed ${name}` });
async function seePacket(S, pid, ctx, zoo, lean) {
  let [r, L0, pic, all] = await Promise.all([S.get('packet', pid), sharesOf(S, pid), lean ? null : S.get('pic', pid), zoo || animals(S)]); need(r, 404, 'This packet does not exist, or the link was cut short.'); if (r.d.own && !zoo) all = await animals(S, r.d.own); const d = r.d, L = L0.map(x => x.d), given = L.filter(s => s.animal), A = new Map(all.map(a => [a.id, a])), top = Math.max(0, ...L.filter(s => !s.swept).map(s => s.sen));
  return { id: pid, kind: d.kind, from: d.from, pet: d.pet, msg: d.msg, occasion: d.occasion, sticker: pic?.d.st || '', stick: d.stick, sponsor: d.sponsor, n: d.n, split: d.split, total: d.q.toAnimals, opened: L.filter(s => !s.swept).length, over: ctx.now > d.ends, ends: d.ends, pilot: !!d.pilot, print: !!d.print,
    board: given.filter(s => !s.swept).sort((x, y) => x.t - y.t).map(s => ({ name: s.nick || 'Someone', sen: s.sen, animal: A.get(s.animal)?.name, luckiest: d.split === 'lucky' && d.n > 1 && s.sen === top })), swept: given.filter(s => s.swept).map(s => ({ sen: s.sen, animal: A.get(s.animal)?.name })) };
}
async function openPacket(S, pid, b, ctx) {
  const dev = await sha('dev' + String(b.device || ctx.ip)), net = await sha('net' + ctx.ip + day(ctx.now)), [r, zoo0, now] = await Promise.all([S.get('packet', pid), animals(S), sharesOf(S, pid)]); need(r, 404, 'This packet does not exist, or the link was cut short.'); const d = r.d, zoo = d.own ? await animals(S, d.own) : zoo0;
  const mine = L => L.find(x => x.d.dev === dev); let got = mine(now);                    // same phone, same share
  if (!got) {
    need(ctx.now <= d.ends, 410, 'This packet has closed. Anything left inside has already gone to the animals who needed it most.');
    if (!(await S.put('tap', `${pid}:${dev}`, { at: ctx.now }, null, pid))) for (let i = 1; i < 9 && !got; i++) { await nap(50 * i); got = mine(await sharesOf(S, pid)); }   // two taps at once: the second waits for the first
  }
  if (!got) {
    const hand = dealHand(zoo, rng(hashSeed(pid + dev + ctx.now))).map(a => a.id); need(hand.length, 503, 'Every animal has reached their goal today. Please come back tomorrow.'); const used = new Set(now.map(x => x.d.i));
    for (let i = 0; i < d.n && !got; i++) if (!used.has(i)) { const s = { i, sen: d.amounts[i], st: 'open', dev, net, t: ctx.now, hand }; if (await S.put('share', `${pid}-${i}`, s, null, pid)) got = { id: `${pid}-${i}`, d: s }; }
    need(got, 410, 'Every share in this packet has been opened.');
  }
  const all = new Map(zoo.map(a => [a.id, a])), s = got.d; need(!s.swept, 410, 'This packet has closed. Anything left inside has already gone to the animals who needed it most.');
  return { share: got.id, sen: s.sen, done: s.animal || null, hand: s.hand.map(i => card(all.get(i))), best: d.split === 'lucky' && d.n > 1 && s.sen === Math.max(...d.amounts) };
}
const GRACE = 10 * 6e4;                                                                                                // a friend who opened just before closing time still has a few minutes to choose
async function choose(S, sid, b, ctx) {
  const pid = sid.split('-')[0], dev = await sha('dev' + String(b.device || ctx.ip)), today = day(ctx.now), net = await sha('net' + ctx.ip + today), [P, deviceToday, networkHour, all0] = await Promise.all([S.get('packet', pid), S.bump(dev + today), S.bump(net + Math.floor(ctx.now / 36e5)), animals(S)]); need(P, 404, 'This packet does not exist.');
  const all = P.d.own ? await animals(S, P.d.own) : all0, drop = P.d.kind === 'drop', charm = drop ? (await S.get('model', 'appeal'))?.d.a || {} : null; let first = false;
  const s = await save(S, 'share', sid, s => {
    first = false; need(s && s.dev === dev, 403, 'This share was opened on another phone.'); if (s.animal) return undefined; need(ctx.now <= P.d.ends + GRACE / 2, 410, 'This packet has closed. Anything left inside has already gone to the animals who needed it most.'); need(s.hand.includes(b.animal), 400, 'Please pick one of your three animals.');
    const v = openCheck({ ...(b.signs || {}), ms: ctx.trustMs && b.signs?.ms ? b.signs.ms : ctx.now - s.t, deviceToday, networkHour }), wait = drop && !v.pass;
    Object.assign(s, { nick: cleanText(b.nick, 18), animal: b.animal, st: wait ? 'checking' : 'given', to: (wait || all.find(x => x.id === b.animal)?.held ? 'hold:' : 'need:') + b.animal, pts: v.points, why: v.why, at: ctx.now });
    if (drop && !wait) s.od = pickOdds(s.hand.map(i => charm[i] || 0)).map(o => +o.toFixed(3)); first = true; return s;
  });
  const a = all.find(x => x.id === s.animal); if ((await S.move([give(sid, pid, s, a.name)])) && s.to.startsWith('need:')) a.raised += s.sen;      // the key makes this safe to repeat
  const after = async () => { if (!drop) await learn(S, s).catch(() => {}); else if ((await S.bump('drops')) % 10 === 0) await steer(S); }, [packet] = await Promise.all([seePacket(S, pid, ctx, all, true), first && s.st === 'given' ? after() : null]);
  return { animal: card(a), sen: s.sen, checking: s.st === 'checking', why: s.why, packet };
}
// Family packets teach each animal's real charm. Sponsor drops never do: they are only compared with it.
const learn = (S, s) => save(S, 'model', 'appeal', d => { d ||= { a: {}, n: {} }; Object.assign(d.a, learnPick(i => d.a[i] || 0, i => d.n[i] || 0, s.hand, s.animal)); for (const i of s.hand) d.n[i] = (d.n[i] || 0) + 1; return d; });
async function evidence(S, all) { const who = new Map(all.map(a => [a.id, a.rescuer])), L = (await S.list('share')).map(x => x.d); return { L, rows: L.filter(s => s.od).flatMap(s => s.hand.map((i, k) => ({ rescuer: who.get(i), odds: s.od[k], hit: i === s.animal ? 1 : 0 }))).filter(r => r.rescuer) }; }
async function steer(S) { for (const r of steeringTest((await evidence(S, await animals(S))).rows)) if (r.held) await save(S, 'rescuer', r.rescuer, x => (x.held ? undefined : { ...x, held: true, heldWhy: `picked ${r.picked} of ${r.shown} times, expected about ${r.expected.toFixed(0)}` })); }
async function guard(S) {
  const { L, rows } = await evidence(S, await animals(S)), R = Object.fromEntries((await S.list('rescuer')).map(r => [r.id, r.d])), P = L.filter(s => s.why), stop = P.filter(x => x.st === 'checking');
  return { shown: rows.length, rescuers: steeringTest(rows).map(r => ({ ...r, name: R[r.rescuer]?.name, held: !!R[r.rescuer]?.held || r.held })), opens: { total: P.length, checking: stop.length, heldSen: stop.reduce((s, x) => s + x.sen, 0) }, reasons: P.flatMap(x => x.why).reduce((m, w) => ({ ...m, [w]: (m[w] || 0) + 1 }), {}) };
}
// Totals for a pilot with real people. Only packets between friends count: sponsor drops and simulated visitors are left out, and no names are returned.
async function stats(S, ctx, pilot) {
  const P = (await S.list('packet', 'gift')).filter(p => !pilot || p.d.pilot), ids = new Set(P.map(p => p.id)), L = (await S.list('share')).filter(x => ids.has(x.id.split('-')[0]) && !x.d.swept).map(x => x.d), picked = L.filter(s => s.animal), wait = picked.filter(s => s.at).map(s => (s.at - s.t) / 1000).sort((a, b) => a - b), seats = P.reduce((n, p) => n + p.d.n, 0), pct = (a, b) => (b ? +((100 * a) / b).toFixed(1) : null);
  const passedOn = P.filter(p => p.d.parent && ids.has(p.d.parent)).length, tops = pilot ? L.filter(s => s.topped).length : (await S.get('n', 'topups'))?.v || 0, said = L.reduce((m, s) => (s.said ? { ...m, [s.said]: (m[s.said] || 0) + 1 } : m), {}), waves = P.reduce((m, p) => { let d = 0, q = p; while (q?.d.parent && ids.has(q.d.parent) && d < 20) { q = P.find(x => x.id === q.d.parent); d++; } m[d] = (m[d] || 0) + 1; return m; }, []);
  return { packets: P.length, closed: P.filter(p => ctx.now > p.d.ends).length, invited: seats, opened: L.length, openedPct: pct(L.length, seats), chose: picked.length, chosePct: pct(picked.length, L.length), medianSecondsToChoose: wait.length ? +wait[wait.length >> 1].toFixed(1) : null, topups: tops, topupPct: pct(tops, picked.length), passedOn, passedOnPct: pct(passedOn, picked.length), waves, wouldPay: said, toAnimalsSen: P.reduce((n, p) => n + p.d.q.toAnimals, 0) };
}
// Demo only: twelve simulated visitors go through the same open and choose steps as everyone else.
async function crowd(S, pid, b, ctx) {
  need(ctx.demo, 403, 'Simulated visitors are switched off here.'); const bot = b.kind === 'bot', from = Math.max(0, Math.min(11, Math.round(+b.i || 0))), to = b.i === undefined ? 12 : from + 1; let sent = 0, parked = 0;   // the page sends them one at a time, so each request stays small
  for (let i = from; i < to; i++) {
    const dev = id(), c = { ...ctx, ip: bot ? 'one-server' : 'home-' + dev, trustMs: true }; let o; try { o = await openPacket(S, pid, { device: dev }, c); } catch (e) { if (sent) break; throw e; }
    const signs = bot ? [{ ms: 220, moves: 0, untrusted: true, webdriver: true }, { ms: 1500, moves: 0, sameSpot: true }, { ms: 700, moves: 3, untrusted: true }, { ms: 4200, moves: 9 }][i % 4] : { ms: 2600 + Math.round(Math.random() * 9000), moves: 6 + i, touch: i % 3 > 0 };
    const r = await choose(S, o.share, { device: dev, animal: o.hand[Math.floor(Math.random() * o.hand.length)].id, nick: '', signs }, c); sent++; if (r.checking) parked++;
  }
  return { sent, parked };
}
async function topUp(S, sid, b, ctx) {
  const s = (await S.get('share', sid))?.d; need(s?.animal, 400, 'Open the packet and pick an animal first.');
  const own = (await S.get('packet', sid.split('-')[0]))?.d.own, q0 = check(b), q = quote(q0), k = id(8), a = (await animals(S, own)).find(x => x.id === s.animal), rows = [{ key: 'top:' + k, from: 'payer:' + k, to: (a.held ? 'hold:' : 'need:') + a.id, sen: q.toAnimals, memo: `${s.nick || 'Someone'} added their own money for ${a.name}` }];
  if (q.toPlatform) rows.push({ key: 'toptip:' + k, from: 'payer:' + k, to: 'platform', sen: q.toPlatform, memo: 'Share for running PetFinder.my' }); if (q.fee) rows.push({ key: 'topfee:' + k, from: 'payer:' + k, to: 'bank', sen: q.fee, memo: METHODS[q0.method].name + ' fee' });
  await S.move(rows); await Promise.all([S.bump('topups'), save(S, 'share', sid, d => (d.topped ? undefined : { ...d, topped: true }))]); return { ...q, animal: card((await animals(S, own)).find(x => x.id === a.id)) };
}
// After 48 hours, whatever is still inside goes to the animals with the greatest need. Nothing is ever stranded.
async function sweep(S, pid, ctx) {
  const P = await S.get('packet', pid); need(P, 404, 'This packet does not exist.'); need(ctx.now > P.d.ends + GRACE, 400, 'This packet is still open.'); if (P.d.swept) return { moved: 0, sen: 0, left: 0 };
  const zoo = await animals(S, P.d.own), all = zoo.filter(a => a.open && a.raised < a.target && !a.held && !a.guest).map(a => ({ a, w: needWeight(a) })).sort((x, y) => y.w - x.w), L = new Map((await sharesOf(S, pid)).map(x => [x.d.i, x.d])), docs = [], rows = [], paid = await S.paid(P.d.amounts.map((_, i) => `give:${pid}-${i}`)); let moved = 0, sen = 0, left = 0;
  P.d.amounts.forEach((amount, i) => {
    const x = L.get(i), sid = `${pid}-${i}`; if (paid.has('give:' + sid)) return; if (x?.animal) { rows.push(give(sid, pid, x, zoo.find(a => a.id === x.animal)?.name)); return; }      // finishes a gift that was cut off half-way
    if (!all.length) { left++; return; } const s = { ...(x || { i, sen: amount }), animal: all[moved % all.length].a.id, swept: true, st: 'given' }; s.to = 'need:' + s.animal; docs.push({ t: 'share', id: sid, d: s, a: pid }); rows.push(give(sid, pid, s)); moved++; sen += s.sen;
  });
  if (!left) docs.push({ t: 'packet', id: pid, d: { ...P.d, swept: true }, a: P.a }); need(await S.settle(docs, rows), 409, 'Busy. Please try again.'); if (!left) await S.del('due', `${P.d.ends}:${pid}`); return { moved, sen, left };
}
// The server calls this every few minutes. A few packets at a time, so it also fits the smallest hosting plan.
// Demo only: once an animal reaches its goal, its bill is paid out and a new one opens, so testers never run out of animals.
async function refill(S, now) { const full = (await animals(S)).filter(a => a.raised >= a.target && !a.held); if (full.length) await S.move(full.map(a => ({ key: `bill:${a.id}:${Math.floor(now / 6e4)}`, from: 'need:' + a.id, to: 'bill:' + a.id, sen: a.raised, memo: `Goal reached: ${a.name}\u2019s bill is paid (demo)` }))); }
export async function housekeeping(S, now = Date.now(), limit = 3, demo = false) { if (demo) await refill(S, now); const L = await S.before('due', String(now - GRACE), limit); for (const r of L) await sweep(S, r.id.split(':')[1], { now }); if (!L.length) await steer(S); return L.length; }
// A rescuer lists an animal. The server scores it itself, and it is dealt only after a volunteer has checked the bill.
async function addGuest(S, b, ctx) {
  const name = cleanText(b.name, 18), target = Math.round(+b.target), photo = String(b.photo || ''); need(b.device, 400, 'Please open this page again.'); need(name, 400, 'Give the animal a name.'); need(['cat', 'dog'].includes(b.species), 400, 'Is this a cat or a dog?');
  need(target >= 1000 && target <= 200000, 400, 'A clinic bill can be between RM 10 and RM 2,000.'); need(/^data:image\/(jpeg|webp|png);base64,[A-Za-z0-9+/=]+$/.test(photo) && photo.length <= LIMITS.stickerBytes, 400, 'Add a photo of the animal.');
  const own = await ownerOf(b.device), gid = 'g' + id(9), x = traits(b), wait = +dealScore(x).toFixed(3);
  await S.put('guest', gid, { guest: true, name, species: b.species, months: x.age, sex: x.female ? 'female' : 'male', line: cleanText(b.line, 160), photo, need: cleanText(b.need, 40) || 'Clinic bill', target, rescuer: 'by:' + gid, rescuerName: cleanText(b.rescuer, 30) || 'A new rescuer', area: cleanText(b.area, 24) || 'Malaysia', wait, since: ctx.now, checked: false }, null, own);
  return { id: gid, wait };
}
// Demo only: the visitor plays the PetFinder.my volunteer who compares the bill with the listing. Returns the table, so the page can count how often the animal is dealt.
async function checkGuest(S, gid, b, ctx) {
  need(ctx.demo, 403, 'Only a PetFinder.my volunteer can do this.'); const own = await ownerOf(b.device), r = await S.get('guest', gid); need(r && r.a === own, 404, 'We could not find that animal.');
  if (!r.d.checked) await save(S, 'guest', gid, d => (d.checked ? undefined : { ...d, checked: true })); const all = await animals(S, own);
  return { animal: card(all.find(a => a.id === gid)), table: all.map(({ id, species, rescuer, wait, raised, target, since, open, held }) => ({ id, species, rescuer, wait, raised, target, since, open: open && !held })) };
}
// The print-at-home file is drawn on the buyer's own device. The service only takes the (simulated) payment, feeds the animal in greatest need, and keeps the printed code alive for longer.
async function printFile(S, pid, b, ctx) {
  const P = await S.get('packet', pid); need(P && P.d.kind === 'gift', 404, 'This packet does not exist, or the link was cut short.'); need(METHODS[b.method], 400, 'Pick a way to pay.'); const fee = gatewayFee(PRINT.price, b.method), all = await animals(S);
  if (P.d.print) return { fed: PRINT.animal, animal: card(all.find(a => a.id === P.d.print.animal)), ends: P.d.ends };
  const a = all.filter(a => a.open && !a.held && a.raised < a.target).sort((x, y) => needWeight(y) - needWeight(x))[0]; need(a, 503, 'Every animal has reached their goal today. Please come back tomorrow.'); const k = 'print:' + pid, ends = Math.max(P.d.ends, ctx.now + PRINT.days * 864e5);
  await S.move([{ key: k, from: 'payer:' + k, to: 'need:' + a.id, sen: PRINT.animal, memo: `${P.d.from} bought a print file, and half of it fed ${a.name}` }, { key: k + ':run', from: 'payer:' + k, to: 'platform', sen: PRINT.price - PRINT.animal - fee, memo: 'Print file, share for running PetFinder.my' }, { key: k + ':fee', from: 'payer:' + k, to: 'bank', sen: fee, memo: METHODS[b.method].name + ' fee' }].filter(r => r.sen > 0));
  await save(S, 'packet', pid, d => (d.print ? undefined : { ...d, print: { at: ctx.now, animal: a.id }, ends })); await S.settle([{ t: 'due', id: `${ends}:${pid}`, d: {} }], []); if (ends !== P.d.ends) await S.del('due', `${P.d.ends}:${pid}`);
  return { fed: PRINT.animal, animal: card((await animals(S)).find(x => x.id === a.id)), ends };
}
// One question for pilot testers: would you fill a packet with your own money?
async function answer(S, sid, b, ctx) { const dev = await sha('dev' + String(b.device || ctx.ip)); need(['yes', 'maybe', 'no'].includes(b.v), 400, 'Please pick one answer.'); await save(S, 'share', sid, s => { need(s && s.dev === dev && s.animal, 403, 'This share was opened on another phone.'); return s.said === b.v ? undefined : { ...s, said: b.v }; }); return { ok: true }; }

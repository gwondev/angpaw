// AngPaw core rules. Pure JavaScript, no page code: the same file runs in the browser, in Node and on Cloudflare Workers.
// Money is always an integer number of sen (RM 1 = 100 sen).

export const TIP_CHOICES = [15, 10, 0];
export const LIMITS = { minPacket: 500, maxPacket: 50000, minShare: 50, maxFriends: 30, hours: 48, stickerBytes: 160000 };
// The print-at-home file of your own packet: RM 10, half to an animal, half to PetFinder.my. Its code keeps working for 45 days, long enough for a family dinner.
export const PRINT = { price: 1000, animal: 500, days: 45 };

/* ---------- money in ---------- */
// Published Malaysian gateway prices, checked 22 Dec 2026 (HitPay). `flat` in sen, `pct` of the payment.
export const METHODS = {
  duitnow: { name: 'DuitNow QR', flat: 0, pct: 1.2 },
  card: { name: 'Malaysian card', flat: 100, pct: 1.2 },
  fpx: { name: 'FPX online banking', flat: 250, pct: 0 },
};
export const gatewayFee = (sen, method) => { const m = METHODS[method]; return Math.min(sen, Math.ceil(m.flat + (sen * m.pct) / 100)); };
// The bank fee comes out of the tip. Only when the tip is too small does the packet itself cover the rest, and the sender sees that first.
export function quote({ amount, tipPct, method }) {
  const tip = Math.round((amount * tipPct) / 100), pays = amount + tip, fee = gatewayFee(pays, method);
  const fromTip = Math.min(tip, fee), fromPacket = fee - fromTip;
  return { pays, amount, tip, fee, toAnimals: amount - fromPacket, toPlatform: tip - fromTip, fromPacket };
}

/* ---------- repeatable randomness ---------- */
export function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
export const hashSeed = s => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return h >>> 0; };

/* ---------- splitting a packet ---------- */
// "Lucky" split: the double-average rule used by chat-app money packets. Every friend has the same expected share, whoever opens first.
export function splitPacket(total, n, mode, rand) {
  if (n < 1 || total < n * LIMITS.minShare) throw new Error('Packet too small for that many friends');
  if (mode === 'equal') { const b = Math.floor(total / n), r = total - b * n; return Array.from({ length: n }, (_, i) => b + (i < r ? 1 : 0)); }
  const out = []; let left = total;
  for (let k = n; k > 1; k--) {
    const spare = left - k * LIMITS.minShare, x = LIMITS.minShare + Math.floor(rand() * ((2 * spare) / k + 1));
    const v = Math.min(x, left - (k - 1) * LIMITS.minShare); out.push(v); left -= v;
  }
  out.push(left);
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
  return out;
}

/* ---------- which three animals does a friend meet? ---------- */
// need weight = how long the animal is likely to wait, and how empty its goal is.
// PUSH is how hard the waiting score pushes. Notebook, section 3: the strongest setting that leaves even the least favoured animal a third of an even chance.
export const PUSH = 5.5;
export const needWeight = a => Math.exp(PUSH * (a.wait - 0.3) + Math.max(0, 1 - a.raised / a.target));
// Random on purpose. Nobody can ask for a particular animal, every open animal has a real chance, and one rescuer can fill only one card.
export function dealHand(animals, rand, { size = 3, explore = 0.2 } = {}) {
  const pool = animals.filter(a => a.open && a.raised < a.target);
  if (!pool.length) return [];
  const w = pool.map(needWeight), W = w.reduce((s, x) => s + x, 0);
  const p = w.map(x => (1 - explore) * (x / W) + explore / pool.length), hand = [], left = pool.map((a, i) => ({ a, p: p[i] }));
  while (hand.length < size && left.length) {
    const ok = left.filter(x => !hand.some(h => h.rescuer === x.a.rescuer));
    const from = ok.length ? ok : left, T = from.reduce((s, x) => s + x.p, 0); let u = rand() * T, k = 0;
    while (k < from.length - 1 && (u -= from[k].p) > 0) k++;
    hand.push(from[k].a); left.splice(left.indexOf(from[k]), 1);
  }
  // show both a cat and a dog when both are waiting
  const kinds = new Set(hand.map(h => h.species));
  if (hand.length === size && kinds.size === 1) {
    const other = left.filter(x => x.a.species !== hand[0].species && !hand.slice(0, -1).some(h => h.rescuer === x.a.rescuer));
    if (other.length) { const T = other.reduce((s, x) => s + x.p, 0); let u = rand() * T, k = 0; while (k < other.length - 1 && (u -= other[k].p) > 0) k++; hand[size - 1] = other[k].a; }
  }
  for (let i = hand.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [hand[i], hand[j]] = [hand[j], hand[i]]; }
  return hand;
}

/* ---------- learning what people pick, and spotting steering ---------- */
// Each open is a small randomized experiment: three animals, random order, one pick.
export const POSITION = [0.08, 0.0, -0.08];
export function pickOdds(appeal) { const s = appeal.map((a, i) => Math.exp(a + (POSITION[i] || 0))), T = s.reduce((x, y) => x + y, 0); return s.map(x => x / T); }
export function learnPick(appealOf, countOf, hand, chosen) {
  const odds = pickOdds(hand.map(id => appealOf(id))), out = {};
  hand.forEach((id, i) => { const n = countOf(id), step = 0.9 / (1 + n / 12); out[id] = appealOf(id) + step * ((id === chosen ? 1 : 0) - odds[i]) - 0.01 * appealOf(id); });
  return out;
}
export function normalTail(z) { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp((-z * z) / 2), p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? p : 1 - p; }
// Exact upper tail of a sum of independent coin flips with different odds (Poisson-binomial)
export function pickTail(odds, hits) { let d = [1]; for (const p of odds) { const e = new Array(d.length + 1).fill(0); d.forEach((v, i) => { e[i] += v * (1 - p); e[i + 1] += v * p; }); d = e; } return Math.min(1, d.slice(hits).reduce((s, x) => s + x, 0)); }
// rows: [{ rescuer, odds, hit }], one per time a rescuer's animal was on the table in a SPONSOR drop.
// `odds` come from what people pick in FAMILY packets, where nobody gains by cheating, so a truly charming animal is not punished.
export function steeringTest(rows, { q = 0.01, minShown = 12, charm = 0.15 } = {}) {
  const by = new Map(); for (const r of rows) { if (!by.has(r.rescuer)) by.set(r.rescuer, []); by.get(r.rescuer).push(r); }
  const res = [];
  for (const [rescuer, v] of by) {
    if (v.length < minShown) continue;
    const odds = v.map(r => { const l = Math.log(r.odds / (1 - r.odds)) + charm; return 1 / (1 + Math.exp(-l)); }), hits = v.filter(r => r.hit).length;
    res.push({ rescuer, shown: v.length, picked: hits, expected: v.reduce((s, r) => s + r.odds, 0), p: pickTail(odds, hits) });
  }
  res.sort((a, b) => a.p - b.p); let cut = -1; res.forEach((r, i) => { if (r.p <= (q * (i + 1)) / res.length) cut = i; }); res.forEach((r, i) => { r.held = i <= cut; });
  return res;
}

/* ---------- is this open a person? ---------- */
// Transparent points, not a black box. Opening is free for people; only sponsor-funded shares need a pass.
export function openCheck(s) {
  const why = []; let pts = 0; const add = (n, t) => { pts += n; why.push(t); };
  if (s.webdriver) add(5, 'browser says it is automated');
  if (s.untrusted) add(4, 'tap was made by a script');
  if (s.ms < 900) add(4, 'chose in under a second'); else if (s.ms < 1800) add(2, 'chose very fast');
  if (!s.moves && !s.touch) add(2, 'no pointer or touch movement');
  if (s.sameSpot) add(2, 'pressed the exact centre of the button');
  if (s.deviceToday > 5) add(3, 'many opens from this device today');
  if (s.networkHour > 20) add(3, 'many opens from this network this hour');
  return { points: pts, pass: pts < 4, why };
}

/* ---------- occasions ---------- */
// `dogs: false` is a courtesy rule: AngPaw never puts a dog on a Raya packet on its own.
export const OCCASIONS = {
  belanja: { name: 'Belanja', sub: 'Any day. My treat, for the strays.', dogs: true, chips: [10, 20, 30, 50], start: 20, hello: 'My treat today. You pick who eats.' },
  cny: { name: 'Chinese New Year', sub: '2027 is the Year of the Goat.', dogs: true, chips: [18, 28, 38, 88], start: 28, hello: 'Gong xi fa cai! This one feeds a stray.' },
  raya: { name: 'Hari Raya', sub: 'Green packets, cats only.', dogs: false, chips: [10, 20, 30, 50], start: 20, hello: 'Selamat Hari Raya! Duit raya for the strays.' },
  deepavali: { name: 'Deepavali', sub: 'A garland and a good deed.', dogs: true, chips: [11, 21, 31, 51], start: 21, hello: 'Happy Deepavali! Pick who this feeds.' },
  birthday: { name: 'Birthday', sub: 'Yours, or your pet\u2019s gotcha day.', dogs: true, chips: [10, 20, 30, 50], start: 20, hello: 'It is my birthday. Feed someone for me.' },
};
export const lucky = rm => !String(rm).includes('4');                 // 4 sounds like "death": never suggested on a packet
export const occasionFor = (d = new Date()) => { const t = d.toISOString().slice(0, 10); if (t >= '2027-01-20' && t <= '2027-02-20') return 'cny'; if (t >= '2027-03-05' && t <= '2027-04-08') return 'raya'; if (t >= '2027-10-15' && t <= '2027-10-31') return 'deepavali'; return 'belanja'; };
export const rm = sen => `RM\u00a0${(sen / 100).toFixed(2)}`.replace(/\.00$/, '');
export const cleanText = (s, n) => String(s ?? '').replace(/[\u0000-\u001f\u007f<>]/g, ' ').replace(/https?:\/\/\S+|www\.\S+/gi, '').replace(/\s+/g, ' ').trim().slice(0, n);

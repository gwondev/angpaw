// Does AngPaw notice a rescuer who sends helpers to a sponsor drop, without punishing a truly charming animal? Uses the shipped code.
// Family packets (nobody gains by cheating there) teach each animal's real charm. Sponsor drops are then compared with that.
import { dealHand, pickOdds, learnPick, steeringTest, rng } from '../app/src/core.js'; import { writeFileSync } from 'node:fs';
const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2831853 * r());
function world(seed, { nR = 30, per = 2, spread = 0.55, fraud = 0, opens = 3000, base = 'family', charm = 0.25, choice = 'dealt' }) {
  const r = rng(seed), A = []; for (let i = 0; i < nR; i++) for (let k = 0; k < per; k++) A.push({ id: `a${i}_${k}`, rescuer: 'r' + i, species: r() < .5 ? 'cat' : 'dog', wait: .1 + .5 * r(), raised: 0, target: 1e12, open: true, since: 0, u: spread * gauss(r) });
  const U = new Map(A.map(a => [a.id, a.u])), ap = {}, n = {}, rows = []; let bad = 0, steered = 0, at = null, honest = 0, drops = 0;
  for (let t = 0; t < opens * 2; t++) {
    const drop = t % 2 === 1, hand = dealHand(A, r, { now: 1 }), ids = hand.map(a => a.id), helper = drop && r() < fraud, own = ids.findIndex(i => i.startsWith('a0_')); let c;
    if (helper && choice === 'open') c = 'a0_0'; else if (helper && own >= 0) c = ids[own]; else { const o = pickOdds(ids.map(i => U.get(i))); let u = r(), k = 0; while (k < 2 && (u -= o[k]) > 0) k++; c = ids[k]; }
    if (helper) { bad++; if (c.startsWith('a0_')) steered++; } if (choice === 'open') continue;
    const odds = base === 'flat' ? pickOdds([0, 0, 0]) : pickOdds(ids.map(i => ap[i] || 0));
    if (drop) { drops++; hand.forEach((a, k) => rows.push({ rescuer: a.rescuer, odds: odds[k], hit: a.id === c })); }
    if (base === 'everything' || (base === 'family' && !drop)) { Object.assign(ap, learnPick(i => ap[i] || 0, i => n[i] || 0, ids, c)); ids.forEach(i => (n[i] = (n[i] || 0) + 1)); }
    if (drop && drops % 100 === 0) { const f = steeringTest(rows, { charm }).filter(x => x.held); if (at === null && f.some(x => x.rescuer === 'r0')) at = drops; if (drops === opens) honest = f.filter(x => fraud === 0 || x.rescuer !== 'r0').length; }
  }
  return { at, honest, steered: bad ? steered / bad : 0 };
}
const out = {}, runs = 80, med = a => { const s = a.filter(x => x !== null).sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };
const conf = [['flat', .9], ['everything', .25], ['family', .15], ['family', .25], ['family', .4]];
for (const [base, charm] of conf) for (const fraud of [0, .1, .2, .4]) { const R = Array.from({ length: runs }, (_, i) => world(1000 + i, { fraud, base, charm })); out[`baseline=${base} allowance=${charm} helpers=${fraud}`] = { caught: fraud ? +(R.filter(x => x.at !== null).length / runs).toFixed(2) : null, dropOpensToCatch: fraud ? med(R.map(x => x.at)) : null, honestHeldPct: +(100 * R.reduce((s, x) => s + x.honest, 0) / (runs * (fraud ? 29 : 30))).toFixed(2), helperMoneySteered: fraud ? +(R.reduce((s, x) => s + x.steered, 0) / runs).toFixed(3) : null }; }
out['openers may choose any animal, helpers=0.2'] = { helperMoneySteered: +(Array.from({ length: runs }, (_, i) => world(1000 + i, { fraud: .2, choice: 'open' })).reduce((s, x) => s + x.steered, 0) / runs).toFixed(3) };
for (const [k, v] of Object.entries(out)) console.log(k.padEnd(52), JSON.stringify(v)); writeFileSync(new URL('./out/steering.json', import.meta.url), JSON.stringify(out, null, 1));

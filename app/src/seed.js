// Fictional demo rescues. Goals use SPCA Selangor's published clinic prices (cat spay/neuter RM 120, dog RM 180, vaccination RM 50).
import { hashSeed, rng } from './core.js';
export const RESCUERS = [['r1', 'Lorong Kucing Crew', 'Penang'], ['r2', 'Kak Ros', 'Shah Alam'], ['r3', 'Second Chance Paws', 'Ipoh'], ['r4', 'Uncle Raju', 'Klang'], ['r5', 'Pasar Malam Cats', 'Melaka'], ['r6', 'Bukit Dogs', 'Kuala Lumpur'], ['r7', 'Mei & Farid', 'Petaling Jaya'], ['r8', 'Taman Strays', 'Johor Bahru'], ['r9', 'Kampung Paws', 'Kuching'], ['r10', 'Aunty Lim', 'Seremban']];
const N = { neuter: ['Neutering', { cat: 12000, dog: 18000 }], jab: ['Vaccination', { cat: 5000, dog: 5000 }], food: ['30 days of food', { cat: 9000, dog: 15000 }], both: ['Neutering and vaccination', { cat: 17000, dog: 23000 }] };
// id, name, species, months, sex, line, need, rescuer, share already raised
const A = [
  ['oyen', 'Oyen', 'cat', 14, 'male', 'Runs the car park like he owns it. Sleeps in my helmet.', 'neuter', 'r1', .35], ['tompok', 'Tompok', 'cat', 30, 'female', 'Had four kittens behind the surau. All homed, now it is her turn.', 'neuter', 'r2', .62],
  ['kopi', 'Kopi', 'cat', 60, 'male', 'Old kopitiam cat. The shop closed, the cat stayed.', 'food', 'r3', .12], ['cendol', 'Cendol', 'cat', 4, 'female', 'Found in a drain after the storm. Purrs at strangers.', 'jab', 'r5', .2],
  ['milo', 'Milo', 'dog', 40, 'male', 'Waits at the same bus stop every morning. Nobody knows for whom.', 'both', 'r6', .28], ['bobby', 'Bobby', 'dog', 84, 'male', 'Greets every motorbike like an old friend.', 'food', 'r4', .08],
  ['putih', 'Putih', 'cat', 96, 'female', 'Deaf, calm, and sits on laptops.', 'food', 'r7', .05], ['kaya', 'Kaya', 'dog', 9, 'female', 'Afraid of brooms. Loves everyone else.', 'neuter', 'r8', .44],
  ['roti', 'Roti', 'dog', 24, 'male', 'Followed a morning jogger for five kilometres.', 'jab', 'r9', .5], ['comot', 'Comot', 'cat', 20, 'male', 'Face like spilled coffee, zero regrets.', 'neuter', 'r10', .18],
  ['belang', 'Belang', 'cat', 7, 'female', 'Climbs curtains. We are sorry.', 'both', 'r1', .3], ['teh', 'Teh Tarik', 'dog', 60, 'female', 'Retired guard dog. Now guards the sofa.', 'both', 'r6', .15],
  ['manis', 'Manis', 'cat', 48, 'female', 'Diabetic and dignified.', 'food', 'r2', .22], ['laksa', 'Laksa', 'cat', 2, 'male', 'Bottle-fed every three hours. Loud.', 'jab', 'r5', .7],
  ['durian', 'Durian', 'dog', 30, 'male', 'Spiky outside, custard inside.', 'neuter', 'r4', .1], ['satay', 'Satay', 'dog', 11, 'male', 'Stole one chicken, never forgotten.', 'neuter', 'r8', .26],
  ['bulan', 'Bulan', 'cat', 72, 'female', 'Only comes out at night. Worth staying up for.', 'neuter', 'r3', .09], ['lucky', 'Lucky', 'dog', 120, 'male', 'Twelve homes said maybe. He is still smiling.', 'food', 'r10', .04],
];
export async function seedDemo(S, { photos = {}, wait = {}, now = Date.now() } = {}) {
  if (await S.get('animal', 'oyen')) return;
  const r = rng(hashSeed('seed')), rows = [], docs = RESCUERS.map(([id, name, area]) => ({ t: 'rescuer', id, d: { name, area, checked: true, held: false } }));
  for (const [id, name, species, months, sex, line, k, rescuer, got] of A) {
    const [need, price] = N[k], target = price[species];
    docs.push({ t: 'animal', id, d: { name, species, months, sex, line, need, target, rescuer, photo: photos[id] || '', wait: wait[id] ?? 0.3, since: now - Math.floor((10 + r() * 90) * 864e5) } });
    rows.push({ key: 'seed:' + id, from: 'payer:seed', to: 'need:' + id, sen: Math.round((target * got) / 50) * 50, memo: 'Earlier gifts (demo)' });
  }
  await S.settle(docs, rows);   // all or nothing, so two servers starting together cannot seed twice
}
export const DEMO_IDS = A.map(a => a[0]), DEMO = A;

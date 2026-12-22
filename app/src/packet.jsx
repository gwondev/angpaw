// The money packet: a drawing with the visitor's own pet holding on to the rim.
import { h } from 'preact'; import { useMemo } from 'preact/hooks'; import { t } from './lang.js';
export const LOOK = {
  belanja: { front: '#C81E32', back: '#8E1022', trim: '#FFC629', ink: '#FFE9B0' },
  cny: { front: '#C4122B', back: '#870A1B', trim: '#FFC629', ink: '#FFE3A0' },
  raya: { front: '#12804F', back: '#0A5433', trim: '#FFD34D', ink: '#E9F7C8' },
  deepavali: { front: '#6A2A8C', back: '#45175F', trim: '#FF9F1C', ink: '#FFE1B8' },
  birthday: { front: '#1F63B5', back: '#123F78', trim: '#FFD34D', ink: '#DFF0FF' },
};
const flower = (x, y, r, f, c) => <g transform={`translate(${x} ${y})`}>{[0, 72, 144, 216, 288].map(a => <ellipse rx={r * .46} ry={r * .62} cy={-r * .62} transform={`rotate(${a})`} fill={f} />)}<circle r={r * .3} fill={c} /></g>;
export function Motif({ o, id, c }) {
  const p = { id, patternUnits: 'userSpaceOnUse' };
  if (o === 'cny') return <pattern {...p} width="64" height="64">{flower(16, 18, 9, c, '#C4122B')}{flower(48, 50, 6.5, c, '#C4122B')}<path d="M40 14c5-6 13-5 15 1M8 48c5-6 13-5 15 1" stroke={c} stroke-width="2" fill="none" stroke-linecap="round" /></pattern>;
  if (o === 'raya') return <pattern {...p} width="36" height="36" patternTransform="rotate(45)"><rect x="2" y="2" width="14" height="32" rx="2" fill={c} opacity=".55" /><rect x="20" y="2" width="14" height="14" rx="2" fill={c} /><rect x="20" y="20" width="14" height="14" rx="2" fill={c} opacity=".3" /></pattern>;
  if (o === 'deepavali') return <pattern {...p} width="60" height="60"><g fill="none" stroke={c} stroke-width="2.4">{[0, 45, 90, 135].map(a => <ellipse cx="30" cy="30" rx="24" ry="9" transform={`rotate(${a} 30 30)`} />)}</g><circle cx="30" cy="30" r="3.4" fill={c} />{[[0, 0], [60, 0], [0, 60], [60, 60]].map(([x, y]) => <circle cx={x} cy={y} r="4" fill={c} />)}</pattern>;
  if (o === 'birthday') return <pattern {...p} width="56" height="56"><g stroke={c} stroke-width="4" stroke-linecap="round"><path d="M8 12l6 8M40 8l9 1M26 34l-3 9M46 42l5 6" /></g><circle cx="30" cy="18" r="3" fill={c} /><circle cx="8" cy="42" r="3" fill={c} /></pattern>;
  return <pattern {...p} width="48" height="48"><g fill={c}><path d="M24 2c5 6 5 12 0 18-5-6-5-12 0-18zM24 28c5 6 5 12 0 18-5-6-5-12 0-18zM2 24c6-5 12-5 18 0-6 5-12 5-18 0zM28 24c6-5 12-5 18 0-6 5-12 5-18 0z" /><circle cx="24" cy="24" r="2.6" /><circle r="3" /><circle cx="48" r="3" /><circle cy="48" r="3" /><circle cx="48" cy="48" r="3" /></g></pattern>;
}
export const Paw = ({ x = 0, y = 0, s = 1, fill }) => <g transform={`translate(${x} ${y}) scale(${s})`} fill={fill}><ellipse cx="0" cy="7" rx="10.5" ry="8.6" /><ellipse cx="-11" cy="-4" rx="4.2" ry="5.8" transform="rotate(-24 -11 -4)" /><ellipse cx="-4.2" cy="-10" rx="4.2" ry="6" transform="rotate(-8 -4.2 -10)" /><ellipse cx="4.2" cy="-10" rx="4.2" ry="6" transform="rotate(8 4.2 -10)" /><ellipse cx="11" cy="-4" rx="4.2" ry="5.8" transform="rotate(24 11 -4)" /></g>;
export function Wear({ o, x, y, w }) { // props sit on the head box the model found
  const s = w / 100;
  if (o === 'cny') return <g transform={`translate(${x} ${y + 12 * s}) scale(${s})`} stroke-linejoin="round" stroke-linecap="round">{[-1, 1].map(f => <g transform={`scale(${f} 1)`}><path d="M8 6C6-22 20-46 50-48c17-1 27 11 22 25-3 8-13 8-14 0-1-7-9-7-13-2-6 7-8 16-8 27-8 8-21 8-29-2z" fill="#F0DCAE" stroke="#fff" stroke-width="9" paint-order="stroke" /><path d="M8 6C6-22 20-46 50-48c17-1 27 11 22 25-3 8-13 8-14 0-1-7-9-7-13-2-6 7-8 16-8 27-8 8-21 8-29-2z" fill="#E3C68A" /><path d="M11-8l26 5M17-25l23 12M31-40l14 18M50-46l3 21M66-39l-7 14" stroke="#B98F42" stroke-width="4" fill="none" /></g>)}<path d="M-24 8Q0 18 24 8" stroke="#fff" stroke-width="13" fill="none" /><path d="M-24 8Q0 18 24 8" stroke="#C4122B" stroke-width="7" fill="none" /><circle cy="14" r="10" fill="#FFC629" stroke="#fff" stroke-width="4" /><path d="M-3.500 14h7M0 10.500v7" stroke="#B97F00" stroke-width="2.500" /></g>;
  if (o === 'birthday') return <g transform={`translate(${x} ${y + 10 * s}) scale(${s}) rotate(-7)`}><path d="M-32 6L0-82 32 6C12 14-12 14-32 6z" fill="#FF6B81" stroke="#fff" stroke-width="6" stroke-linejoin="round" /><path d="M-23-16l40-12M-13-44l20-7" stroke="#fff" stroke-width="7" /><circle cy="-84" r="11" fill="#FFD34D" stroke="#fff" stroke-width="5" /></g>;
  if (o === 'belanja') return <g transform={`translate(${x} ${y + 5 * Math.min(1.1, s)}) scale(${Math.min(1.1, s)})`}><path d="M-27-42h48l-5 38c-1 7-6 10-12 10h-14c-6 0-11-3-12-10z" fill="#fff" stroke="#fff" stroke-width="9" stroke-linejoin="round" /><path d="M20-34c18-3 20 20-4 21" fill="none" stroke="#fff" stroke-width="12" /><path d="M20-34c18-3 20 20-4 21" fill="none" stroke="#1D7A63" stroke-width="5" /><path d="M-27-42h48l-5 38c-1 7-6 10-12 10h-14c-6 0-11-3-12-10z" fill="#F6FBF8" /><path d="M-26-37h46l-1 7h-44z" fill="#6B3A1E" /><path d="M-14-52c-5-6 5-9 0-16M4-52c-5-6 5-9 0-16" stroke="#fff" stroke-width="4" stroke-linecap="round" fill="none" opacity=".85" /><g fill="#1D7A63"><circle cx="-14" cy="-12" r="4" /><circle cx="-3" cy="-9" r="4" /><circle cx="8" cy="-12" r="4" /></g></g>;
  return null;
}
// Where the sticker goes: the head is centred over the rim, and the props sit on the head box the model found. RIM is the edge of the pocket.
export const RIM = 214;
export function place({ w, h: H, head, fur }) {
  const hw = Math.max(.12, head.w), want = 134, k = Math.max(230 / Math.max(w, H) * .55, Math.min(want / (hw * w), 300 / w * 1.35)), W = w * k, T = H * k; let y = 146 - (head.y + head.h / 2) * T; if (y + T < RIM + 26) y = RIM + 26 - T;
  return { x: 160 - (head.x + head.w / 2) * W, y, w: W, h: T, wear: { x: 160, y: Math.max(66, y + head.y * T + 4), w: Math.min(150, head.w * W) }, fur: `rgb(${fur.map(v => Math.min(255, Math.round(v * 1.04))).join(',')})` };
}
export const Garland = () => <g>{Array.from({ length: 15 }, (_, i) => { const a = i / 14; return <circle cx={76 + 168 * a} cy={RIM - 26 + 40 * Math.sin(a * Math.PI)} r="11" fill={i % 2 ? '#FF9F1C' : '#FFD23F'} stroke="#fff" stroke-width="2.500" />; })}</g>;
export const Hand = ({ x, fur }) => <g transform={`translate(${x} ${RIM - 3})`}><path d="M-19-8C-19-22 19-22 19-8V13C19 25-19 25-19 13z" fill={fur} stroke="#fff" stroke-width="5" /><path d="M-19-8C-19-22 19-22 19-8V13C19 25-19 25-19 13z" fill={fur} /><path d="M-6 20V9M6 20V9" stroke="rgba(0,0,0,.38)" stroke-width="2.600" stroke-linecap="round" /></g>;
export function Packet({ occasion = 'belanja', sticker, from, pet, amount, mood = 'peek', coin, peek, onTap, label }) {
  const L = LOOK[occasion], name = from ? t('From {a}', { a: (from === 'A friend' ? t('a friend') : from) + (pet ? ` & ${pet}` : '') }) : 'AngPaw', sum = String(coin ?? '').replace(/^RM\s*/, ''), uid = useMemo(() => 'm' + Math.random().toString(36).slice(2, 8), []);
  let img = null, wear = null, fur = '#E9C9A0', garland = null;
  if (sticker) {
    const q = place(sticker); img = <g clip-path={`url(#${uid}p)`}><image href={sticker.url} x={q.x} y={q.y} width={q.w} height={q.h} preserveAspectRatio="none" /></g>; wear = <Wear o={occasion} {...q.wear} />; fur = q.fur;
    if (occasion === 'deepavali') garland = <Garland />;
  }
  const hand = x => <Hand x={x} fur={fur} />;
  return (
    <svg class={'packet ' + mood} viewBox="0 0 320 440" role={onTap ? 'button' : 'img'} tabindex={onTap ? 0 : undefined} aria-label={label || t('Money packet from {a}', { a: from || t('a friend') })} onClick={onTap} onKeyDown={onTap && (e => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onTap(e)))}>
      <defs><Motif o={occasion} id={uid} c={L.trim} /><clipPath id={uid + 'p'}><rect x="25" y="-120" width="270" height="420" /></clipPath><clipPath id={uid + 'f'}><path d={`M22 ${RIM}Q160 ${RIM + 34} 298 ${RIM}V404Q298 424 278 424H42Q22 424 22 404z`} /></clipPath></defs>
      <path d={`M22 ${RIM + 40}V150Q22 128 44 122L150 62Q160 56 170 62L276 122Q298 128 298 150V${RIM + 40}z`} fill={L.back} /><path d="M40 146L152 82Q160 78 168 82L280 146" fill="none" stroke={L.trim} stroke-width="2" opacity=".55" />
      <g class="pet">{!sticker && peek && coin == null && <g><circle cx="160" cy="196" r="66" fill="#D99A00" /><circle cx="160" cy="190" r="66" fill="#FFC629" /><circle cx="160" cy="190" r="54" fill="none" stroke="#D99A00" stroke-width="3" /><text x="160" y="186" text-anchor="middle" class="cointext" fill="#6B3A00">{peek}</text></g>}{!sticker && !peek && !coin && <path d="M92 236C78 196 84 158 92 112C94 100 104 99 111 107L132 130C150 124 170 124 188 130L209 107C216 99 226 100 228 112C236 158 242 196 228 236z" fill={L.front} opacity=".5" stroke={L.trim} stroke-width="3" stroke-dasharray="7 8" stroke-linejoin="round" />}{img}{garland}{wear}</g>
      
      <g clip-path={`url(#${uid}f)`}><rect x="22" y="190" width="276" height="240" fill={L.front} /><rect x="22" y="190" width="276" height="240" fill={`url(#${uid})`} opacity=".2" /></g>
      <path d={`M22 ${RIM}Q160 ${RIM + 34} 298 ${RIM}`} fill="none" stroke={L.trim} stroke-width="5" />
      <circle cx="160" cy="312" r="44" fill={L.front} stroke={L.trim} stroke-width="4" /><circle cx="160" cy="312" r="36" fill="none" stroke={L.trim} stroke-width="1.500" /><Paw x={160} y={314} s={1.7} fill={L.trim} />
      <text x="160" y="388" text-anchor="middle" class="ptext" style={{ fontSize: Math.min(21, 432 / (name.length || 1)) + 'px' }} fill={L.ink}>{name}</text>
      {amount != null && <text x="160" y="410" text-anchor="middle" class="psub" fill={L.ink}>{amount}</text>}
      {sticker && mood !== 'plain' && <g class="hands">{hand(coin == null ? 86 : 108)}{hand(coin == null ? 234 : 212)}</g>}
      {coin != null && <g class="coin"><g transform={`translate(160 ${sticker ? RIM + 12 : 150})`}><circle r="43" fill="#C98A00" cy="4" /><circle r="43" fill="#FFC629" stroke="#fff" stroke-width="3" /><circle r="35" fill="none" stroke="#D99A00" stroke-width="2.500" /><text y="-11" text-anchor="middle" class="coinrm" fill="#6B3A00">RM</text><text y="13" text-anchor="middle" class="cointext" style={{ fontSize: Math.min(26, 104 / sum.length) + 'px' }} fill="#6B3A00">{sum}</text></g></g>}
    </svg>);
}

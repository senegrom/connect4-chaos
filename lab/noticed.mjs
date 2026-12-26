// If the solver gave one wrong value at one handoff position, would the replay notice? For every handoff and both wrong
// values. The replay's own rule: an opponent's position is worth its worst reply, and every stored outcome and the root
// must be exactly what comes up. usage: node lab/noticed.mjs 7x6:2
import { createGeometry, replayPerfectClassicPolicy } from '../scripts/lab-replay.mjs';
import { load } from './common.mjs';
import { createPageSolver } from './page-solver.mjs';

const [name, bits = '12'] = process.argv.slice(2);
const { policy } = load(name);
const geometry = createGeometry(policy.rows, policy.columns, policy.connect);
const page = createPageSolver(geometry, { tableBits: Number(bits), way: 'kernel' });
const values = new Map();
const keyOf = ({ current, mask }) => current + mask;
replayPerfectClassicPolicy(policy, { makeExact: () => ({ counts: page.counts, solve(position) { const value = page.solve(position); values.set(keyOf(position), value); return value; } }) });

// The walk again, for the parents of each handoff: positions with the opponent to move, and the worst and second worst of their replies.
const mirror = (bits) => {
  let out = 0n;
  for (let column = 0; column < geometry.columns; column += 1) out |= ((bits >> BigInt(column * geometry.stride)) & geometry.columnWithSentinel) << BigInt((geometry.columns - 1 - column) * geometry.stride);
  return out;
};
const canonical = ({ current, mask, moves }) => {
  const a = current + mask; const mc = mirror(current); const mm = mirror(mask); const b = mc + mm;
  return a <= b ? { key: a, position: { current, mask, moves } } : { key: b, position: { current: mc, mask: mm, moves } };
};
const wins = (bits) => geometry.directions.some((direction) => {
  let run = bits;
  for (let offset = 1; offset < geometry.connect && run !== 0n; offset += 1) run &= bits >> BigInt(offset * direction);
  return run !== 0n;
});
const drop = (position, column) => (position.mask + geometry.bottomMasks[column]) & geometry.columnMasks[column];
const play = ({ current, mask, moves }, move) => ({ current: current ^ mask, mask: mask | move, moves: moves + 1 });
const known = new Map();
const parents = new Map();
const full = (mask) => ((mask + geometry.bottomMask) & geometry.boardMask) === 0n;
const walk = (raw, mine) => {
  const { key, position } = canonical(raw);
  const id = mine ? key | (1n << 63n) : key;
  const before = known.get(id);
  if (before !== undefined) return before;
  let value;
  if (mine && geometry.cellCount - position.moves <= policy.handoffRemaining) value = values.get(key);
  else if (mine) {
    const move = drop(position, Math.log2(policy.lookupKey(key).moveMask));
    if (wins(position.current | move)) value = 1;
    else { const next = play(position, move); value = full(next.mask) ? 0 : walk(next, false); }
  } else {
    const replies = [];
    for (let column = 0; column < geometry.columns; column += 1) {
      const move = drop(position, column);
      if (move === 0n) continue;
      if (wins(position.current | move)) { replies.push([-1, null]); continue; }
      const next = play(position, move);
      if (full(next.mask)) { replies.push([0, null]); continue; }
      const childKey = canonical(next).key;
      replies.push([walk(next, true), geometry.cellCount - next.moves <= policy.handoffRemaining ? childKey : null]);
    }
    value = Math.min(...replies.map(([v]) => v));
    for (const child of new Set(replies.map(([, k]) => k).filter((k) => k !== null))) {
      const others = Math.min(2, ...replies.filter(([, k]) => k !== child).map(([v]) => v));
      const list = parents.get(child) ?? [];
      list.push([others, value]);
      parents.set(child, list);
    }
  }
  known.set(id, value);
  return value;
};
const root = walk({ current: 0n, mask: 0n, moves: 0 }, policy.role === 1);
const seen = { better: [0, 0], worse: [0, 0] };
for (const [key, value] of values) {
  for (const wrong of [-1, 0, 1]) {
    if (wrong === value) continue;
    const kind = wrong > value ? 'better' : 'worse';
    seen[kind][1] += 1;
    if ((parents.get(key) ?? []).some(([others, now]) => Math.min(others, wrong) !== now)) seen[kind][0] += 1;
  }
}
const share = ([a, b]) => `${a} of ${b} (${(100 * a / Math.max(b, 1)).toFixed(1)} %)`;
console.log(`${name}: root ${root}, ${values.size} handoffs; one value too good would be noticed at ${share(seen.better)}, one too bad at ${share(seen.worse)}`);

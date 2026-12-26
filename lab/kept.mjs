// How many positions the page's algorithm visits per handoff if its table and its learned order are kept from one
// handoff to the next, and if it is asked for the value alone. Its JavaScript predecessor (tests/reference/) can be
// called that way without changing it. usage: node lab/kept.mjs 7x6:2 HANDOFFS BITS SKIP
import { readFileSync, writeFileSync } from 'node:fs';
import { createExactSolver, createGeometry, replayPerfectClassicPolicy } from '../scripts/lab-replay.mjs';
import { load } from './common.mjs';
import { createPageSolver } from './page-solver.mjs';

const reference = new URL('../tests/reference/classic-solver.js', import.meta.url);
const copy = new URL('../tests/reference/lab-classic-solver.mjs', import.meta.url);
const text = readFileSync(reference, 'utf8');
if (text.split('class ExactClassicSearch').length !== 2) throw new Error('class');
writeFileSync(copy, text.replace('class ExactClassicSearch', 'export class ExactClassicSearch'));
const { ExactClassicSearch } = await import(copy);

const [name, count = '4000', bits = '22', skip = '0'] = process.argv.slice(2);
const { policy } = load(name);
const geometry = createGeometry(policy.rows, policy.columns, policy.connect);
const enough = new Error('enough');
const positions = [];
const page = createPageSolver(geometry, { tableBits: 16, way: 'kernel' });
let seen = 0;
let values = [];
try {
  replayPerfectClassicPolicy(policy, { makeExact: () => ({ counts: page.counts, solve(position) {
    const value = page.solve(position);
    seen += 1;
    if (seen > Number(skip)) { positions.push(position); values.push(value); }
    if (positions.length === Number(count)) throw enough;
    return value;
  } }) });
} catch (error) { if (error !== enough) throw error; }

const show = (label, nodes, ms, wrong) => console.log(`${name} ${label}: ${Math.round(nodes / positions.length)} positions per handoff, ${(ms * 1e6 / nodes).toFixed(0)} ns each, ${wrong} other values`);
const run = (label, solve, nodes) => {
  const start = performance.now();
  let wrong = 0;
  positions.forEach((position, i) => { if (solve(position) + 0 !== values[i]) wrong += 1; });
  show(label, nodes(), performance.now() - start, wrong);
};
console.log(`${name}: ${positions.length} handoffs in a row after ${skip}, table bits ${bits}`);
const own = createExactSolver(geometry, { tableBits: Number(bits) });
run('the replay\'s own solver, table kept', (p) => own.solve(p), () => own.counts.nodes);
let nodes = 0;
run('the replay\'s own solver, 16 bits, new table each time', (p) => { const s = createExactSolver(geometry, { tableBits: 16 }); const v = s.solve(p); nodes += s.counts.nodes; return v; }, () => nodes);
const fresh = createPageSolver(geometry, { tableBits: 16, way: 'kernel' });
run('the page\'s solver, 16 bits, new table each time', (p) => fresh.solve(p), () => fresh.counts.nodes);
const some = positions.slice(0, 200);
let same = 0;
let more = 0;
for (const p of some) {
  const a = new ExactClassicSearch(geometry, { tableBits: 16, maximumNodes: Infinity });
  a.root(p);
  const b = createPageSolver(geometry, { tableBits: 16, way: 'kernel' });
  b.solve(p);
  if (a.nodes === b.counts.nodes) same += 1;
  more += b.counts.nodes / Math.max(a.nodes, 1);
}
console.log(`  its predecessor visits exactly as many on ${same} of ${some.length}; on average the page's ${(more / some.length).toFixed(2)} times as many`);
const keptRoot = new ExactClassicSearch(geometry, { tableBits: Number(bits), maximumNodes: Infinity });
run('the page\'s algorithm, table kept, move and value', (p) => keptRoot.root(p).outcome, () => keptRoot.nodes);
const keptValue = new ExactClassicSearch(geometry, { tableBits: Number(bits), maximumNodes: Infinity });
run('the page\'s algorithm, table kept, value alone', (p) => keptValue.solve(p), () => keptValue.nodes);

// Positions and time of the replay's own solver, as it is and with a better order, on handoffs in the order of the walk.
// usage: node lab/order.mjs 7x6:2 HANDOFFS BITS
import { readFileSync, writeFileSync } from 'node:fs';
import { load } from './common.mjs';
import { orderedSource } from './order-patch.mjs';
import { createPageSolver } from './page-solver.mjs';

const source = readFileSync('scripts/perfect-classic-policy.mjs', 'utf8');
const [name, count = '3000', bitList = '22', ways = 'as it is,learn,fresh,halve,threats,both'] = process.argv.slice(2);
const { createGeometry, createExactSolver, replayPerfectClassicPolicy } = await import('../scripts/lab-replay.mjs');
const makers = { 'as it is': createExactSolver };
for (const way of ways.split(',').filter((name) => name !== 'as it is')) {
  writeFileSync(`scripts/lab-order-${way}.mjs`, orderedSource(source, way));
  makers[way] = (await import(`../scripts/lab-order-${way}.mjs`)).createExactSolver;
}
const { policy } = load(name);
const geometry = createGeometry(policy.rows, policy.columns, policy.connect);
const page = createPageSolver(geometry, { tableBits: 16, way: 'kernel' });
const positions = [];
const values = [];
const enough = new Error('enough');
try {
  replayPerfectClassicPolicy(policy, { makeExact: () => ({ counts: page.counts, solve(position) {
    const value = page.solve(position);
    positions.push(position); values.push(value);
    if (positions.length === Number(count)) throw enough;
    return value;
  } }) });
} catch (error) { if (error !== enough) throw error; }
for (const bits of bitList.split(',').map(Number)) {
  for (const way of ways.split(',')) {
    const solver = makers[way](geometry, { tableBits: bits });
    const start = performance.now();
    let wrong = 0;
    for (let i = 0; i < positions.length; i += 1) if (solver.solve(positions[i]) !== values[i]) wrong += 1;
    const took = performance.now() - start;
    console.log(`${name} first ${positions.length}, bits ${bits}, ${way}: ${(took / 1000).toFixed(2)} s, ${Math.round(solver.counts.nodes / positions.length)} positions per handoff, ${(took * 1e6 / solver.counts.nodes).toFixed(0)} ns each, ${wrong} other values`);
  }
}

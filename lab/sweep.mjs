// The same handoff positions, in the order of the walk, for the replay's own solver and the page's, at several table sizes.
// usage: node lab/sweep.mjs 7x6:2 FIRST SAMPLE JSBITS PAGEBITS
import { createExactSolver, createGeometry, replayPerfectClassicPolicy } from '../scripts/lab-replay.mjs';
import { load, memory, seconds } from './common.mjs';
import { createPageSolver } from './page-solver.mjs';

const [name, first = '40000', sample = '2000', jsBits = '14,16,18,20,22', pageBits = '8,10,12,14,16,18,20,22', collectBits = '14'] = process.argv.slice(2);
const { policy } = load(name);
const geometry = createGeometry(policy.rows, policy.columns, policy.connect);
const positions = [];
const values = [];
const collector = createPageSolver(geometry, { tableBits: Number(collectBits), way: 'kernel' });
let solving = 0;
const start = performance.now();
replayPerfectClassicPolicy(policy, {
  makeExact: () => ({
    counts: collector.counts,
    solve(position) {
      const begun = performance.now();
      const value = collector.solve(position);
      solving += performance.now() - begun;
      positions.push(position);
      values.push(value);
      return value;
    },
  }),
});
const total = performance.now() - start;
console.log(JSON.stringify({ policy: name, whole: 'page kernel', bits: Number(collectBits), handoffs: positions.length, replaySeconds: seconds(total), solverSeconds: seconds(solving),
  walkSeconds: seconds(total - solving), nodesPerHandoff: Math.round(collector.counts.nodes / positions.length), usPerHandoff: +(solving * 1e3 / positions.length).toFixed(1), ...memory() }));
const tally = { '-1': 0, 0: 0, 1: 0 };
for (const value of values) tally[value] += 1;
console.log('values of the handoffs', JSON.stringify(tally));

const chunk = Math.min(Number(first), positions.length);
for (const bits of jsBits.split(',').filter(Boolean).map(Number)) {
  const solver = createExactSolver(geometry, { tableBits: bits });
  let wrong = 0;
  const begun = performance.now();
  for (let i = 0; i < chunk; i += 1) if (solver.solve(positions[i]) !== values[i]) wrong += 1;
  const took = performance.now() - begun;
  console.log(`js   ${name} bits ${String(bits).padStart(2)} first ${chunk}: ${(took / 1000).toFixed(2)} s, ${(took * 1e3 / chunk).toFixed(1)} us each, ${Math.round(solver.counts.nodes / chunk)} nodes each, ${(took * 1e6 / solver.counts.nodes).toFixed(1)} ns per node, ${wrong} other values`);
}
const picked = [];
const step = Math.max(1, Math.floor(positions.length / Number(sample)));
for (let i = 0; i < positions.length; i += step) picked.push(i);
for (const way of ['kernel', 'page']) {
  for (const bits of pageBits.split(',').filter(Boolean).map(Number)) {
    if (way === 'page' && ![12, 14, 22].includes(bits)) continue;
    const solver = createPageSolver(geometry, { tableBits: bits, way });
    let wrong = 0;
    const begun = performance.now();
    for (const i of picked) if (solver.solve(positions[i]) !== values[i]) wrong += 1;
    const took = performance.now() - begun;
    console.log(`${way.padEnd(6)} ${name} bits ${String(bits).padStart(2)} sample ${picked.length}: ${(took * 1e3 / picked.length).toFixed(1)} us each, ${Math.round(solver.counts.nodes / picked.length)} nodes each, ${(took * 1e6 / solver.counts.nodes).toFixed(1)} ns per node, all would take ${(took / picked.length * positions.length / 1000).toFixed(1)} s, ${wrong} other values`);
  }
}

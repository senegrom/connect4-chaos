// How the time of one replay divides: reading, hashing, decoding, the solver, and the walk around it.
// usage: node lab/split.mjs 7x6:2 [js|page|kernel] [table bits]
import { createExactSolver, replayPerfectClassicPolicy } from '../scripts/lab-replay.mjs';
import { load, memory, seconds } from './common.mjs';
import { createPageSolver } from './page-solver.mjs';

const [name, which = 'js', bits = '22'] = process.argv.slice(2);
const { policy, ms } = load(name);
let solving = 0;
let longest = 0;
const makeExact = (geometry, options) => {
  const inner = which === 'js' ? createExactSolver(geometry, options) : createPageSolver(geometry, { ...options, way: which });
  return {
    counts: inner.counts,
    solve(position) {
      const start = performance.now();
      const value = inner.solve(position);
      const took = performance.now() - start;
      solving += took;
      if (took > longest) longest = took;
      return value;
    },
  };
};
const start = performance.now();
const record = replayPerfectClassicPolicy(policy, { makeExact, exactTableBits: Number(bits) });
const total = performance.now() - start;
console.log(JSON.stringify({
  policy: name, solver: which, tableBits: Number(bits), readMs: +ms.read.toFixed(2), hashMs: +ms.hash.toFixed(2), decodeMs: +ms.decode.toFixed(2),
  replaySeconds: seconds(total), solverSeconds: seconds(solving), walkSeconds: seconds(total - solving), solverShare: +(solving / total).toFixed(4),
  longestSolveMs: +longest.toFixed(2), closure: record.closureStates, handoffs: record.handoffStates, nodes: record.exactNodes,
  nodesPerHandoff: Math.round(record.exactNodes / record.handoffStates), nsPerNode: +(solving * 1e6 / record.exactNodes).toFixed(1),
  usPerHandoff: +(solving * 1e3 / record.handoffStates).toFixed(1), rootValue: record.rootValue, ...memory(),
}));

// The replay's own JavaScript solver on all handoffs of the largest policy, by one process and by several, each with its
// own table and its own stretch of the walk. usage: node lab/quarters.mjs 7x6:2 4 22
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { createExactSolver, createGeometry, replayPerfectClassicPolicy } from '../scripts/lab-replay.mjs';
import { load, seconds } from './common.mjs';

if (!isMainThread) {
  const { rows, columns, connect, bits, currents, masks, moves } = workerData;
  const solver = createExactSolver(createGeometry(rows, columns, connect), { tableBits: bits });
  const start = performance.now();
  let sum = 0;
  for (let i = 0; i < moves.length; i += 1) sum += solver.solve({ current: currents[i], mask: masks[i], moves: moves[i] });
  parentPort.postMessage({ sum, nodes: solver.counts.nodes, took: performance.now() - start });
} else {
  const [name, workers = '4', bits = '22'] = process.argv.slice(2);
  const { createPageSolver } = await import('./page-solver.mjs');
  const { policy } = load(name);
  const geometry = createGeometry(policy.rows, policy.columns, policy.connect);
  const page = createPageSolver(geometry, { tableBits: 16, way: 'kernel' });
  const positions = [];
  let expected = 0;
  replayPerfectClassicPolicy(policy, { makeExact: () => ({ counts: page.counts, solve(position) { positions.push(position); const value = page.solve(position); expected += value; return value; } }) });
  for (const count of [Number(workers)]) {
    const start = performance.now();
    const size = Math.ceil(positions.length / count);
    const results = await Promise.all(Array.from({ length: count }, (_, i) => new Promise((resolve, reject) => {
      const part = positions.slice(i * size, (i + 1) * size);
      new Worker(new URL(import.meta.url), { workerData: { rows: policy.rows, columns: policy.columns, connect: policy.connect, bits: Number(bits),
        currents: BigUint64Array.from(part, (p) => p.current), masks: BigUint64Array.from(part, (p) => p.mask), moves: Uint8Array.from(part, (p) => p.moves) } })
        .once('message', resolve).once('error', reject);
    })));
    const sum = results.reduce((a, r) => a + r.sum, 0);
    console.log(`${name} by ${count} threads, bits ${bits}: ${seconds(performance.now() - start)} s, ${results.reduce((a, r) => a + r.nodes, 0).toLocaleString()} nodes, longest part ${seconds(Math.max(...results.map((r) => r.took)))} s, values ${sum === expected ? 'agree' : 'DIFFER'}`);
  }
}

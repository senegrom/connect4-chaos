// Where the time of a Neural move goes, with the real network and the page's own search and runtime, under Node.
//   node lab/split.mjs <threads> <simulations>x<batch>:<moves>[,...] <recording.json|-> [rules, as chaos-6x7]
// What the network answered is written down, so that lab/alone.mjs can run the same searches without it.
import { writeFileSync } from 'node:fs';
import { assetUrls, startBackend, simulationsFor } from '../src/neural-runtime.js';
import { chooseMove } from '../src/ai.js';
import { legalActions } from '../src/engine.js';
import { readModelBytes } from '../scripts/model-source.mjs';
import { RULES, clock, mean, ms, mulberry, now, playRounds, sum, timedMove, watchTimers } from './common.mjs';

const [threads, plan, recording, ...only] = process.argv.slice(2);
// The page's build cannot start threads under Node. The package's own build for Node can, and with one thread both take the same time (lab/runtimes.mjs).
const urls = assetUrls();
const ort = await import(threads === '1' ? urls.runtime : 'onnxruntime-web');
if (threads === '1') ort.env.wasm.wasmPaths = urls.base;
ort.env.wasm.numThreads = Number(threads);
let bytes = await readModelBytes({ allowDownload: true });
const network = await startBackend(ort, bytes, 'wasm');
bytes = null;

const { session } = network;
const run = session.run.bind(session);
session.run = async (...inputs) => {
  const from = now();
  const outputs = await run(...inputs);
  clock.run += now() - from;
  clock.runs += 1;
  return outputs;
};

watchTimers();
console.log(`threads ${ort.env.wasm.numThreads}, one position ${ms(network.perEvaluation)} ms, the page would plan ${simulationsFor(network)} simulations`);
const written = [];
for (const part of plan.split(',')) {
  const [, simulations, batch, moves] = part.match(/^(\d+)x(\d+):(\d+)$/).map(Number);
  for (const rules of RULES) {
    if (only.length > 0 && !only.includes(rules.name.replace(' ', '-'))) continue;
    const random = mulberry(1000 + rules.rows + (rules.chaosMode ? 1 : 0));
    const rows = [];
    await playRounds(rules, moves, (position, ply) => {
      // Two plies at random, then Medium.
      if (ply < 3) { const actions = legalActions(position.board, position.chaosMode); return actions[Math.floor(random() * actions.length)]; }
      return chooseMove(position, { difficulty: 'medium', aiPlayer: position.currentPlayer }).action;
    }, async (position, before, memory, where) => {
      const outputs = [];
      const made = await timedMove(position, memory, {
        simulations, batch,
        answer: async (items) => {
          const given = await network.evaluateMany(items.map((item) => ({ ...item, connect: position.connect, chaosMode: position.chaosMode })));
          outputs.push(...given);
          return given;
        },
      });
      rows.push(made);
      written.push({
        rules: rules.name, simulations, batch, ...where, position,
        // Which outputs of the move before were still in memory.
        before: [...before].map(([key, output]) => [key, plain(output)]),
        asked: made.asked, outputs: outputs.map(plain),
        visits: made.result.visits, evaluations: made.result.evaluations, action: made.action,
      });
      return made.action;
    });
    const share = (name) => `${ms(mean(rows.map((row) => row[name])))} (${(100 * sum(rows.map((row) => row[name])) / sum(rows.map((row) => row.total))).toFixed(2)}%)`;
    for (const row of rows) row.planes = row.evaluate - row.run;
    console.log(`T${threads} ${rules.name.padEnd(13)} ${simulations} in ${batch}s, ${rows.length} moves: a move ${ms(mean(rows.map((row) => row.total)))} ms = network ${share('run')}`
      + ` + planes and tensors ${share('planes')} + waiting for its timer ${share('timer')} + search ${share('search')}`
      + ` | calls ${mean(rows.map((row) => row.calls)).toFixed(1)}, positions ${mean(rows.map((row) => row.positions)).toFixed(1)}, rounds ${mean(rows.map((row) => row.timers)).toFixed(1)}`
      + ` | search of each move: ${rows.map((row) => row.search.toFixed(1)).join(' ')}`);
  }
}
if (recording !== '-') writeFileSync(recording, JSON.stringify(written));
await session.release();
process.exit(0);

function plain(output) {
  return { policy: Array.from(output.policy), value: Array.from(output.value), q: Array.from(output.q) };
}

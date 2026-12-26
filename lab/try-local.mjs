// A quick check of the clocks with a made-up network; needs no model.
import { legalActions } from '../src/engine.js';
import { RULES, mulberry, playRounds, timedMove, watchTimers } from './common.mjs';
import { load, report } from './alone.mjs';

watchTimers();
const random = mulberry(7);
const written = [];
const plain = (output) => ({ policy: Array.from(output.policy), value: Array.from(output.value), q: Array.from(output.q) });
for (const [simulations, batch] of [[16, 1], [64, 8]]) for (const rules of RULES) {
  await playRounds(rules, 2, (position) => { const actions = legalActions(position.board, position.chaosMode); return actions[Math.floor(random() * actions.length)]; },
    async (position, before, memory, where) => {
      const outputs = [];
      const numbers = (length) => Float32Array.from({ length }, () => 3 * (random() - 0.5));
      const made = await timedMove(position, memory, { simulations, batch, answer: async (items) => { const given = items.map(() => ({ policy: numbers(13), value: numbers(3), q: numbers(39) })); outputs.push(...given); return given; } });
      written.push({ rules: rules.name, simulations, batch, ...where, position, before: [...before].map(([key, output]) => [key, plain(output)]), asked: made.asked, outputs: outputs.map(plain), visits: made.result.visits, evaluations: made.result.evaluations, action: made.action });
      return made.action;
    });
}
await report(load(JSON.parse(JSON.stringify(written))), 0.05, console.log, [[16, 1], [64, 8]]);

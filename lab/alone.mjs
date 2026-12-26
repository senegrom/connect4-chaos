// The search alone. First the recorded moves again, with the recorded answers given at once: that has to take the same path.
// Then any number of simulations on the same positions with a network of plausible answers: real answers, dealt at random.
// Runs in a browser as well: lab/alone-node.mjs is its entry under Node.
import { mean, median, ms, sum, timedMove } from './common.mjs';

const typed = (output) => ({
  policy: Float32Array.from(output.policy), value: Float32Array.from(output.value), q: Float32Array.from(output.q),
});

/** Prepares a recording: outputs as the runtime gives them. */
export function load(recording) {
  return recording.map((move) => ({ ...move, before: move.before.map(([key, output]) => [key, typed(output)]), outputs: move.outputs.map(typed) }));
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** The recorded move again. Outputs are given in the order in which the search asked for them. */
export async function again(move) {
  let at = 0;
  const made = await timedMove(move.position, new Map(move.before), {
    simulations: move.simulations, batch: move.batch,
    answer: (items) => { at += items.length; return move.outputs.slice(at - items.length, at); },
  });
  const path = same(made.asked, move.asked) && same(made.result.visits, move.visits)
    && made.result.evaluations === move.evaluations && same(made.action, move.action);
  return { ...made, path };
}

function hash(text) {
  let value = 2166136261;
  for (let i = 0; i < text.length; i += 1) value = Math.imul(value ^ text.charCodeAt(i), 16777619);
  return value >>> 0;
}

/** Any search on a recorded position, with real answers that belong to other positions. */
export function dealt(move, pool, simulations, batch) {
  return timedMove(move.position, new Map(), {
    simulations, batch, answer: (_items, keys) => keys.map((key) => pool[hash(key) % pool.length]),
  });
}

export const SIZES = [[16, 1], [64, 1], [64, 8], [512, 8], [800, 1], [800, 8]];

/** Prints one line per kind of move; `say` hears each line. */
export async function report(moves, seconds, say, sizes = SIZES) {
  // The first time through, in the order of play: the code is as new to the engine as in a round's first moves.
  const first = [];
  for (const move of moves) first.push({ move, ...await again(move) });
  for (const [name, list] of Map.groupBy(moves, (move) => `${move.rules}, ${move.simulations} in ${move.batch}s`)) {
    const cold = first.filter((entry) => list.includes(entry.move));
    const warm = [];
    const from = performance.now();
    do {
      const round = [];
      for (const move of list) round.push((await again(move)).search);
      warm.push(mean(round));
    } while (performance.now() - from < seconds * 1000 || warm.length < 3);
    say(`again ${name.padEnd(26)} ${list.length} moves, same path ${cold.filter((entry) => entry.path).length} of ${cold.length}: search alone, first time through ${ms(mean(cold.map((entry) => entry.search)))} ms a move, `
      + `afterwards ${ms(median(warm))} ms (${warm.length} times over), ${(1000 * median(warm) / mean(list.map((move) => sum(move.visits)))).toFixed(1)} us a simulation`);
  }
  const pool = moves.flatMap((move) => move.outputs);
  for (const [rules, all] of Map.groupBy(moves, (move) => move.rules)) {
    const list = all.filter((move, index) => all.findIndex((other) => same(other.position.board, move.position.board)) === index).slice(0, 12);
    for (const [simulations, batch] of sizes) {
      const times = [];
      let positions = 0, calls = 0, count = 0, timer = 0, timers = 0;
      const from = performance.now();
      do {
        const round = [];
        for (const move of list) {
          const made = await dealt(move, pool, simulations, batch);
          round.push(made.search);
          positions += made.positions; calls += made.calls; count += 1; timer += made.timer; timers += made.timers;
        }
        times.push(mean(round));
      } while (performance.now() - from < seconds * 1000 || times.length < 2);
      say(`dealt ${rules.padEnd(13)} ${String(simulations).padStart(3)} in ${batch}s: search alone ${ms(median(times))} ms a move, ${(1000 * median(times) / simulations).toFixed(1)} us a simulation `
        + `(${list.length} positions ${times.length} times), positions asked for ${(positions / count).toFixed(1)} in ${(calls / count).toFixed(1)} calls; its timer ${ms(timer / count)} ms in ${(timers / count).toFixed(1)} rounds`);
    }
  }
}

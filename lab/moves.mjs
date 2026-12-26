// How much of a whole move is JavaScript outside the module, the page's own code in one process that is warm.
// node lab/moves.mjs <folder with src> <moves for each group> <seed> [regular expression of groups, "chaos67 brutal"]
// With a folder that lab/instrument.mjs made it also says which part takes how long.
import { performance } from 'node:perf_hooks';
import { GROUPS, LEVELS, Round, at, dice, mean, ms, optionsFor, person } from './common.mjs';

const [folder, wanted, seed, only = '.'] = process.argv.slice(2);
const now = () => performance.now();
const clock = { module: 0, reports: 0, calls: 0, times: 0 };

// Which part of the page's code runs, the innermost named one: LAB is what the copies of lab/instrument.mjs call.
const parts = {}, counts = {}, stack = [];
let part = 'rest', last = now(), listening = false;
const switchTo = (next) => { const t = now(); if (listening) parts[part] = (parts[part] ?? 0) + t - last; last = t; part = next; };
globalThis.LAB = {
  enter(name, who) { stack.push(part); switchTo(name); if (listening) counts[who] = (counts[who] ?? 0) + 1; },
  leave() { switchTo(stack.pop()); },
};

const Real = WebAssembly.Instance;
WebAssembly.Instance = function Instance(module, imports) {
  const { progress } = imports.env;
  const { exports } = new Real(module, { env: { progress() {
    const t = now(); LAB.enter('reports', 'report'); progress(); LAB.leave(); const took = now() - t; clock.reports += took; clock.module -= took; clock.times += 1;
  } } });
  const wrapped = {};
  for (const [name, item] of Object.entries(exports)) {
    wrapped[name] = typeof item !== 'function' ? item : (...numbers) => {
      LAB.enter('module', name); const t = now();
      try { return item(...numbers); } finally { clock.module += now() - t; clock.calls += 1; LAB.leave(); }
    };
  }
  return { exports: wrapped };
};
// A second instance for the person, so that its searches are not counted.
const { choosePreparedMove } = await import(`../${folder}/ai-worker.js`);

const WARM = 60;
for (const [group, { chaos, boards, perfect }] of Object.entries(GROUPS)) {
  for (const level of LEVELS) {
    const list = level === 'perfect' ? perfect : boards;
    if (!list.length || !new RegExp(only).test(`${group} ${level}`)) continue;
    const roll = dice(Number(seed)), moves = [];
    for (const key of [...Object.keys(parts)]) delete parts[key];
    for (const key of [...Object.keys(counts)]) delete counts[key];
    let played = 0, rounds = 0;
    // Each table is loaded before the clock starts: that is a cost of the first move, and lab/start.mjs measures it.
    if (level === 'perfect' || group === 'classic67') {
      for (const board of list) for (const starter of [1, 2]) {
        const round = new Round(board, chaos, starter);
        if (starter === 1) round.play(person(round, roll));
        await choosePreparedMove(round.position, optionsFor(round, level));
      }
    }
    const target = Math.ceil(Number(wanted) * (level === 'brutal' ? 0.6 : 1));
    while (moves.length < target) {
      const round = new Round(list[rounds % list.length], chaos, 1 + (Math.floor(rounds / list.length) % 2));
      rounds += 1;
      while (!round.over && moves.length < target) {
        if (round.currentPlayer === 1) { round.play(person(round, roll)); continue; }
        const position = structuredClone(round.position), options = structuredClone(optionsFor(round, level));
        let told = 0;
        // The worker posts each report; the cost of that is measured in lab/worker.mjs.
        options.onIteration = () => { told += 1; };
        Object.assign(clock, { module: 0, reports: 0, calls: 0, times: 0 });
        listening = played >= WARM; last = now(); part = 'rest';
        const t = now();
        const result = await choosePreparedMove(position, options);
        const whole = now() - t;
        switchTo('rest'); listening = false;
        played += 1;
        if (played > WARM) moves.push({ whole, module: clock.module, reports: clock.reports, outside: whole - clock.module, calls: clock.calls, told, nodes: result.nodes ?? 0, solver: result.solver ?? 'search' });
        round.play(result.action);
      }
    }
    const pick = (name) => moves.map((move) => move[name]), outside = pick('outside'), whole = pick('whole');
    const solvers = {};
    for (const move of moves) solvers[move.solver] = (solvers[move.solver] ?? 0) + 1;
    console.log(`G ${group} ${level}: ${moves.length} moves, ${rounds} rounds | whole mean ${ms(mean(whole))} median ${ms(at(whole, 0.5))} most ${ms(at(whole, 1))} ms | module ${ms(mean(pick('module')))} | outside mean ${ms(mean(outside))} median ${ms(at(outside, 0.5))} 9of10 ${ms(at(outside, 0.9))} most ${ms(at(outside, 1))} ms = ${((100 * mean(outside)) / mean(whole)).toFixed(2)} % | reports ${mean(pick('told')).toFixed(1)} a move, ${ms(mean(pick('reports')))} ms | calls ${mean(pick('calls')).toFixed(1)} | ${JSON.stringify(solvers)}`);
    if (Object.keys(parts).some((name) => !['module', 'rest', 'reports'].includes(name))) {
      const by = Object.entries(parts).filter(([name]) => name !== 'module').sort((a, b) => b[1] - a[1]).map(([name, sum]) => `${name} ${((1000 * sum) / moves.length).toFixed(1)}`);
      console.log(`  us a move: ${by.join(', ')}`);
      console.log(`  calls a move: ${Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([name, n]) => `${name} ${(n / moves.length).toFixed(1)}`).join(', ')}`);
    }
  }
}

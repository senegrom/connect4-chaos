// A whole move as the page sees it: request posted, answer received. A new worker for every round, so nothing is warm at first.
// node lab/worker.mjs <folder with src> <rounds for each group> <seed> [regular expression of groups]
import { Worker } from 'node:worker_threads';
import { GROUPS, LEVELS, Round, at, dice, mean, ms, optionsFor, person } from './common.mjs';

const [folder, wanted, seed, only = '.'] = process.argv.slice(2);
const now = () => Number(process.hrtime.bigint()) / 1e6;
const show = (list) => `${ms(at(list, 0.5))}`;

for (const [group, { chaos, boards, perfect }] of Object.entries(GROUPS)) {
  for (const level of LEVELS) {
    const list = level === 'perfect' ? perfect : boards;
    if (!list.length || !new RegExp(only).test(`${group} ${level}`)) continue;
    const roll = dice(Number(seed)), moves = [];
    for (let n = 0; n < Number(wanted); n += 1) {
      const round = new Round(list[n % list.length], chaos, 1 + (Math.floor(n / list.length) % 2));
      let worker = null, number = 0;
      while (!round.over) {
        if (round.currentPlayer === 1) { round.play(person(round, roll)); continue; }
        const { position } = round, options = optionsFor(round, level), requestId = number + 1;
        const made = now();
        if (!worker) {
          worker = new Worker(new URL('./shim.mjs', import.meta.url), { workerData: { folder } });
          worker.setMaxListeners(0);
        }
        const move = await new Promise((resolve, reject) => {
          const seen = {};
          let reports = 0;
          const hear = (message) => {
            const heard = now();
            if (message.requestId !== requestId) return;
            if (message.kind === 'progress') { reports += 1; return; }
            if (message.kind === 'phase') { seen[message.phase] ??= message.at; if (message.phase === 'loading') seen.got ??= message.clock.got; return; }
            worker.off('message', hear);
            if (message.kind === 'error') { reject(new Error(message.error)); return; }
            resolve({ ...message, heard, seen, reports });
          };
          worker.on('message', hear);
          worker.once('error', reject);
          seen.posted = now();
          worker.postMessage({ requestId, position, options, policyBytes: undefined });
          seen.sent = now();
        });
        const { seen, clock } = move;
        moves.push({
          number, whole: move.heard - made, there: seen.got - seen.posted, data: seen.searching - seen.got, choose: move.at - seen.searching, back: move.heard - move.at,
          module: clock.module, compile: clock.compile, decode: clock.decode, instance: clock.instance, hash: clock.hash, begun: clock.begun - made, reports: move.reports,
          outside: move.at - seen.searching - clock.module - clock.compile - clock.decode - clock.instance,
        });
        round.play(move.result.action);
        number += 1;
      }
      await worker?.terminate();
    }
    const rows = [['first', (m) => m.number === 0], ['second', (m) => m.number === 1], ['3 to 5', (m) => m.number >= 2 && m.number < 5], ['later', (m) => m.number >= 5]];
    for (const [name, test] of rows) {
      const these = moves.filter(test), pick = (key) => these.map((move) => move[key]);
      if (!these.length) continue;
      console.log(`W ${group} ${level} ${name}: ${these.length} | whole ${show(pick('whole'))} (9of10 ${ms(at(pick('whole'), 0.9))}) | there ${show(pick('there'))} data ${show(pick('data'))}${name === 'first' ? ` (hash ${show(pick('hash'))})` : ''} choose ${show(pick('choose'))} back ${show(pick('back'))} | module ${show(pick('module'))}${name === 'first' ? ` base64 ${show(pick('decode'))} compile ${show(pick('compile'))} instance ${show(pick('instance'))} worker begun ${show(pick('begun'))}` : ''} | outside median ${show(pick('outside'))} mean ${ms(mean(pick('outside')))} | reports ${mean(pick('reports')).toFixed(1)}`);
    }
  }
}

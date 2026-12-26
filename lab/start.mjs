// lab/steps.js in Node, every step in fresh processes: node lab/start.mjs <repetitions>; node lab/start.mjs one <number of the step>
import { spawnSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { TABLES, module, table } from './steps.js';
import { at } from './common-numbers.mjs';

const base = new URL('../src/', import.meta.url).href;
const [first, second] = process.argv.slice(2);
if (first === 'one') {
  const which = Number(second);
  const found = which < 0 ? await module(base) : await table(base, ...TABLES[which], async (name) => new Uint8Array(await readFile(new URL(`../${name}`, import.meta.url))));
  console.log(JSON.stringify(found));
} else {
  for (let which = -1; which < TABLES.length; which += 1) {
    const runs = [];
    for (let i = 0; i < Number(first); i += 1) {
      const done = spawnSync(process.execPath, [fileURLToPath(import.meta.url), 'one', String(which)], { encoding: 'utf8' });
      if (done.status !== 0) { console.log(done.stderr.slice(-600)); break; }
      runs.push(JSON.parse(done.stdout));
    }
    if (!runs.length) continue;
    const middle = Object.fromEntries(Object.keys(runs[0]).map((key) => {
      const values = runs.map((run) => run[key]);
      if (typeof values[0] === 'number') return [key, at(values, 0.5)];
      if (Array.isArray(values[0])) return [key, values[0].map((_, i) => at(values.map((list) => list[i]), 0.5))];
      return [key, values[0]];
    }));
    console.log(`S node, median of ${runs.length}: ${JSON.stringify(middle)}`);
  }
}

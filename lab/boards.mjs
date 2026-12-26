// The complete Chaos catalog, a manifest for each board, so that its boards can be replayed side by side.
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';

const folder = 'data/perfect-chaos-complete/';
const manifest = JSON.parse(readFileSync(`${folder}manifest.json`, 'utf8'));
const boards = new Map();
for (const entry of manifest.policies) {
  const name = `${entry.rows}x${entry.columns}-c${entry.connect}`;
  boards.set(name, [...(boards.get(name) ?? []), entry]);
}
const states = (list) => list.reduce((sum, entry) => sum + entry.closureStates, 0);
const queue = [...boards].sort((a, b) => states(b[1]) - states(a[1]));
const start = performance.now();
const took = [];
const work = async () => {
  for (let next = queue.shift(); next; next = queue.shift()) {
    const [name, policies] = next;
    const file = `${folder}lab-${name}.json`;
    writeFileSync(file, JSON.stringify({ ...manifest, policies }));
    const begun = performance.now();
    const code = await new Promise((resolve) => {
      spawn(process.execPath, ['--max-old-space-size=8192', 'scripts/perfect-chaos-complete.mjs', 'verify-reference', '--reference', file],
        { stdio: ['ignore', 'ignore', 'inherit'] }).once('close', resolve);
    });
    took.push([name, states(policies), (performance.now() - begun) / 1000, code]);
  }
};
await Promise.all([work(), work(), work(), work()]);
console.log(`the complete Chaos catalog, four boards side by side: ${((performance.now() - start) / 1000).toFixed(1)} s`);
for (const [name, count, seconds, code] of took.slice().sort((a, b) => b[2] - a[2]).slice(0, 8)) console.log(`  ${name} ${count} states ${seconds.toFixed(1)} s exit ${code}`);

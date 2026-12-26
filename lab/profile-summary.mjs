// Own time by function and by group, from the .cpuprofile files in a folder.
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const [folder, count = '22', group = 'file'] = process.argv.slice(2);
const SOLVER = new Set(['hasLine', 'winningColumns', 'reverseBytes', 'mirrorLow', 'mirrorHigh', 'visit', 'store', 'search', 'halves', 'solve', 'createExactSolver']);
for (const file of readdirSync(folder).filter((name) => name.endsWith('.cpuprofile'))) {
  const { nodes, samples, timeDeltas, startTime, endTime } = JSON.parse(readFileSync(join(folder, file), 'utf8'));
  const byId = new Map(nodes.map((node) => [node.id, node.callFrame]));
  const own = new Map();
  const groups = new Map();
  let all = 0;
  samples.forEach((id, index) => {
    const { functionName, url, lineNumber } = byId.get(id);
    const place = url.startsWith('wasm') ? 'WebAssembly' : url.startsWith('node:') ? 'node itself' : url.split('/').pop() || '';
    const name = functionName || '(anonymous)';
    const time = timeDeltas[index];
    all += time;
    const key = `${name} ${place}${place && !url.startsWith('wasm') ? `:${lineNumber + 1}` : ''}`;
    own.set(key, (own.get(key) ?? 0) + time);
    let kind = place || name;
    if (group === 'replay' && /policy|replay/.test(place)) kind = SOLVER.has(name) ? 'the solver' : 'the walk around it';
    groups.set(kind, (groups.get(kind) ?? 0) + time);
  });
  console.log(`profile ${file.slice(0, 60)}: ${((endTime - startTime) / 1e6).toFixed(1)} s, sampled ${(all / 1e6).toFixed(1)} s`);
  const show = (map, most) => [...map].sort((a, b) => b[1] - a[1]).slice(0, most)
    .forEach(([name, time]) => console.log(`  ${(time / 1e6).toFixed(2).padStart(8)} s ${(100 * time / all).toFixed(1).padStart(5)} %  ${name}`));
  console.log(' by group'); show(groups, 14);
  console.log(' by function'); show(own, Number(count));
}

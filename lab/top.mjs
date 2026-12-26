// Where a CPU profile of the search says the time went: own time by function.   node lab/top.mjs <folder with .cpuprofile> [lines]
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const own = new Map();
let all = 0;
for (const name of readdirSync(process.argv[2]).filter((file) => file.endsWith('.cpuprofile'))) {
  const { nodes, samples, timeDeltas } = JSON.parse(readFileSync(join(process.argv[2], name), 'utf8'));
  const byId = new Map(nodes.map((node) => [node.id, node.callFrame]));
  samples.forEach((id, i) => {
    const frame = byId.get(id);
    const file = frame.url.split('/').slice(-2).join('/');
    const key = `${file.startsWith('src/') || file.startsWith('lab/') ? file : file || '(engine)'} ${frame.functionName || `line ${frame.lineNumber + 1}`}`;
    if (frame.functionName === '(idle)') return;
    own.set(key, (own.get(key) ?? 0) + timeDeltas[i]);
    all += timeDeltas[i];
  });
}
const part = (pick) => [...own].filter(([key]) => pick(key)).reduce((total, [, time]) => total + time, 0);
const show = (time) => `${(100 * time / all).toFixed(1)}%`;
console.log(`own time: src/engine.js ${show(part((key) => key.startsWith('src/engine.js')))}, src/neural-search.js ${show(part((key) => key.startsWith('src/neural-search.js')))}, `
  + `this lab ${show(part((key) => key.startsWith('lab/')))}, garbage collector ${show(part((key) => key.includes('(garbage collector)')))}`);
for (const [key, time] of [...own].sort((a, b) => b[1] - a[1]).slice(0, Number(process.argv[3] ?? 22))) console.log(`  ${show(time).padStart(6)} ${key}`);

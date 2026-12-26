// A second way to the same share: V8's own sampling profiler over lab/moves.mjs with the page's code as it is.
// node --cpu-prof --cpu-prof-dir=prof --cpu-prof-interval=100 lab/moves.mjs src N 1 'group level' ; node lab/profile.mjs prof
import { readFileSync, readdirSync } from 'node:fs';
for (const file of readdirSync(process.argv[2]).filter((name) => name.endsWith('.cpuprofile'))) {
  const { nodes, samples, timeDeltas } = JSON.parse(readFileSync(`${process.argv[2]}/${file}`, 'utf8'));
  const byId = new Map(nodes.map((node) => [node.id, node])), self = new Map(), owner = new Map();
  samples.forEach((id, i) => self.set(id, (self.get(id) ?? 0) + timeDeltas[i]));
  // Whose work it is: what the page's modules call, not what the person or the lab does.
  const walk = (node, whose) => {
    const { url } = node.callFrame, own = /\/person\/src\//.test(url) ? 'person' : whose !== 'none' && whose !== 'lab' ? whose : /\/src\/ai-worker\.js/.test(url) ? 'page' : /\/lab\//.test(url) ? 'lab' : whose;
    owner.set(node.id, own);
    for (const child of node.children ?? []) walk(byId.get(child), own);
  };
  const root = nodes.find((node) => node.callFrame.functionName === '(root)');
  walk(root, 'none');
  const sums = {}, functions = {};
  for (const [id, took] of self) {
    const { functionName, url } = byId.get(id).callFrame, whose = owner.get(id), kind = url.startsWith('wasm') ? 'module' : functionName === '(garbage collector)' ? 'garbage' : 'JavaScript';
    const key = `${whose} ${kind}`;
    sums[key] = (sums[key] ?? 0) + took;
    if (whose === 'page' && kind === 'JavaScript') { const name = `${functionName || '(module)'} ${url.split('/').pop()}`; functions[name] = (functions[name] ?? 0) + took; }
  }
  const js = sums['page JavaScript'] ?? 0, wasm = sums['page module'] ?? 0;
  console.log(`P ${file.slice(0, 40)}: page JavaScript ${(js / 1000).toFixed(0)} ms, module ${(wasm / 1000).toFixed(0)} ms: ${((100 * js) / (js + wasm)).toFixed(2)} % | all ${JSON.stringify(Object.fromEntries(Object.entries(sums).map(([key, value]) => [key, Math.round(value / 1000)])))}`);
  console.log(`  ${Object.entries(functions).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([name, took]) => `${name} ${((100 * took) / js).toFixed(0)}%`).join(', ')}`);
}

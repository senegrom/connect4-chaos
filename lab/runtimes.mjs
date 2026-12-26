// How long the network takes for one position, by build of the runtime, threads, level of its graph changes and model.
//   node lab/runtimes.mjs <page|plain|jspi> <threads> <basic|extended|all|disabled> <released|model file> [positions a call]
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { assetUrls } from '../src/neural-runtime.js';
import { planeBuffer, writePlanes } from '../src/neural-planes.js';
import { readModelBytes } from '../scripts/model-source.mjs';
import { median, ms, now } from './common.mjs';

const [build, threads, level, model, count = '1'] = process.argv.slice(2);
let ort;
if (build === 'page') {
  const urls = assetUrls();
  ort = await import(urls.runtime);
  ort.env.wasm.wasmPaths = urls.base;
} else {
  const dist = dirname(createRequire(import.meta.url).resolve('onnxruntime-web'));
  ort = await import(pathToFileURL(join(dist, build === 'jspi' ? 'ort.jspi.min.mjs' : 'ort.node.min.mjs')).href);
  if (build === 'jspi') ort.env.wasm.wasmPaths = `${pathToFileURL(dist).href}/`;
}
ort.env.wasm.numThreads = Number(threads);
const from = now();
let bytes = model === 'released' ? await readModelBytes({ allowDownload: true }) : readFileSync(model);
const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: level });
const started = now() - from;
bytes = null;
const positions = Number(count);
const input = planeBuffer(positions);
for (let i = 0; i < positions; i += 1) writePlanes(input, i * 700, 6, 7, 4, true, (row, column) => (row < 2 ? 1 + (row + column) % 2 : 0));
const times = [];
let first = null;
for (let i = 0; i < 14; i += 1) {
  const tensor = new ort.Tensor('float32', input, [positions, 7, 10, 10]);
  const start = now();
  const outputs = await session.run({ planes: tensor });
  if (i >= 4) times.push(now() - start);
  first ??= Array.from(outputs.value.data.slice(0, 3)).map((value) => value.toFixed(3)).join(' ');
}
globalThis.gc?.();
await new Promise((resolve) => setTimeout(resolve, 200));
const rest = Math.round(process.memoryUsage().rss / 1048576);
console.log(`runtime ${build.padEnd(5)} threads ${ort.env.wasm.numThreads} level ${level.padEnd(8)} ${model === 'released' ? 'released model' : model.padEnd(14)} ${positions} at a time: ${ms(median(times) / positions)} ms a position `
  + `(${ms(Math.min(...times) / positions)} to ${ms(Math.max(...times) / positions)}), start ${ms(started)} ms, value ${first}, memory at most ${Math.round(process.resourceUsage().maxRSS / 1024)} MiB, at the end ${rest} MiB`);
process.exit(0);

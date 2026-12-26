// One convolution of the network: the runtime the page ships against a plain kernel in Blood, both with one thread.
//   node lab/kernel/race.mjs <folder with one.onnx, weights.bin, image.bin and kernel.wasm> [threads of the runtime]
import { readFileSync } from 'node:fs';
import { assetUrls } from '../../src/neural-runtime.js';

const [folder, threads = '1'] = process.argv.slice(2);
const floats = (name) => { const bytes = readFileSync(`${folder}/${name}`); return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length)); };
const weights = floats('weights.bin'), image = floats('image.bin');
const MACS = 384 * 384 * 9 * 100;
const median = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)];
const speed = (ms) => `${ms.toFixed(2)} ms, ${(MACS / ms / 1e6).toFixed(1)} billion multiplications a second`;

const urls = assetUrls();
const ort = await import(threads === '1' ? urls.runtime : 'onnxruntime-web');
if (threads === '1') ort.env.wasm.wasmPaths = urls.base;
ort.env.wasm.numThreads = Number(threads);
const session = await ort.InferenceSession.create(readFileSync(`${folder}/one.onnx`), { executionProviders: ['wasm'], graphOptimizationLevel: 'basic' });
let times = [], theirs;
for (let i = 0; i < 60; i += 1) {
  const from = performance.now();
  const { y } = await session.run({ x: new ort.Tensor('float32', image, [1, 384, 10, 10]) });
  if (i >= 15) times.push(performance.now() - from);
  theirs = Float32Array.from(y.data);
}
console.log(`the page's runtime, ${ort.env.wasm.numThreads} thread(s): ${speed(median(times))}`);

const { exports } = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(`${folder}/kernel.wasm`)), {});
exports.__wasm_call_ctors?.();
const place = (length) => { const at = exports.blood_alloc(length * 4, 16) >>> 0; if (!at) throw new Error('no memory'); return { at, length }; };
const view = ({ at, length }) => new Float32Array(exports.memory.buffer, at, length);
const w = place(9 * 96 * 384 * 4), x = place(384 * 144), input = place(9 * 13 * 3072), out = place(96 * 13 * 32);
const ordered = view(w), bordered = view(x);
for (let near = 0; near < 9; near += 1) for (let row = 0; row < 384; row += 1) for (let channel = 0; channel < 384; channel += 1) {
  ordered[(near * 96 + (row >> 2)) * 1536 + channel * 4 + (row & 3)] = weights[(row * 384 + channel) * 9 + near];
}
for (let channel = 0; channel < 384; channel += 1) for (let cell = 0; cell < 100; cell += 1) {
  bordered[channel * 144 + (Math.floor(cell / 10) + 1) * 12 + cell % 10 + 1] = image[channel * 100 + cell];
}
times = [];
const arranging = [];
for (let i = 0; i < 60; i += 1) {
  const from = performance.now();
  exports.arrange(x.at, x.length, input.at, input.length);
  const between = performance.now();
  exports.convolve(w.at, w.length, input.at, input.length, out.at, out.length);
  if (i >= 15) { times.push(performance.now() - between); arranging.push(between - from); }
}
const ours = view(out);
let worst = 0;
for (let row = 0; row < 384; row += 1) for (let cell = 0; cell < 100; cell += 1) {
  worst = Math.max(worst, Math.abs(theirs[row * 100 + cell] - ours[((row >> 2) * 13 + (cell >> 3)) * 32 + (row & 3) * 8 + (cell & 7)]));
}
console.log(`a plain kernel in Blood, one thread: ${speed(median(times))}, and ${median(arranging).toFixed(2)} ms to lay out its input; largest difference ${worst.toExponential(1)}`);
process.exit(0);

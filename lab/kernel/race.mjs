//   node lab/kernel/race.mjs <folder with one.onnx, weights.bin, image.bin and kernel.wasm> [threads of the runtime]
import { readFileSync } from 'node:fs';
import { assetUrls } from '../../src/neural-runtime.js';
import { race } from './race-core.mjs';

const [folder, threads = '1'] = process.argv.slice(2);
const floats = (name) => { const bytes = readFileSync(`${folder}/${name}`); return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length)); };
const urls = assetUrls();
const ort = await import(threads === '1' ? urls.runtime : 'onnxruntime-web');
if (threads === '1') ort.env.wasm.wasmPaths = urls.base;
ort.env.wasm.numThreads = Number(threads);
await race(ort, { one: readFileSync(`${folder}/one.onnx`), weights: floats('weights.bin'), image: floats('image.bin'), kernel: threads === '1' ? readFileSync(`${folder}/kernel.wasm`) : null }, console.log);
process.exit(0);

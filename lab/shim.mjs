// src/ai-worker.js in a Node worker, as a browser's worker runs it: `self` with messages, and times on every message.
import { parentPort, workerData } from 'node:worker_threads';

const at = () => Number(process.hrtime.bigint()) / 1e6;
const clock = { begun: at(), got: 0, module: 0, compile: 0, decode: 0, instance: 0, hash: 0 };

const { Instance, Module } = WebAssembly;
// The module comes as base64; from atob() to the compiler is its decoding.
const { atob } = globalThis;
let text = 0;
globalThis.atob = (given) => { text = at(); return atob(given); };
WebAssembly.Module = function Compiled(bytes) { const t = at(); clock.decode += t - text; const module = new Module(bytes); clock.compile += at() - t; return module; };
WebAssembly.Instance = function Started(module, imports) {
  const begin = at();
  const { exports } = new Instance(module, { env: { progress() { const t = at(); imports.env.progress(); clock.module -= at() - t; } } });
  const wrapped = {};
  for (const [name, item] of Object.entries(exports)) {
    wrapped[name] = typeof item !== 'function' ? item : (...numbers) => { const t = at(); try { return item(...numbers); } finally { clock.module += at() - t; } };
  }
  clock.instance += at() - begin;
  return { exports: wrapped };
};
const digest = crypto.subtle.digest.bind(crypto.subtle);
crypto.subtle.digest = async (...given) => { const t = at(); const found = await digest(...given); clock.hash += at() - t; return found; };

globalThis.self = {
  addEventListener(type, listener) { if (type === 'message') parentPort.on('message', (data) => { Object.assign(clock, { got: at(), module: 0, compile: 0, decode: 0, instance: 0, hash: 0 }); listener({ data }); }); },
  postMessage(message) { parentPort.postMessage(message.kind === 'progress' ? message : { ...message, at: at(), clock: { ...clock } }); },
};
await import(`../${workerData.folder}/ai-worker.js`);

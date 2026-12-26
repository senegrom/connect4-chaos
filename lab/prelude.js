// First import of the lab's copy of ai-worker.js: notes when things happen in the worker and sends it along with its messages.
const at = () => performance.timeOrigin + performance.now();
const lab = { origin: performance.timeOrigin, ready: at() };
self.__lab = lab;
const clear = () => Object.assign(lab, { got: 0, module: 0, compile: 0, instance: 0, base64: 0, hash: 0, tables: 0, reports: 0 });
clear();

// Which part of the code runs, for the copies that lab/instrument.mjs has changed.
const stack = [];
let part = 'rest', last = 0, sums = {};
const turnTo = (next) => { const t = performance.now(); sums[part] = (sums[part] ?? 0) + t - last; last = t; part = next; };
self.LAB = { enter(name) { stack.push(part); turnTo(name); }, leave() { turnTo(stack.pop()); } };
const inPart = (name, work) => { LAB.enter(name); try { return work(); } finally { LAB.leave(); } };

const { Instance, Module } = WebAssembly, { atob } = self;
let text = 0;
self.atob = (given) => { text = at(); return inPart('atob', () => atob(given)); };
WebAssembly.Module = function Compiled(bytes) { const t = at(); lab.base64 += t - text; const module = inPart('compiler', () => new Module(bytes)); lab.compile += at() - t; return module; };
WebAssembly.Instance = function Started(module, imports) {
  const begin = at();
  const { exports } = new Instance(module, { env: { progress() { const t = at(); inPart('reports', () => imports.env.progress()); lab.module -= at() - t; } } });
  const wrapped = {};
  for (const [name, item] of Object.entries(exports)) {
    wrapped[name] = typeof item !== 'function' ? item : (...numbers) => { const t = at(); LAB.enter('module'); try { return item(...numbers); } finally { LAB.leave(); lab.module += at() - t; } };
  }
  lab.instance += at() - begin;
  return { exports: wrapped };
};
const digest = crypto.subtle.digest.bind(crypto.subtle);
crypto.subtle.digest = async (...given) => { const t = at(), found = await digest(...given); lab.hash += at() - t; return found; };
self.addEventListener('message', () => { clear(); lab.got = at(); sums = {}; part = 'rest'; stack.length = 0; last = performance.now(); });
const post = self.postMessage.bind(self);
self.postMessage = (message, ...rest) => { if (message.kind === 'progress') { lab.reports += 1; post(message, ...rest); } else { turnTo(part); post({ ...message, lab: { ...lab, at: at(), parts: { ...sums } } }, ...rest); } };

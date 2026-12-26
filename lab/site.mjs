// The lab's copy of the built site: the same files, and a worker that says what it does when.
import { cpSync, readFileSync, writeFileSync } from 'node:fs';
const [from, to] = process.argv.slice(2);
cpSync(from, to, { recursive: true });
const change = (file, old, instead) => {
  const text = readFileSync(`${to}/${file}`, 'utf8');
  if (text.split(old).length !== 2) throw new Error(`${file}: "${old}" is not there exactly once`);
  writeFileSync(`${to}/${file}`, text.replace(old, () => instead));
};
writeFileSync(`${to}/src/ai-worker.js`, `import './lab-prelude.js';\n${readFileSync(`${to}/src/ai-worker.js`, 'utf8')}`);
cpSync('lab/prelude.js', `${to}/src/lab-prelude.js`);
cpSync('lab/steps.js', `${to}/src/lab-steps.js`);
const timed = (line) => `const labBegin = performance.now();\n    ${line}\n    if (self.__lab) self.__lab.tables += performance.now() - labBegin;`;
change('src/verified-table.js', 'const table = decode(bytes);', timed('const table = decode(bytes);'));
change('src/data-loader.js', 'const policy = decode(bytes);', timed('const policy = decode(bytes);'));
// The rules and the evaluation as the page itself uses them: how often and how long.
for (const [file, names] of [['engine.js', ['applyAction', 'resolveActionOutcome', 'positionKey', 'legalActions', 'getDropRow', 'cloneBoard']], ['board-evaluation.js', ['evaluateBoard']]]) {
  let text = readFileSync(`${to}/src/${file}`, 'utf8');
  for (const name of names) {
    if (text.split(`export function ${name}(`).length !== 2) throw new Error(`${file}: ${name}`);
    text = text.replace(`export function ${name}(`, `function ${name}__(`);
    text += `\nexport function ${name}(...given) {
  const rules = globalThis.__rules;
  if (!rules || rules.inside) return ${name}__(...given);
  rules.inside = true;
  const t = performance.now();
  try { return ${name}__(...given); } finally { rules.inside = false; const entry = rules.by.${name} ??= [0, 0]; entry[0] += 1; entry[1] += performance.now() - t; }
}\n`;
  }
  writeFileSync(`${to}/src/${file}`, text);
}
// What it would bring to have the worker ready before the first move: only for the comparison, `node lab/site.mjs from to early`.
if (process.argv[4] === 'early') {
  writeFileSync(`${to}/src/app.js`, `${readFileSync(`${to}/src/app.js`, 'utf8')}\nsetTimeout(() => { if (isAiGame() && state.config.opponent !== 'neural') ensureAiWorker(); }, 200);\n`);
}
// And what the module's way into the worker costs: base64 with a plain loop instead of a call for every letter.
if (process.argv[4] === 'loop') {
  change('src/search-kernel.js', 'Uint8Array.from(atob(SEARCH_WASM), (letter) => letter.charCodeAt(0))', 'plain(atob(SEARCH_WASM))');
  writeFileSync(`${to}/src/search-kernel.js`, `${readFileSync(`${to}/src/search-kernel.js`, 'utf8')}\nfunction plain(text) { const bytes = new Uint8Array(text.length); for (let i = 0; i < text.length; i += 1) bytes[i] = text.charCodeAt(i); return bytes; }\n`);
}
const wasm = /SEARCH_WASM = '([^']+)'/.exec(readFileSync('src/search-wasm.js', 'utf8'))[1];
writeFileSync(`${to}/assets/search.wasm`, Buffer.from(wasm, 'base64'));
writeFileSync(`${to}/assets/empty.wasm`, Uint8Array.of(0, 0x61, 0x73, 0x6d, 1, 0, 0, 0));
console.log(`${to} is ready`);

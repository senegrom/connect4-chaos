// Compiles the search in search/ to WebAssembly and writes it into
// src/search-wasm.js, the module that carries it to the AI worker. With
// --check it writes nothing and fails unless that module is exactly what the
// source gives, which CI asks before every release.
//
// Needs Blood (https://blood-lang.org) of the version search/workspace.blood
// names, as `blood` or the command in the environment variable BLOOD. The bytes
// that count are those of Linux on x86-64 with LLVM 21.1.8 (search/README.md).
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { isEntryPoint } from './entry-point.mjs';

const PACKAGE = fileURLToPath(new URL('../search/', import.meta.url));
const MODULE = new URL('../src/search-wasm.js', import.meta.url);

/** SHA-256 over all that goes into the module, whatever line ends the checkout has. */
export function sourceDigest() {
  const digest = createHash('sha256');
  const files = readdirSync(PACKAGE, { recursive: true }).map((name) => name.replaceAll('\\', '/'))
    .filter((name) => /^(web\/)?\w+\.blood$/.test(name) && !name.endsWith('_tests.blood')).sort();
  for (const name of files) {
    digest.update(`${name}\0${readFileSync(join(PACKAGE, name), 'utf8').replaceAll('\r\n', '\n')}\0`);
  }
  return digest.digest('hex');
}

function compile() {
  const folder = mkdtempSync(join(tmpdir(), 'search-'));
  try {
    const output = join(folder, 'search.wasm');
    const blood = process.env.BLOOD || 'blood';
    // Windows starts a .cmd file only through its command interpreter.
    const [program, ...first] = /\.cmd$/i.test(blood) ? ['cmd.exe', '/d', '/c', blood] : [blood];
    const built = spawnSync(program, [...first, 'build', 'search.web', '--target', 'wasm32-unknown-unknown', '--emit', 'cdylib', '--opt', '2', '-o', output], {
      cwd: PACKAGE,
      stdio: 'inherit',
      env: {
        ...process.env,
        // No SIMD: iOS has it only from 16.4 on.
        BLOOD_CPU: '-mno-simd128',
        // From scratch: Blood 0.0.21 can reuse outdated code after some edits (anomalyco/blood issue 2519).
        BLOOD_QUERY_V2_COLD: '1',
      },
    });
    if (built.error) throw new Error(`${blood} could not be started: see https://blood-lang.org (${built.error.message})`);
    if (built.status !== 0) throw new Error('Blood did not build the search.');
    return readFileSync(output);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}

// The module holds parts of Blood's standard library, whose licence asks for this.
const NOTICE = `Copyright (c) 2026 Anomaly

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`;

/** The text of src/search-wasm.js for this module. */
export function moduleText(wasm) {
  return `// Made by scripts/build-search.mjs from search/; do not edit.
//
// The module below contains parts of the standard library of Blood
// (https://blood-lang.org), under this licence:
//
${NOTICE.replace(/^/gm, '// ').replace(/ +$/gm, '')}

export const SEARCH_SOURCE = '${sourceDigest()}';
/** The search as WebAssembly, in base64. As a module it reaches the worker
 * with the code that calls it, and of the same build. */
export const SEARCH_WASM = '${wasm.toString('base64')}';
`;
}

function main() {
  const wasm = compile();
  const text = moduleText(wasm);
  if (!process.argv.includes('--check')) {
    writeFileSync(MODULE, text);
    console.log(`src/search-wasm.js: ${wasm.length.toLocaleString('en')} bytes of WebAssembly`);
  } else if (readFileSync(MODULE, 'utf8') !== text) {
    console.error('src/search-wasm.js is not what search/ compiles to here. If the source changed, run npm run search:build '
      + 'and commit the result. If it did not, this is another Blood, LLVM or system than the module was built with (search/README.md).');
    process.exitCode = 1;
  } else console.log('src/search-wasm.js is what search/ compiles to.');
}

if (isEntryPoint(import.meta.url)) main();

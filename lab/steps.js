// What happens once, before a first move: each step by itself, in a fresh process or page. Runs in Node and in a browser.
const now = () => performance.now();
const timed = async (work) => { const t = now(); const value = await work(); return [now() - t, value]; };
const round = (value) => Math.round(value * 1000) / 1000;

/** The module: base64, compiler, start, and the same search six times over. */
export async function module(base) {
  const [load, { SEARCH_WASM }] = await timed(() => import(`${base}search-wasm.js`));
  const [base64, bytes] = await timed(() => Uint8Array.from(atob(SEARCH_WASM), (letter) => letter.charCodeAt(0)));
  const [again] = await timed(() => Uint8Array.from(atob(SEARCH_WASM), (letter) => letter.charCodeAt(0)));
  const [loop] = await timed(() => { const text = atob(SEARCH_WASM), out = new Uint8Array(text.length); for (let i = 0; i < text.length; i += 1) out[i] = text.charCodeAt(i); return out; });
  const own = typeof Uint8Array.fromBase64 === 'function' ? (await timed(() => Uint8Array.fromBase64(SEARCH_WASM)))[0] : null;
  const [compile, compiled] = await timed(() => new WebAssembly.Module(bytes));
  const [start] = await timed(() => { new WebAssembly.Instance(compiled, { env: { progress() {} } }).exports.__wasm_call_ctors(); });
  const { runSearch } = await import(`${base}search-kernel.js`);
  const board = [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 2, 0, 0, 0], [0, 0, 1, 1, 2, 0, 0]];
  const searches = [];
  for (let i = 0; i < 6; i += 1) searches.push(round((await timed(() => runSearch('search_chaos', { board, connect: 4, currentPlayer: 1 }, 1, [6, 2, 4, 1, 3, 285714], {})))[0]));
  return { step: 'module', load: round(load), base64: round(base64), again: round(again), loop: round(loop), fromBase64: own === null ? null : round(own), compile: round(compile), start: round(start), searches };
}

const DECODERS = {
  book: ['perfect-book.js', 'decodePerfectBook'],
  strategy: ['perfect-strategy.js', 'decodePerfectStrategy'],
  classic: ['perfect-classic-policy.js', 'decodePerfectClassicPolicy'],
  chaos: ['perfect-chaos-complete.js', 'decodePerfectChaosCompletePolicy'],
};

/** The same checks of the ten-byte tables with two halves of 32 bits for a key instead of a BigInt. */
function plainTen(bytes, header) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), count = (bytes.byteLength - header) / 10;
  let low = 0, high = -1;
  for (let i = 0, o = header; i < count; i += 1, o += 10) {
    const l = view.getUint32(o, true), h = view.getUint32(o + 4, true), mask = bytes[o + 8], outcome = view.getInt8(o + 9);
    if (h < high || (h === high && l <= low)) throw new Error('order');
    if (h >= 1 << 24 || mask === 0 || (mask & 0x80) !== 0 || outcome < -1 || outcome > 1) throw new Error('entry');
    low = l; high = h;
  }
  return count;
}
/** And those of the Chaos tables. */
function plainChaos(bytes) {
  const count = (bytes.byteLength - 24) / 24, words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4), rows = bytes[9], columns = bytes[10];
  let a = -1, b = 0, c = 0, d = 0, e = 0;
  for (let i = 0, w = 6, o = 24; i < count; i += 1, w += 6, o += 24) {
    const ml = words[w], mh = words[w + 1], ol = words[w + 2], oh = words[w + 3], r = bytes[o + 16], k = bytes[o + 17], code = bytes[o + 18], column = bytes[o + 19], outcome = (bytes[o + 20] << 24) >> 24;
    if ((ml & ol) !== 0 || (mh & oh) !== 0) throw new Error('overlap');
    if (!((r === rows && k === columns) || (r === columns && k === rows)) || code > 3 || (code === 0 ? column >= k : column !== 0) || outcome < -1 || outcome > 1) throw new Error('entry');
    const shape = r * 16 + k;
    if (shape < a || (shape === a && (mh < b || (mh === b && (ml < c || (ml === c && (oh < d || (oh === d && ol <= e)))))))) throw new Error('order');
    a = shape; b = mh; c = ml; d = oh; e = ol;
  }
  return count;
}

/** One table: its hash, the check of every entry when the code is cold and again when it is warm, and lookups. */
export async function table(base, kind, name, read) {
  const [file, name_] = DECODERS[kind], decode = (await import(`${base}${file}`))[name_];
  const [reading, bytes] = await timed(() => read(name));
  const [hash] = await timed(() => crypto.subtle.digest('SHA-256', bytes));
  const [cold, decoded] = await timed(() => decode(bytes));
  const [warm] = await timed(() => decode(bytes));
  const plain = kind === 'chaos' ? () => plainChaos(bytes) : () => plainTen(bytes, kind === 'classic' ? 24 : 12);
  const [plainCold, count] = await timed(plain), [plainWarm] = await timed(plain);
  if (count !== decoded.entryCount) throw new Error(`${name}: ${count} entries, not ${decoded.entryCount}`);
  let lookups = null;
  if (kind !== 'chaos') {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), header = kind === 'classic' ? 24 : 12, find = decoded.lookup.length === 1 ? decoded.lookup : decoded.lookupKey;
    const keys = Array.from({ length: 4000 }, (_, i) => view.getBigUint64(header + 10 * Math.floor((i * 7919) % count), true));
    const [first] = await timed(() => find(keys[0])), [all] = await timed(() => { for (const key of keys) if (!find(key)) throw new Error('lookup'); });
    lookups = [round(first), round(all / keys.length)];
  }
  return { step: name, bytes: bytes.byteLength, entries: count, read: round(reading), hash: round(hash), cold: round(cold), warm: round(warm), plainCold: round(plainCold), plainWarm: round(plainWarm), lookups };
}
export const TABLES = [
  ['book', 'assets/perfect-book.bin'], ['strategy', 'assets/perfect-strategy.bin'], ['classic', 'data/perfect-classic/7x6-c4-role1.bin'], ['classic', 'data/perfect-classic/7x6-c4-role2.bin'],
  ['chaos', 'data/perfect-chaos-complete/5x6-c3-role2.bin'], ['chaos', 'data/perfect-chaos-complete/4x5-c4-role2.bin'], ['chaos', 'data/perfect-chaos-complete/6x4-c4-role2.bin'],
  ['chaos', 'data/perfect-chaos-complete/5x5-c4-role2.bin'], ['chaos', 'data/perfect-chaos-complete/4x6-c4-role2.bin'],
];

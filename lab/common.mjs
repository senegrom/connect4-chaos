import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { decodePerfectClassicRecords } from '../src/perfect-classic-format.js';

const catalog = new URL('../data/perfect-classic/', import.meta.url);
export const manifest = JSON.parse(readFileSync(new URL('manifest.json', catalog), 'utf8'));

/** One policy of the catalog, read, hashed and decoded as the gate does it, with the time each took. */
export function load(name) {
  const [size, role] = name.split(':');
  const [rows, columns] = size.split('x').map(Number);
  const entry = manifest.policies.find((p) => p.rows === rows && p.columns === columns && p.role === Number(role));
  if (!entry) throw new Error(`no policy ${name}`);
  const start = performance.now();
  const bytes = readFileSync(new URL(entry.file, catalog));
  const read = performance.now();
  if (createHash('sha256').update(bytes).digest('hex') !== entry.sha256) throw new Error('hash');
  const hashed = performance.now();
  const policy = decodePerfectClassicRecords(bytes, entry);
  const decoded = performance.now();
  return { entry, policy, ms: { read: read - start, hash: hashed - read, decode: decoded - hashed } };
}
export const seconds = (ms) => Math.round(ms) / 1000;
export const memory = () => {
  const { rss, heapUsed, arrayBuffers, external } = process.memoryUsage();
  const mb = (bytes) => Math.round(bytes / 2 ** 20);
  return { rssMB: mb(rss), heapMB: mb(heapUsed), buffersMB: mb(arrayBuffers), externalMB: mb(external) };
};

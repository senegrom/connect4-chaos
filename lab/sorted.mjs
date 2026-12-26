// The committed catalog with its largest policies first, as another manifest beside the first: the runner takes them in this order.
import { readFileSync, writeFileSync } from 'node:fs';
const folder = 'data/perfect-classic/';
const manifest = JSON.parse(readFileSync(`${folder}manifest.json`, 'utf8'));
manifest.policies.sort((a, b) => b.closureStates - a.closureStates);
writeFileSync(`${folder}lab-largest-first.json`, JSON.stringify(manifest));
console.log('largest first:', manifest.policies.slice(0, 6).map((p) => `${p.rows}x${p.columns}:${p.role}`).join(' '));

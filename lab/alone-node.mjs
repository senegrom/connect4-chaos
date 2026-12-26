//   node lab/alone-node.mjs <recording.json> [seconds for each line] [16x1,64x8,...]
import { readFileSync } from 'node:fs';
import { load, report } from './alone.mjs';
import { watchTimers } from './common.mjs';

watchTimers();
const sizes = process.argv[4]?.split(',').filter(Boolean).map((part) => part.split('x').map(Number));
await report(load(JSON.parse(readFileSync(process.argv[2], 'utf8'))), Number(process.argv[3] ?? 1.5), console.log, sizes);

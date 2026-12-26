// What one run of the gate said. usage: node lab/gate-summary.mjs LABEL FOLDER EXITCODE
import { readFileSync } from 'node:fs';
const [label, folder, code] = process.argv.slice(2);
if (code !== '0') {
  console.log(`GATE ${label} FAILED`, readFileSync(`${folder}/gate.err`, 'utf8').slice(-600));
} else {
  const s = JSON.parse(readFileSync(`${folder}/gate.json`, 'utf8'));
  const largest = s.replay.filter((r) => r.rows === 7 && r.columns === 6).map((r) => r.exactNodes.toLocaleString());
  console.log(`GATE ${label}: ${(s.elapsedMs / 1000).toFixed(1)} s, ${s.policyCount} policies, ${s.exactNodes.toLocaleString()} positions, table bits ${s.verifyTableBits}, workers ${s.workers}; 7x6: ${largest.join(' and ')}`);
}

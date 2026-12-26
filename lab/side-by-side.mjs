// The strategy proof as it is, and with the 5x7 win beside it instead of after it. usage: node lab/side-by-side.mjs prove|both
import { spawn } from 'node:child_process';
const run = (...args) => new Promise((resolve) => {
  const start = performance.now();
  spawn(process.execPath, args, { stdio: ['ignore', 'ignore', 'inherit'] }).once('close', (code) => {
    console.log(`  ${args.slice(0, 2).join(' ')}: ${((performance.now() - start) / 1000).toFixed(1)} s, exit ${code}`);
    resolve();
  });
});
const start = performance.now();
const prove = ['scripts/perfect-strategy.mjs', 'prove', '--input', 'assets/perfect-strategy.bin'];
if (process.argv[2] === 'both') await Promise.all([run(...prove), run('scripts/perfect-chaos-win.mjs')]);
else { await run(...prove); await run('scripts/perfect-chaos-win.mjs'); }
console.log(`strategy proof and 5x7 win, ${process.argv[2] === 'both' ? 'side by side' : 'one after the other'}: ${((performance.now() - start) / 1000).toFixed(1)} s`);

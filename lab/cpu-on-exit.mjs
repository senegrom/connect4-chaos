// Loaded into every Node process of a measurement: says at its end how much processor time it took itself.
import { appendFileSync } from 'node:fs';
import { isMainThread } from 'node:worker_threads';
if (isMainThread && process.env.CPU_LOG) {
  process.on('exit', () => {
    const { user, system } = process.cpuUsage();
    appendFileSync(process.env.CPU_LOG, `${JSON.stringify({ pid: process.pid, argv: process.argv.slice(1, 4), cpu: (user + system) / 1e6, wall: process.uptime() })}\n`);
  });
}

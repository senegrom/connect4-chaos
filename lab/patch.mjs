// Makes scripts/lab-replay.mjs: the gate's own replay with one opening, through which a measurement can hand in another
// solver. Nothing else changes. With `page` as first argument it also makes the gate itself call the page's solver, in
// the folder given (a copy of the repository).
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { orderedSource } from './order-patch.mjs';

const [mode, folder = '.'] = process.argv.slice(2);
const file = join(folder, 'scripts/perfect-classic-policy.mjs');
const source = readFileSync(file, 'utf8');
const once = (text, from, to) => {
  if (text.split(from).length !== 2) throw new Error(`not found exactly once: ${from}`);
  return text.replace(from, to);
};
if (mode === 'hook') {
  writeFileSync(join(folder, 'scripts/lab-replay.mjs'),
    once(source, 'const exact = createExactSolver(geometry, {', 'const exact = (options.makeExact ?? createExactSolver)(geometry, {'));
} else if (mode === 'page') {
  let text = once(source, 'const exact = createExactSolver(geometry, {', 'const exact = createPageSolver(geometry, {');
  text = once(text, "import { isEntryPoint } from './entry-point.mjs';", "import { isEntryPoint } from './entry-point.mjs';\nimport { createPageSolver } from '../lab/page-solver.mjs';");
  writeFileSync(file, text);
} else if (['learn', 'fresh', 'halve', 'slow', 'slower', 'threats', 'both'].includes(mode)) {
  writeFileSync(file, orderedSource(source, mode));
} else throw new Error('hook, page, learn, fresh, halve, threats or both');

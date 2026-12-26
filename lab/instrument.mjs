// A copy of src in which named functions say when they begin and end: node lab/instrument.mjs <folder>
import { cpSync, readFileSync, rmSync, writeFileSync } from 'node:fs';

const BIG = 'checks with BigInt';
const PARTS = {
  'ai-worker.js': { positionAlreadyTerminal: 'checks', chaosProofConfiguration: 'checks', proofTelemetry: 'answer', combineProofWork: 'answer', usesOpeningBook: 'checks', usesPerfectStrategy: 'checks' },
  'ai.js': {
    validateSearchPosition: 'checks', validateClassicTurn: 'checks', terminalResult: 'checks', repetitionHistoryIsFresh: 'checks', exactChaosEndgame: 'checks',
    chooseEasy: 'quick look of Easy', enforceTacticalSafety: 'safety check', preferImmediateWin: 'win at once', recurringPositions: 'history', searchResult: 'answer',
  },
  'bitboard.js': { isBitboardPosition: BIG, boardToBitboard: BIG, terminalPositionResult: BIG, hasPlausiblePieceCounts: BIG, hasValidTurnCounts: BIG, exactTableResult: 'table', canonicalPosition: 'table' },
  'classic-geometry.js': { boardToClassicBitboard: BIG, canonicalClassicPosition: 'table' },
  'classic-solver.js': { isExactClassicPosition: BIG, validateTurnCounts: BIG, terminalResult: BIG, reportProgress: 'reports' },
  'chaos-solver.js': { validateChaosPosition: 'checks', chaosBoardWinner: 'checks', solveChaosPosition: 'answer' },
  'chaos-proof.js': { solveChaosProofPosition: 'answer' },
  'search-kernel.js': { runSearch: 'request and answer' },
  'perfect-chaos-runtime.js': { choosePerfectChaosMove: 'table', isPerfectChaosVariant: 'checks' },
  'perfect-classic-runtime.js': { choosePerfectClassicMove: 'table', isPerfectClassicVariant: 'checks', usesPerfectClassicPolicy: 'checks' },
};
// A folder that is there already, the src of a built site, is changed in place.
const folder = process.argv[2];
if (process.argv[3] !== 'here') {
  rmSync(folder, { recursive: true, force: true });
  cpSync('src', folder, { recursive: true });
}
PARTS['search-kernel.js'].start = 'start of the module';
// The tables stay where the modules look for them: ../assets and ../data.
for (const [file, functions] of Object.entries(PARTS)) {
  let text = readFileSync(`${folder}/${file}`, 'utf8');
  for (const [name, part] of Object.entries(functions)) {
    const found = [...text.matchAll(new RegExp(`^(export )?function ${name}\\(`, 'gm'))];
    if (found.length !== 1) throw new Error(`${file}: ${name} found ${found.length} times`);
    text = text.replace(found[0][0], `function ${name}__(`);
    text += `\n${found[0][1] ?? ''}function ${name}(...given) { LAB.enter('${part}', '${name}'); try { return ${name}__(...given); } finally { LAB.leave(); } }\n`;
  }
  writeFileSync(`${folder}/${file}`, text);
}
console.log(`${folder}: ${Object.values(PARTS).reduce((sum, functions) => sum + Object.keys(functions).length, 0)} functions`);

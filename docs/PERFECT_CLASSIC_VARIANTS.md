# Perfect classic play on boards through 7×7

This project ships game-theoretically exact, non-Chaos Connect Four infrastructure for the classic boards from 4×4 through 7×7; the app itself allows boards up to 10×10, and Perfect classic play stops at 7×7. The existing standard 6×7 strategy remains unchanged; the variable-board pipeline adds exact solving, compact selected-policy closures, independent replay, lazy runtime loading and configuration-gated UI support for the other dimensions.

Committed coverage is fourteen of the fifteen non-standard boards. Only 7×7 lacks a policy, so the catalog has no 7×7 entry and the setup interface (`supportsPerfectClassicConfig` in `src/engine.js`) offers Perfect on every board through 7×7 except that one. The generalized solver itself handles 7×7; what is missing is a certificate, because a 7×7 closure at the usual 24-cell handoff runs to roughly 10⁷–10⁸ states, which is neither generatable nor shippable as a lazy-loaded policy.

The generalized solver supports every connect length that fits a board. The committed root-value matrix, production policy catalog and browser setup currently focus on ordinary Connect Four (`connect = 4`).

## Exact position model

`src/classic-solver.js` hands a position to `search/exact.blood`, which stores it with two mover-relative bit masks:

- `current`: pieces belonging to the side to move;
- `mask`: every occupied cell.

Each column reserves one sentinel bit, so every board through 7×7 fits in at most 56 bits. The representation retains the board dimensions and connect length outside the position key. Horizontal reflection is canonicalised before transposition lookup.

The exact search has no heuristic leaf evaluation. It reaches one of three proved values:

- `1`: the side to move can force a win;
- `0`: the side to move can force a draw but not a win;
- `-1`: the opponent can force a win.

The search uses mover-relative null-window alpha-beta, immediate-win detection, exact forced blocks and double threats, horizontal symmetry, bounded-memory lower/upper transposition records, and deterministic move ordering. Reaching a configured node boundary throws `CLASSIC_EXACT_NODE_LIMIT`, unless the caller passes what looking ahead has found, as Brutal does: it then gets the best drop known by then, not marked as solved. An unfinished search is never converted into a draw or Perfect result.

```js
import { solveClassicPosition } from './src/classic-solver.js';

const result = solveClassicPosition({
  board,
  currentPlayer,
  connect: 4,
  chaosMode: false,
});
```

The returned object uses the same telemetry shape as the other engines and includes `value`, `action`, `nodes`, `tableHits` and `solved: true`.

## Native engines

Two C++20 programs support reproducible proof work. Both run the one exact W/D/L transposition search in `native/classic-exact.hpp`:

- `native/perfect-classic.cpp` solves arbitrary positions and empty-board roots.
- `native/perfect-classic-policy.cpp` selects one exact AI action at each reachable AI decision while retaining every legal opponent continuation.

Both programs take dimensions and connect length at runtime. Neither checks the other. `npm run classic:verify` compares the solver's root values on small boards with known results, three of them published. The policy generator reuses the search across the complete selected closure, but its output is not accepted merely because generation completed: every candidate policy must pass the independent JavaScript replay described below.

```bash
npm run classic:verify
npm run classic:solve -- --rows 4 --columns 6 --connect 4
npm run classic:policy:verify
```

## Selected optimal-policy closures

A complete policy is generated separately for the AI playing the first and second starting roles.

At an AI state:

1. the native exact solver determines the state value and every optimal move;
2. a deterministic optimal move is selected, preferring the move with the smallest distinct opponent continuation frontier;
3. the canonical position key, one-column move mask and exact outcome are written to the policy.

At an opponent state, every legal column is retained. Terminal wins and draws are recorded by the closure replay, while non-terminal descendants continue until an AI-turn handoff state reaches the configured number of remaining cells. The handoff is solved exactly at runtime and during verification.

This is not an opening book containing only likely play. It is a strategy closure against every legal opponent response reachable under the selected AI strategy.

## Binary policy format

`src/perfect-classic-format.js` decodes the fail-closed `C4VPOL1` format, and `src/perfect-classic-policy.js` adds the board lookup and the catalog loader the page uses. The release gate replays the catalog through the format module alone. The header records:

- rows, columns and connect length;
- first-player or second-player AI role;
- exact-solver handoff boundary;
- empty-board value;
- policy entry count and replay closure count.

Each fixed-size record contains a horizontally canonical mover-relative position key, exactly one selected column bit and its exact mover-relative outcome. The decoder rejects malformed dimensions, unsupported roles, ambiguous moves, out-of-range keys, unsorted records, duplicates and metadata mismatches.

`data/perfect-classic/manifest.json` is the runtime catalog. Each accepted policy record includes its file path, SHA-256 digest, byte length, closure statistics and independent replay summary. A configuration is advertised only when its committed catalog entry and binary policy are present.

## Independent replay and exact handoff

`scripts/perfect-classic-policy.mjs` independently replays each candidate policy:

- policy actions are decoded by the format module, as the page decodes them, and applied by a separate transition implementation;
- every legal opponent action is explored;
- every policy record must be reachable, and every reachable pre-handoff AI state must have exactly one record;
- terminal outcomes and stored record values must agree;
- every reached handoff position is re-solved by a separately written JavaScript null-window solver;
- the recomputed empty-board value and closure-state count must match the binary header;
- the policy file hash must match its manifest entry, and the file must sit beside the manifest.

A replay on its own proves a lower bound: the policy forces at least its stored root value against every opponent. The release gate, `scripts/verify-perfect-classic-parallel.mjs`, therefore also requires both starting roles of every board, requires role 1's proved value to equal minus role 2's, and requires that value to equal `data/perfect-classic-root-values.json`. For a game value `v`, role 1 proves `v1 ≤ v` and role 2 proves `v2 ≤ -v`, so `v1 = -v2` pins both to the exact value; the published table then checks it against an outside solution. What needs no replay it checks before starting any, so a malformed catalog fails in seconds: both starting roles of every board, a published value for each board, no standard 6×7 policy (that board is played from its own strategy), declared root values that pair and match the published one, and the length and SHA-256 of every policy file. A replay must prove exactly the value its manifest entry declares, so those values decide the pair check before the replays confirm it.

What the replay does not re-establish is that each stored move is the best available after an opponent's mistake. A stored outcome must equal what the policy forces from that position, but a lower outcome paired with a weaker move would pass too; that every stored move is optimal rests on the native generator's exact search.

The replay exact solver uses a fixed-size direct-mapped transposition table. Replacement collisions can increase work but cannot create false hits. Memory is deterministic, and a configured node limit fails the proof rather than weakening it. It keeps the board in two 32-bit numbers: with BigInt it took 25 times as long. It first tries the drops that decided other positions, which halves the positions it searches and can change no value. CI replays all 28 on every push to main and every pull request, in two to five minutes on four workers, and Pages waits for it. `tests/perfect-classic-replay-solver.test.js` holds it to the page's own classic solver on every board size and connect length.

Useful commands:

```bash
# Generation, the small native references and merge-manifests live in their
# own script.
node scripts/perfect-classic-policy-generator.mjs generate \
  --rows 7 --columns 7 --connect 4 \
  --role both --handoff-remaining 24 \
  --output generated/perfect-classic-7x7-c4

node scripts/perfect-classic-policy.mjs verify-reference \
  --reference data/perfect-classic/manifest.json

# The same replay, one process per policy, followed by the role-pair and
# published-value checks. The release gate and `npm run
# classic:policy:verify-reference` run this form: the sequential replay above
# checks neither, so a catalog it passes can still fail the gate. The
# sequential form remains for a board the published table does not cover.
node scripts/verify-perfect-classic-parallel.mjs \
  --reference data/perfect-classic/manifest.json \
  --workers 4
```

## Browser runtime

The worker routing has three exact paths for non-Chaos Perfect play:

1. the existing verified 6×7 policy and bitboard endgame solver;
2. the matching variable-board `C4VPOL1` policy above its handoff;
3. the generalized exact solver at and below the handoff.

The matching policy is lazy-loaded using rows, columns, Connect Four rules and whether the AI is the first or second player. Missing, malformed or uncovered early policy data produces an explicit error; it never falls back to bounded or heuristic search. Every catalog policy hands off at 24 empty cells, or at the whole board when it has fewer (a test pins this against the catalog), so a move at or below that loads neither the catalog nor the policy: the exact solver answers it alone (`usesPerfectClassicPolicy` in `src/perfect-classic-runtime.js`). The setup interface exposes Perfect for a non-Chaos dimension only when the committed catalog actually contains both role policies for it, which today means every board from 4×4 through 7×6 plus standard 6×7.

## Published Connect Four root values

`data/perfect-classic-root-values.json` records the published game-theoretic values for all sixteen boards from 4×4 through 7×7. The 7×7 draw has also been confirmed independently by this project's own solver (2026-08-24): a depth-3 decomposition into 121 journaled leaves, 1,027,205,515,941 nodes in total, agreeing with the published value.

| Rows × columns | 4 columns | 5 columns | 6 columns | 7 columns |
|---|---:|---:|---:|---:|
| 4 rows | Draw | Draw | Second-player win | Draw |
| 5 rows | Draw | Draw | Draw | Draw |
| 6 rows | Draw | Draw | Second-player win | First-player win |
| 7 rows | Draw | Draw | First-player win | Draw |

The repository stores values from the first player's perspective: `1` for a first-player win, `0` for a draw and `-1` for a second-player win. Policy generation requires the first-player role to match this matrix and the second-player role to match its negation, and the release gate checks the replayed values of the committed catalog against the same matrix.

### Exact enumerations

Since 2026-09-02 the pair-scheduled solver (`native/perfect-chaos-paired.cpp
--classic`, the Chaos engine minus transform edges) also enumerates classic
boards outright, giving full value tables rather than selected closures.
Every root below reproduces the published value; the counts are mirror-
canonical reachable states.

| Board | Value | Canonical states | Wins / draws / losses (mover's view) |
|---|---|---:|---|
| 4×4 connect 3 | First-player win | 11,978 | 9,312 / 161 / 2,505 |
| 4×4 | Draw | 67,163 | 19,341 / 42,405 / 5,417 |
| 4×5 | Draw | 1,551,317 | 695,631 / 633,618 / 222,068 |
| 4×6 | Second-player win | 34,820,331 | 19,456,995 / 9,048,547 / 6,314,789 |
| 5×5 | Draw | 25,366,620 | 13,650,417 / 7,041,534 / 4,674,669 |
| 5×6 | Draw | 942,717,323 | 598,816,846 / 145,930,996 / 197,969,481 |
| 6×6 | Second-player win | 21,825,264,228 | 14,818,091,781 / 2,128,389,683 / 4,878,782,764 |
| 5×7 | Draw | 34,796,636,011 | 24,481,279,317 / 2,820,192,909 / 7,495,163,785 |

The 5×7 board is a draw under classic rules and a first-player win under
Chaos rules (docs/PERFECT_CHAOS.md): the transforms change the value. These
tables are the exact-label corpus for the neural tier (docs/NEURAL_CHAOS.md).

## Generation

`npm run classic:solve` produces exact empty-board values and diagnostic search statistics.

`npm run classic:policy:generate -- --rows R --columns C --connect 4` runs the production pipeline for one board:

1. generate both starting-role policies with no clock cutoff;
2. independently replay each complete selected closure and exact handoff;
3. verify the published root value;
4. hash the policy files and write the board's manifest.

`node scripts/perfect-classic-policy.mjs verify-reference --reference <manifest.json>` replays a board's manifest again. `node scripts/perfect-classic-policy-generator.mjs merge-manifests --input <manifest.json> ... --output <catalog.json>` merges accepted board manifests into one deterministic runtime catalog. A GitHub Actions matrix once ran these steps for every board from 4×4 through 7×7; it was retired, and boards are now regenerated by hand.

Standard 6×7 is excluded from this pipeline because it has its own oracle-generated strategy, with a proof of its own (docs/PERFECT_PLAY.md). A timeout, node-limit exit, closure-limit exit, replay mismatch or missing artifact fails the run. No partial or heuristic result is promoted as Perfect.

## Correctness coverage

Automated tests and proof jobs cover:

- exhaustive comparison with independent array minimax on every reachable 2×3 Connect-2 and 3×3 Connect-3 state;
- exact late-game samples across all sixteen 4×4–7×7 dimensions;
- horizontal reflection and input immutability;
- malformed-position and deterministic node-limit rejection;
- binary policy validation;
- mirrored move lookup through the page's own route, over every committed closure except 7×6 (`tests/perfect-classic-policy.test.js`);
- policy use without allocating a search table;
- exact runtime handoff;
- native policy synthesis on complete small games;
- independent replay of both starting roles;
- published root-value agreement, including the 4×6 second-player win.

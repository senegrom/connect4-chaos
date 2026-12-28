# The search

Everything Medium, Hard, Brutal and Perfect compute on your device, in [Blood](https://blood-lang.org), compiled to one
WebAssembly module of 126 KB (71 KB as it is sent). `src/search-wasm.js` carries it to the AI worker, and
`src/search-kernel.js` calls it. The rules of play, the choice between the routes to a move, the checks of a position and
the last safety check of a move stay in JavaScript (`src/ai.js`, `src/ai-worker.js`), as does Easy, which does not search.

| File | What it holds |
|---|---|
| `cells.blood`, `board.blood` | a board of up to 10×10 cells as bit sets: drops, turns, lines, the evaluation |
| `place.blood`, `lines.blood` | a position as the two depth-limited searches keep it up to date from move to move, and all its lines at once |
| `bounded.blood`, `table.blood` | what else the next two share |
| `chaos.blood`, `classic.blood` | the depth-limited searches: Chaos on any board, and classic on any but Connect 4 on 6×7 |
| `grid.blood` | a classic board of up to 7×7 cells in one word, for the next two |
| `standard.blood` | the depth-limited search of Connect 4 on 6×7 |
| `exact.blood` | the exact search of classic positions |
| `graph.blood` | Chaos as a finite graph: the exact endgame, and bounds from looking some drops ahead |
| `web/` | the calls the page makes |
| `proof/` | a program of its own: a second opinion on every decision stored for Perfect in Chaos ([what it found](../docs/PERFECT_CHAOS.md#a-second-opinion-on-every-decision)) |

## Changing it

    npm run search:build     # compiles it and writes src/search-wasm.js
    npm test                 # among others tests/search-*.test.js
    cd search
    blood check && blood lint && BLOOD_QUERY_V2_COLD=1 blood test

This needs Blood 0.0.21, as `blood` or the command in the environment variable `BLOOD`. The setting before `blood test`
makes it start from scratch: this version can reuse outdated results after some edits
([issue 2519](https://github.com/anomalyco/blood/issues/2519)). `search:build` does so by itself.

**The answers are pinned.** `tests/search-numbers.test.js` holds the search to its numbers on some 230 positions: the
move, the score, the depth, the positions visited and the table hits. They were recorded from the JavaScript search that
this one replaced, and again where Brutal was meant to change: all its answers, with the exact classic solver's counts,
when it began to look further, and those in Chaos when it began to try the moves in an order of its own. A faster search
passes, and one that looks at other positions does not. After a deliberate change, record them again with
`node scripts/search-numbers.mjs` and look at what became different. `tests/search-references.test.js` has to pass in
any case: it compares with a plain minimax and with the JavaScript solvers kept in `tests/reference/`.

**So is the module.** CI compiles the search again, on Linux on x86-64, and refuses a commit whose module is not, byte
for byte, what comes out there. It takes Blood 0.0.21 and LLVM 21.1.8, whose `clang` and `wasm-ld` the environment
variables `BLOOD_CC` and `BLOOD_WASM_LD` name. Another version of either has to change in `search/workspace.blood`, in
the job `search` of `.github/workflows/ci.yml` with its test in `tests/release-gate.test.mjs`, and on this page, before
the module is built again. Windows and ARM machines can give a module that plays the same in slightly other bytes: the
one to commit has to come from Linux on x86-64.

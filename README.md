# Connect 4: Chaos Edition

A polished, dependency-light browser implementation of Connect Four with configurable boards, optional flip-and-rotate Chaos moves, accessible controls, several search-based AI levels, a neural opponent, and exact-play tooling.

[Play the current build](https://senegrom.github.io/connect4-chaos/)

![A Chaos game against the Hard AI, with the transform toolbar under the board](assets/social-preview.png)

## Highlights

- **Game-first interface** — the board and primary controls stay prominent on desktop and mobile, while advanced settings remain available without crowding play.
- **Configurable rules** — choose the number of rows, columns and pieces needed to connect.
- **Chaos Mode** — players may drop a piece, flip the board, rotate clockwise or rotate counter-clockwise. Gravity is reapplied after every transformation.
- **Local and computer play** — play against another person, against Easy, Medium, Hard or Brutal search, against Perfect play where a certificate exists, or against the Neural opponent.
- **Perfect classic variants** — non-Chaos Connect Four boards from 4×4 through 7×6 use verified role-specific policies with an exact endgame handoff; standard 6×7 keeps its oracle-generated strategy, whose closure is replayed. Only 7×7 is still uncertified.
- **Perfect Chaos on solved boards** — eleven Chaos Mode boards from 4×4 to 5×6, at Connect 3, 4 and 5, are solved completely for both starting roles and on either side (4×5 as well as 5×4), so Perfect is available there with no search and no handoff.
- **Neural opponent** — an AlphaZero-style network with a look-ahead search runs in the browser on WebGPU, or on WebAssembly where there is no usable GPU, on any board up to 10×10. It is an approximately 135 MB download that the page asks about first, normally cached by your browser. The analysis panel shows the neural opponent's win/draw/loss estimate from its search and, under it in smaller type, "Network alone": the network's own output for the same position, without search. Both show live while it searches, then for the position its move made, and Undo or a reload brings them back with that position.
- **Certified Chaos prefix** — standard 6×7 Chaos Mode has an independently replayed non-losing policy certificate for both starting roles through **16 placed pieces**. It is a result, not an opponent: Brutal plays far better by searching from its first move ([why](docs/PERFECT_CHAOS.md#why-brutal-does-not-play-it)).
- **Exact Chaos endgames** — eligible late-game Chaos positions with six or fewer empty cells are solved as complete loopy game graphs rather than ordinary depth-limited trees.
- **Transparent telemetry** — search depth, nodes, exact proof status and the neural network's win/draw/loss estimate are shown without presenting bounded search or an estimate as solved play.
- **Accessible interaction** — keyboard support, touch guidance, ARIA labels, live announcements, strong focus states and reduced-motion support are built in.
- **No runtime framework** — the shipped game is plain HTML, CSS and JavaScript, and its AI search is WebAssembly compiled from [Blood](search/README.md). The only vendored library is the ONNX runtime behind the neural opponent, loaded on demand. Development checks need Node.js, Python 3 and a C++20 compiler, which `npm run ci` and the exact-table generators use to build the native solvers.

## Quick start

The development server needs only Node.js. `npm run check` also parses the Python sources and `npm run ci` runs Python 3 tests, so `python3` must be on the path. `npm run ci` also compiles and runs the native C++20 solvers, as the table generators do, so it needs `g++` or `clang++` on the path, or `CXX` naming a compiler; without one, `npm test` skips the native tests and `npm run ci` stops at `classic:verify`.

```bash
npm install
npm run dev
```

Open the address printed by the server, normally `http://127.0.0.1:4173`.

The static application can also be served by any ordinary web server. ES modules and web workers should be loaded over HTTP rather than by opening `index.html` directly from the filesystem.

## Rules

Players alternate turns. A turn may be one of the following:

1. Drop a piece into a non-full column.
2. Flip the board vertically, then let every piece fall under gravity.
3. Rotate the board clockwise or rotate counter-clockwise, then reapply gravity.

The first player to connect the configured number of pieces wins. A Chaos transformation that creates winning lines for both players is lost by the player who made that transformation. A full board with no winner is a draw. The same settled board with the same player to move appearing for the third time is also an automatic draw.

## AI levels

| Level | Behaviour |
|---|---|
| Easy | Immediate tactical wins and blocks, then a legal move with controlled randomness. |
| Medium | Bounded iterative-deepening search with tactical extensions. On classic 6×7 it plays the solved opening book through ply 8 and solves the last 16 empty cells exactly. In Chaos Mode, on boards of up to 42 cells, a one-drop bounded proof can settle the position or overrule a move it proves losing, and an endgame with six or fewer empty cells is solved exactly when its game graph fits the state limit. |
| Hard | As Medium, searching deeper: on classic 6×7 with larger transposition tables and an exact solve of the last 20 empty cells, and in Chaos Mode with a proof two drops deep. |
| Brutal | As Hard, but a number of positions says how far it looks instead of a fixed depth, so it sees further where there are fewer moves. On classic 6×7 it tries to solve the round exactly as soon as the opening book ends, and on other classic boards of up to 7×7 cells once 34 cells are left; where that takes too many positions, it plays the best move it knows by then. Its Chaos proof has a larger state limit. |
| Perfect | Game-theoretically exact play wherever a certificate exists: non-Chaos Connect Four on the 14 verified boards from 4×4 through 7×6 plus standard 6×7, and Chaos Mode on the eleven completely solved boards listed below, on either side. |
| Neural | A trained network with a look-ahead search, run on your device after an approximately 135 MB download, normally cached by your browser. Its search runs for about 1.5 s a move and never fewer than its minimum (16 simulations on WebAssembly; 64 on WebGPU, which searches eight positions at a time), so a slow phone, or a GPU busy with other work, takes longer over its move, and Move now waits for that minimum. A strong general opponent on large boards, but not exact. Its analysis is the network's win/draw/loss estimate, not a proof. |

Perfect is enabled only where every adversarial continuation from the empty board is connected to a verified policy or an exact solved region. In Chaos Mode that condition is met on the eleven completely solved boards listed below, whichever side a round starts on; every other Chaos board falls back to Brutal. Tables over 8 MB are downloaded only after an explicit prompt, and kept while the game's AI worker stays open; your browser may also cache them.

## Perfect play

Perfect uses only proved results. The proofs, formats and verification commands are in the docs:

- **Classic Connect Four from 4×4 through 7×6.** The fourteen non-standard boards play verified role-specific policies with an exact endgame handoff. Each policy is replayed independently, and the two starting roles of every board must prove opposite values, which pins the exact game value. See [PERFECT_CLASSIC_VARIANTS](docs/PERFECT_CLASSIC_VARIANTS.md).
- **Standard 6×7.** A solved opening book, a deterministic strategy for both starting roles and an exact late-game solver; the strategy's closure is replayed against every legal opponent continuation. See [PERFECT_PLAY](docs/PERFECT_PLAY.md).
- **Chaos Mode.** Flips and rotations can revisit positions, so the exact model is a game graph rather than a tree. Eleven boards are solved completely for both starting roles: 4×4 (connect 3 and 4), 4×5 (3, 4 and 5), 4×6 (3 and 4), 4×7 (3), 5×5 (3 and 4) and 5×6 (3), the seven that are not square on their other side as well. Their certificates are replayed through the game engine itself, and a second solver has found every one of their 7,337,515 decisions right ([how](docs/PERFECT_CHAOS.md#a-second-opinion-on-every-decision)). On standard 6×7 a layered certificate, which no opponent plays, proves that neither role can be made to lose before 16 pieces are placed; late positions with six or fewer empty cells are solved exactly. See [PERFECT_CHAOS](docs/PERFECT_CHAOS.md).

## Commands

| Command | Purpose |
|---|---|
| `npm run dev` | Start the local static server. |
| `npm run check` | Parse-check every tracked JavaScript and Python file. |
| `npm test` | Run the Node.js test suite. |
| `npm run ci` | Run source checks, tests and compact exact solver verification, which compiles the native solvers. |
| `npm run test:coverage` | Run tests with Node's coverage report. |
| `npm run test:browser` | Exercise the built application in a real Chromium browser. |
| `npm run test:strength` | Score the shipped network and its search on positions with exactly one winning move; needs the model (`NEURAL_MODEL` or `NEURAL_MODEL_DOWNLOAD=1`). |
| `npm run search:build` | Compile the AI's search from `search/` into `src/search-wasm.js`; needs [Blood](https://blood-lang.org) 0.0.21. |
| `npm run search:check` | Compile it and compare, as CI does before every release. |
| `npm run strategy:verify` | Check that the committed standard 6×7 strategy is closed: a legal move for every position it can meet, and no other. |
| `npm run strategy:prove` | Prove every outcome that strategy stores by exact search, and with them the value of the game, in about two minutes on two cores. |
| `npm run classic:verify` | Check the native classic solver's root values on small boards, including the published 4×4–4×6 values. |
| `npm run classic:solve -- --rows R --columns C --connect 4` | Solve one classic board through 7×7 with the native engine; without the flags it solves standard 6×7. |
| `npm run classic:policy:verify` | Generate and independently replay complete small policy references. |
| `npm run classic:policy:generate -- --rows R --columns C --connect 4` | Generate both role policies for one classic board; `--rows` and `--columns` are required. |
| `npm run classic:policy:verify-reference` | Check the committed policy catalog as the release gate does: replay every policy, then pair the roles and compare the published values. It takes two to five minutes on its default two workers (`-- --workers N`). |
| `npm run chaos:prefix:verify-reference` | Independently replay and hash-check the committed 16-piece Chaos certificate. |
| `npm run chaos:prefix:reproduce` | Regenerate the committed Chaos prefix certificates from their rejection seeds and compare the files and summaries with the committed ones; the last yellow segment builds a 57-million-state graph. |
| `npm run chaos:complete:generate` | Compile the native complete Chaos solver, solve one board, emit and replay both role certificates. |
| `npm run chaos:complete:verify` | Independently replay the committed complete Chaos certificates. |
| `npm run chaos:win:verify` | Check the proof that the first player wins 5×7 Chaos: its strategy against everything the opponent can do. |

The tools a 6×7 Chaos Perfect label would build on - a W/D/L solver for a closed policy graph, the claim gate, and the scanner that bridged the prefix to the layered solver - were retired with nothing feeding them; [PERFECT_CHAOS_OPTIMALITY](docs/PERFECT_CHAOS_OPTIMALITY.md) and [CHAOS_BOUNDED_PROOF](docs/CHAOS_BOUNDED_PROOF.md) say which commits keep them.

## Documentation

| Document | What it covers |
| --- | --- |
| [PERFECT_PLAY](docs/PERFECT_PLAY.md) | The Perfect guarantee for standard 6×7 play, its proof boundary and binary formats |
| [PERFECT_CLASSIC_VARIANTS](docs/PERFECT_CLASSIC_VARIANTS.md) | Exact classic play on boards from 4×4 through 7×7: policies, root values, replay |
| [PERFECT_CHAOS](docs/PERFECT_CHAOS.md) | Chaos Mode's exact model, its solvers, the solved boards and the 6×7 prefix certificate |
| [PERFECT_CHAOS_OPTIMALITY](docs/PERFECT_CHAOS_OPTIMALITY.md) | What a non-losing certificate proves, and what a Perfect label needs beyond it |
| [CHAOS_BOUNDED_PROOF](docs/CHAOS_BOUNDED_PROOF.md) | The bounded loopy proofs behind the Chaos AI, and how to extend the prefix |
| [NEURAL_CHAOS](docs/NEURAL_CHAOS.md) | The neural opponent: network, search, training loop and datasets |
| [NEURAL_MODEL_RELEASES](docs/NEURAL_MODEL_RELEASES.md) | How a trained network is verified, published to R2 and pinned by the page |
| [neural-worker](docs/neural-worker.md) | Where neural inference runs in the browser, and how it recovers from failures |
| [neural-benchmark](docs/neural-benchmark.md) | The Neural versus Brutal benchmark and how to run it |
| [search](search/README.md) | The search behind Medium, Hard, Brutal and Perfect: how it is laid out, built and held to its answers |
| [browser-testing](docs/browser-testing.md) | The browser regression suites and how to run them locally |
| [WEBKIT_CI](docs/WEBKIT_CI.md) | The CSP guard the browser jobs run, the WebKit pin it came with, and what to do when a browser release regresses |
| [TRAINING_REVIEW_NOTES](docs/TRAINING_REVIEW_NOTES.md) | Notes from the review rounds of the training, dataset and Modal code |

## Project structure

```text
.
├── index.html, styles.css, manifest.json, favicon.svg, favicon.ico
├── cross-origin-isolation-worker.js   service worker that lets WebAssembly use threads
├── assets/
│   ├── social-preview.png             the link preview, a capture of the game
│   ├── perfect-book.bin, perfect-strategy.bin
│   └── neural/                        model.json (the R2 model's identity) and ort-<release>/, the vendored ONNX runtime
├── data/
│   ├── perfect-book.manifest.json, perfect-strategy.manifest.json
│   ├── perfect-classic-root-values.json
│   ├── perfect-classic/               manifest and 28 role policies
│   ├── perfect-chaos-complete/        manifest and 36 complete certificates
│   ├── perfect-chaos-wins/            the 5×7 proof; not part of the site
│   └── perfect-chaos-prefix/          the 6×7 prefix certificate, red/ and yellow/; not part of the site
├── docs/                              the twelve documents listed above
├── icons/                             app icons
├── native/                            C++20 solvers: perfect-classic*, perfect-chaos*
├── neural/                            training stack: GPU self-play, batched search, trainer,
│                                      arena, Modal app and loop driver
├── scripts/                           perfect-*.mjs generators and verifiers, Chaos table
│                                      tooling (*.py), site build, browser suites, dev server,
│                                      model publishing
├── search/                            the AI's search in Blood, compiled into src/search-wasm.js
├── src/                               engine, AI worker, exact-play runtimes, neural runtime,
│                                      download gate
├── tests/                             node --test suites
└── workers/model-cdn/                 Cloudflare Worker that serves the model from R2
```

## Testing and release discipline

The repository checks tactical play, board transformations, repetition handling, exact table validation, classic strategy closure, variable-board policy replay, hash-verified runtime loading, loopy-game retrograde behaviour, native/JavaScript agreement, binary certificate replay, keyboard/touch interaction and responsive layout.

GitHub Actions runs ordinary CI (Node, browser, native, security, training and network-strength jobs), the replay of the Perfect classic catalog and the replay of the Chaos prefix certificate. The site is assembled beside them, and Pages deploys it only after all of them pass on the same commit. Table generation runs on demand from the command line, so proof jobs remain explicit and their artifacts can be reviewed before promotion.

## Licence

Copyright © 2026 senegrom.

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE). `src/search-wasm.js` contains parts of Blood's standard library, whose MIT licence stands in the file.

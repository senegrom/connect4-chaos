# Perfect play in Chaos Mode

Chaos Mode is not an ordinary game tree. Flip and rotation actions do not add a piece, so positions can lead back to earlier positions. The implementation also ends a round automatically when the same board, with the same player to move, appears for the third time.

This document records the exact model, the verified solvers now in the repository, the completely solved small boards, the layered non-losing prefix certificate for standard 6×7, and the remaining proof work before the interface may honestly label full 6×7 Chaos play as **Perfect**.

## Completely solved boards

Small enough boards do not need a bounded prefix at all: the whole reachable graph fits in memory and can be solved outright. `data/perfect-chaos-complete/` holds those solutions, and Perfect is enabled in Chaos Mode exactly where they exist, whichever side of the board a round starts on.

### Solved values

| Board | Connect | Value | Canonical states | Maximum rank |
|---|---|---|---:|---:|
| 4×4 | 4 | Draw | 239,230 | 18 |
| 4×4 | 3 | First-player win | 31,523 | 13 |
| 4×5 / 5×4 | 4 | Draw | 8,312,306 | 22 |
| 4×5 / 5×4 | 3 | First-player win | 585,418 | 16 |
| 4×5 / 5×4 | 5 | Draw | 18,631,592 | 17 |
| 5×5 | 4 | Draw | 98,688,100 | 27 |
| 5×5 | 3 | First-player win | 3,017,155 | 17 |
| 5×5 | 5 | Draw † | 330,911,560 | 29 |
| 4×6 / 6×4 | 4 | Draw | 163,155,815 | 36 |
| 4×6 / 6×4 | 3 | First-player win | 6,080,450 | 19 |
| 4×6 / 6×4 ¶ | 5 | Draw † | 456,870,101 | 24 |
| 4×6 / 6×4 ¶ | 6 | Draw † | 524,136,151 | 21 |
| 4×7 / 7×4 | 3 | First-player win | 73,763,416 | 22 |
| 4×7 / 7×4 ¶ | 4 | Draw † | 3,516,300,735 | 34 |
| 5×6 / 6×5 | 3 | First-player win | 67,692,003 | 23 |
| 5×6 / 6×5 | 4 | Draw ‡ | 5,422,925,373 | — |
| 5×6 / 6×5 ¶ | 5 | Draw ‡ | 26,560,696,869 | — |
| 5×6 / 6×5 ¶ | 6 | Draw ‡ | 42,975,891,050 | — |
| 6×6 | 4 | Draw § | 96,834,030,473 | — |
| 5×7 / 7×5 | 4 | First-player win from 5×7 § (proved [below](#the-first-players-win-on-57)), draw from 7×5 ¶ | 175,826,705,789 | — |

A value is for the player who starts a round on the first shape named. The
two shapes of a row share one graph, because a rotation leads from either
empty board to the other, but they are two starting positions, and their
values can differ. Where certificates are committed, each shape has its own.

¶ They do at connect 4 on five by seven, read from the solved tables on
2026-12-22: from 5×7 the first player wins, and only by dropping in the centre
column, while a round that starts on 7×5 is a draw. A flip of an empty board
passes the turn, so the player to move there never loses, and neither player
has to rotate the board into the shape the other one wins. In the other rows
marked ¶ the value of the second shape was never read, and their tables are
gone: it is a draw or a first-player win. In every row without the mark the
second shape has the value shown: its own certificates prove it, and for 5×6
connect 4 the archived table holds it.

† Solved by the complete solver, but these closures emit certificate files
past the 100 MB the repository can publish (up to 414 MB per board,
222 MB for the 4×7 connect 4 second role). Neither the certificates nor
any record of replaying them is committed, so these values rest on the
solver run alone, and Perfect is not offered on those configurations.
Connect 6 has not been playable since 2026-09-14; its rows here are history.

5×6 connect 6, the largest layered solve: 42,975,891,050
canonical states (2,403,998,942 wins / 40,306,646,168 draws /
265,245,940 losses), the first board whose individual piece-count layers
exceed 2^32 canonical states — solved 2026-08-25 after the layered
solver's ordinal directory went 64-bit and its value arrays went
two-bit-packed.

‡ Solved by `native/perfect-chaos-layered.cpp`, which decomposes the game
by piece count (drops add a piece, transformations never do, so every
repetition cycle is confined to one layer) and resolves layers backward with
two adjacent layers in memory. Its 5.4–43.0 billion states are past both this
machine's RAM and a 32-bit global ordinal, so no certificates are emitted and
no single maximum rank exists. These values are native solver results that
nothing replays: the ranked iteration that produced them matched the
monolithic solver count for count on five smaller boards (4×4 c3/c4, 4×5 c4,
5×5 c4, 4×6 c4), and 5×6 connect 4 was reproduced by the pair-scheduled
solver, but 5×6 connect 5 and connect 6 are single runs of one solver.

§ Solved by `native/perfect-chaos-paired.cpp` (the pair-scheduled
solver below), which reproduces the layered solver's 5×6 results digit
for digit. 6×6 (2026-08-27): 96,834,030,473 canonical states
(72,410,388,226 wins / 4,313,674,079 draws / 20,109,968,168 losses)
over a 2.11 × 10¹²-slot index, 45 hours on three idle-priority cores
of a 32 GB desktop. 5×7 (2026-09-01): the largest solve in the
catalog — 175,826,705,789 states (133,080,942,517 wins /
6,642,678,035 draws / 36,103,085,237 losses) over
2.58 × 10¹² slots in ~76 solving hours across a machine reboot — and
the first connect 4 Chaos board that is not a draw: the first player
wins. Draws are not a law of the family; wider boards can be decided.
Both results were reproduced digit for digit by the same solver on a
32-thread Modal container (6×6 in 71 minutes, 5×7 in 6.4 hours),
independent of the desktop's checkpoints and reboot. That rules out a
checkpoint or hardware fault, not a flaw in the solver: no second
implementation has solved either board. The 5×7 win no longer rests on it,
since a strategy that forces it is checked below; the draw on 6×6 does.

Each was produced by ranked retrograde analysis over the mover-relative, mirror-canonical quotient graph — the same model `src/chaos-solver.js` uses for endgames. On 4×4 the two implementations agree exactly on the reachable-state, win, draw and loss counts for both connect lengths, and `tests/perfect-chaos-second-solver.test.js` checks on every run that the second finds each value and move stored in the four 4×4 certificates right, also those that a replay cannot vouch for: the best move after an opponent's mistake. On 4×5, where a rotation transposes the board, they agree on every sampled position, and a [second opinion](#a-second-opinion-on-every-decision) covers every position of all boards with certificates.

Either player can rotate a 4×5 board into a 5×4 one at any time, so a certificate covers rotations into the other orientation during a round, and its records carry their own dimensions. The empty board on its side is a different starting position, though, and no certificate covers a round the human starts there except one solved from it. A board that is not square therefore has two pairs of certificates, one for each side a round may start on, and a round keeps the one of the shape it began on however the board lies later.

### Committed certificates

A certificate is the closure a starting role actually reaches: the AI's one action at each of its own turns, with every legal opponent reply explored.

| Board | Connect | Role | AI decisions | Closure states | Terminal AI losses | Bytes |
|---|---|---|---:|---:|---:|---:|
| 4×4 | 3 | 1 | 145 | 174 | 0 | 3,504 |
| 4×4 | 3 | 2 | 1,253 | 1,572 | 141 | 30,096 |
| 4×4 | 4 | 1 | 11,045 | 14,186 | 0 | 265,104 |
| 4×4 | 4 | 2 | 15,411 | 20,004 | 0 | 369,888 |
| 4×5 | 3 | 1 | 178 | 207 | 0 | 4,296 |
| 4×5 | 3 | 2 | 4,601 | 5,740 | 910 | 110,448 |
| 4×5 | 4 | 1 | 95,645 | 119,452 | 0 | 2,295,504 |
| 4×5 | 4 | 2 | 216,194 | 274,192 | 0 | 5,188,680 |
| 4×5 | 5 | 1 | 416,771 | 540,284 | 0 | 10,002,528 |
| 4×5 | 5 | 2 | 588,013 | 763,494 | 0 | 14,112,336 |
| 4×6 | 3 | 1 | 224 | 257 | 0 | 5,400 |
| 4×6 | 3 | 2 | 11,155 | 13,897 | 2,699 | 267,744 |
| 4×6 | 4 | 1 | 518,150 | 641,421 | 0 | 12,435,624 |
| 4×6 | 4 | 2 | 1,520,491 | 1,909,548 | 0 | 36,491,808 |
| 4×7 | 3 | 1 | 291 | 329 | 0 | 7,008 |
| 4×7 | 3 | 2 | 30,302 | 37,842 | 11,047 | 727,272 |
| 5×4 | 3 | 1 | 182 | 215 | 0 | 4,392 |
| 5×4 | 3 | 2 | 2,483 | 3,067 | 299 | 59,616 |
| 5×4 | 4 | 1 | 68,813 | 85,597 | 0 | 1,651,536 |
| 5×4 | 4 | 2 | 136,459 | 171,896 | 0 | 3,275,040 |
| 5×4 | 5 | 1 | 382,294 | 494,966 | 0 | 9,175,080 |
| 5×4 | 5 | 2 | 490,547 | 637,447 | 0 | 11,773,152 |
| 5×5 | 3 | 1 | 180 | 209 | 0 | 4,344 |
| 5×5 | 3 | 2 | 7,805 | 9,847 | 2,431 | 187,344 |
| 5×5 | 4 | 1 | 497,323 | 611,545 | 0 | 11,935,776 |
| 5×5 | 4 | 2 | 1,269,295 | 1,583,202 | 0 | 30,463,104 |
| 5×6 | 3 | 1 | 267 | 306 | 0 | 6,432 |
| 5×6 | 3 | 2 | 23,131 | 29,058 | 7,072 | 555,168 |
| 6×4 | 3 | 1 | 187 | 220 | 0 | 4,512 |
| 6×4 | 3 | 2 | 4,387 | 5,423 | 858 | 105,312 |
| 6×4 | 4 | 1 | 344,248 | 420,713 | 0 | 8,261,976 |
| 6×4 | 4 | 2 | 648,215 | 805,431 | 0 | 15,557,184 |
| 6×5 | 3 | 1 | 191 | 220 | 0 | 4,608 |
| 6×5 | 3 | 2 | 22,741 | 28,727 | 8,923 | 545,808 |
| 7×4 | 3 | 1 | 192 | 225 | 0 | 4,632 |
| 7×4 | 3 | 2 | 8,706 | 10,771 | 2,014 | 208,968 |

The Connect-3 second-player closures are lost games played optimally, which is why they record terminal losses. Every drawn certificate reaches none from either role. The largest file is 36.5 MB, about 6.3 MB compressed in transit. Only the file for the selected board and role is fetched, when a player actually selects Perfect there, and files over 8 MB are fetched only after an explicit download prompt.

### Keeping a drawing closure small

A drawn position only needs an action that keeps it drawn, so every value-preserving action is admissible and the generator is free to pick among them. Choosing one whose successor is already inside the closure roughly halves the certificate, because the alternative wanders into fresh positions that then need records of their own:

| Certificate | AI decisions | Bytes |
|---|---|---|
| 4×4 Connect 4, role 2 | 32,502 → 15,411 | 780,072 → 369,888 |
| 4×5 Connect 4, role 2 | 496,911 → 216,194 | 11,925,888 → 5,188,680 |

This is applied only to drawn positions. A won position keeps the rank-reducing action the solver selected, because that is what makes the win finite, and the replay rejects a claimed win whose line can repeat.

4×5 Connect-5 is solved and drawn, but nearly its whole graph is drawn and therefore stays reachable under a drawing policy, so its certificates are large for so small a graph: 10.0 MB and 14.1 MB. They are committed and Perfect is available there, behind the download prompt that covers every table over 8 MB. The largest committed certificates are the second-role files of 4×6 and 5×5 Connect 4, 36.5 MB and 30.5 MB.

### What the replay proves

`scripts/perfect-chaos-complete.mjs` replays every committed certificate using `src/engine.js` — `applyAction` and `resolveActionOutcome` — so the rules that check a policy are the rules the game plays by, not the solver's own copy. Only the record layout is shared with the generator. It requires:

- every reachable AI position has exactly one stored action, and that action is legal;
- the outcome the policy **forces** from each AI position equals the value stored in its record;
- a repetition cycle counts as a draw, so a position claiming a win whose line can repeat forever fails, which is what makes the finite-progress requirement checkable without trusting stored ranks;
- the replayed root value matches the header and the manifest;
- no record is unreachable, and the closure size matches the header;
- the two starting roles of every board prove opposite root values.

On its own a replay proves a lower bound: the policy forces at least its stored root value against every opponent. The first role can prove at most the game value and the second at most its negation, so requiring the two to be exact opposites pins both root values to the game value. The Perfect label on these boards therefore rests on verified ground for the result from the empty board: the AI never does worse than the exact value of the game.

What the replay does not establish is that each stored action is the best one in a position reached after an opponent's mistake. There it confirms only that the stored value is what the policy forces from that position; a weaker action stored with a correspondingly lower value would pass as well. That the policy also collects everything an opponent's mistake gives away is what the second opinion below shows.

Because the closure covers every opponent continuation, there is no frontier and no handoff: the runtime plays certified moves for the whole game, except for the repetition draw below, and reports zero search nodes. A position the certificate does not cover is a defect, and `src/perfect-chaos-runtime.js` throws rather than reverting to search.

The certificates are board-only: they know nothing of the round's history, while a position's third occurrence ends the round in a draw. `src/perfect-chaos-runtime.js` checks every move against the actual repetition history:

- when the certified move makes a third occurrence, it reports the repetition draw, not the certified value;
- when the certificate's value is a loss and some transform makes a position's third occurrence without deciding the round on the board, the AI plays that transform instead of the certified move and reports a solved repetition draw, which beats the loss. Only a transform can, since a drop adds a piece and pieces are never removed;
- a certified loss is shown as Conditional, a board-only value rather than a history-aware proof, once a position of the board's piece-count layer has occurred twice, because a third occurrence could then end the round in a draw first. The certified move is still played. A single earlier occurrence changes nothing, since a certified line never repeats a position.

Certified draws and wins stand whatever the history, because repetition only ever draws. Every AI move of a round comes from the same certificate (only a round saved under an earlier release of it and restored could differ), so once the round reaches a position the certificate wins, every later one is won too and its rank falls at each move, while no earlier one was won: no position of the winning line can have occurred before.

```bash
npm run chaos:complete:verify
```

### A second opinion on every decision

`search/proof/` is a program of its own that works out what every position of a board is worth, and then holds each stored decision against that: the stored value has to be the position's, and the stored action has to attain it. On 28 December 2026 it found all 7,337,515 decisions of the 36 certificates right, and on every board as many positions as the native solver:

| Board | Connect | Positions | Won by the player to move | Drawn | Lost | Decisions |
|---|---:|---:|---:|---:|---:|---:|
| 4×4 | 3 | 31,523 | 24,888 | 864 | 5,771 | 1,398 |
| 4×4 | 4 | 239,230 | 97,779 | 110,159 | 31,292 | 26,456 |
| 4×5 / 5×4 | 3 | 585,418 | 493,924 | 6,959 | 84,535 | 7,444 |
| 4×5 / 5×4 | 4 | 8,312,306 | 4,448,728 | 2,303,495 | 1,560,083 | 517,111 |
| 4×5 / 5×4 | 5 | 18,631,592 | 1,697,620 | 16,709,281 | 224,691 | 1,877,625 |
| 4×6 / 6×4 | 3 | 6,080,450 | 5,404,091 | 35,654 | 640,705 | 15,953 |
| 4×6 / 6×4 | 4 | 163,155,815 | 102,645,485 | 24,901,891 | 35,608,439 | 3,031,104 |
| 4×7 / 7×4 | 3 | 73,763,416 | 68,115,332 | 201,109 | 5,446,975 | 39,491 |
| 5×5 | 3 | 3,017,155 | 2,647,215 | 22,662 | 347,278 | 7,985 |
| 5×5 | 4 | 98,688,100 | 63,214,620 | 13,811,234 | 21,662,246 | 1,766,618 |
| 5×6 / 6×5 | 3 | 67,692,003 | 61,621,865 | 297,770 | 5,772,368 | 46,330 |

It looks at each decision by itself: that together they reach every win they promise and do not go round in circles is what the replay above shows.

It shares no code with the native solver that made the certificates: it is written in Blood, and takes drops, turns and lines from the search the page plays with. The model of the game is the same. Both count a position as one with its mirror image and with the one that has the colours swapped, and both take moves that go round in circles for a draw. But it goes another way. A turn never changes the number of pieces, so it solves the positions of one piece count at a time, from the full board back, where the native solver passes results through all positions at once, round after round.

```bash
mkdir -p generated/layers
cd search
blood build search.proof.main --opt 2 -o ../generated/second-opinion
../generated/second-opinion 4 6 4 ../generated/layers ../data/perfect-chaos-complete/{4x6,6x4}-c4-role{1,2}.bin
```

The largest board needs less than 2 GB of memory and 1.5 GB of disk space in `generated/layers`. If it is stopped, the same command goes on from there. It is run by hand, and `tests/perfect-chaos-second-solver.test.js` asks for another run when a certificate changes: these were the ones whose digests in the manifest hash to `9ca1de1e9eb8da08`.

### The first player's win on 5×7

A win can be shown without trusting any solver: one strategy that wins against everything the opponent can do is enough. `data/perfect-chaos-wins/5x7-c4.json` holds such a strategy for the first player on 5×7 at Connect 4. It is 901,642 digits, one for each position in which the first player has to choose: a column, a flip or a rotation. In the other 3,703,320 of the 4,604,962 positions it can be asked about, some move wins at once.

`npm run chaos:win:verify` checks it in a minute or two. It walks every line in which the first player keeps to the strategy and the opponent does anything the rules allow - 6,045,870 replies - with the rules the game plays by, `applyAction` and `resolveActionOutcome` of `src/engine.js`. It requires that no reply wins or ends the round in a draw, and that no line can go on for ever. A drop adds a piece, so only flips and rotations could; where the strategy uses one, no sequence of replies may lead back to the same position. Every line therefore ends, and always in a win of the first player. CI checks it before every release.

The strategy was read from the archived tables of the solve, taking among the winning moves one that leaves the opponent the fewest replies which still need an answer. Where it comes from does not matter to the check. It proves the value of the empty 5×7 board and nothing else: the draw from 7×5 and the other values in the table rest on what is said of them above, and Perfect is not offered on 5×7, where nothing covers a round the human starts.

### How the solver scales

`native/perfect-chaos-complete.cpp` sizes its memory by the number of *reachable* states rather than by the index space. A dense mixed-radix index over every gravity-valid arrangement is used only as a key; a rank/select bitset with 32-bit rank entries maps it to a compact ordinal, and rank iteration regenerates successor lists on demand each round, so neither a forward-edge nor a reverse-edge list is ever materialised. Long solves checkpoint the discovery bitset and every finished round, and sweeps run on multiple threads.

Every checkpoint of the complete, layered and pair-scheduled solvers (`native/checkpoint-io.hpp`) carries a CRC-32 of its contents and a solver-format version, and is flushed to disk before it is renamed into place. A file that fails either check, or holds a value byte no solve can produce, is recomputed rather than resumed: after a power loss a correctly sized file can read back with a zero-filled tail, and a packed loss is zero. A successor missing from a loaded reachable set stops the solve with an error instead of reading a neighbour's value:

| Board family | Index space | Reachable canonical states | Peak memory |
|---|---:|---:|---:|
| 4×4 | 923,521 | 239,230 | trivial |
| 4×5 and 5×4 | 44,382,112 | 8,312,306 | ~0.1 GB |
| 5×5 | 992,436,543 | 98,688,100 | ~0.6 GB |
| 4×6 and 6×4 | ~1.15 billion | 163,155,815 | ~0.8 GB |
| 4×6 c5 / c6 | ~1.15 billion | 457–524 million | ~2 GB |
| 4×7 and 7×4 | ~31.7 billion | 3,516,300,735 | ~17 GB |

The bitset is held in pages of 4,096 slots, and a page takes memory only once a
state falls into it. On these connect-4 boards that is nearly all of them; with
connect 3 the lines are short, few arrangements are reachable, and the whole
solve of 4×7 takes 0.5 GB and that of 5×6, whose index alone would be 12 GB,
0.6 GB.

The practical ceiling on a 32 GB machine sits between 4×7 and 5×6: a
5×6 connect 4 discovery ran past the extrapolated state count for hours
and 46 GB into the page file before failing, so its reachable set exceeds
both the memory budget and the solver's 2^32 − 1 rank ceiling
(discovery now aborts at that ceiling in minutes instead). 5×6 connect 3
solves easily (67,692,003 states) because short lines end games long before
the board fills. The layered solver lifted that ceiling to 5×6 c4–c6, and
the pair-scheduled solver below lifts it again: 6×6 c4 exact enumeration
now fits an ordinary 32 GB machine.

The layered solver compiles and runs standalone:

```bash
mkdir -p generated
g++ -O3 -std=c++20 -pthread -o generated/chaos-layered native/perfect-chaos-layered.cpp
./generated/chaos-layered --rows 5 --columns 6 --connect 4 --threads 2 --verbose --output generated/solve-5x6
```

The binary and its checkpoints go to `generated/`, which git ignores. The
commands link the C++ runtime dynamically. With Windows MinGW add `-static`,
as every scripted Windows build does (the Node ones through `nativeLinkFlags`
in `scripts/native-build.mjs`): otherwise the binary can load an older C++
runtime DLL from PATH, such as Git for Windows', and exit with no output. Do
not use full static linking on macOS.

The solver creates the output directory, writes `layer-<k>.bits` and
`layer-<k>.values` checkpoints into it as layers finish, resumes from them
after any interruption, and prints one JSON solution line.
`tests/perfect-chaos-layered.test.js` locks its 4×4 connect 3, 4×4 connect 4
and 4×5 connect 3 counts to the monolithic solver's results on every test
run, 4×5 for the rotations that transpose the board; the larger agreements in
the notes above were checked when those boards were solved.

```bash
npm run chaos:complete:generate -- --rows 4 --columns 5 --connect 4
npm run chaos:complete:verify
```

The `generate` command compiles the native solver, solves the board, emits both role certificates, replays each through `engine.js`, and writes a per-board manifest that carries the generator summary and the independent replay side by side; an entry is written only when the two agree. The solver's checkpoints stay beside the outputs until that manifest is written, so a run killed during the replay resumes from the finished solve. `merge-manifests` assembles per-board manifests into the runtime catalog and rejects duplicate identities. Every committed certificate was produced this way: those of the four square boards and of the seven others with their longer side across on 2026-08-18, those of the same seven on their other side on 2026-12-22. The catalog records no generator source hash, and `native/perfect-chaos-complete.cpp` has changed since August - threading, bitboard line detection, checkpoint integrity, the paged index. On 2026-12-22 the source with the paged index gave all 22 August files again, byte for byte, on a GitHub runner with four threads, and the source before it the same files for 5×4 and for 6×4 connect 3. The ThreadSanitizer job (`scripts/test-native-concurrency.py`) regenerates the 4×4 connect-3 files on every run, on one thread and on four, and compares them with the catalog. Every certificate passes the replay.

## Pair-scheduled solver

`native/perfect-chaos-paired.cpp` splits every piece-count layer further, by
mover count, and that split is what makes 6×6 exact enumeration fit a
desktop. Two structural facts carry it:

- a transformation passes the turn without adding a piece, so from a state
  whose mover holds *m* of *k* pieces it reaches one whose mover holds
  *k − m*: every repetition cycle is confined to the mover-count **pair**
  {m, k − m} of its layer;
- a drop hands the turn over after adding a mover piece, so a pair's drops
  land in at most two pairs of the next layer, already solved by then.

The solver therefore touches one `(layer, pair)` block at a time. Three
further reductions keep the resident set small:

- **Mirror-canonical compositions.** States were always canonicalised over
  horizontal mirroring; the slot space now is too. Only column-height tuples
  lexicographically no larger than their own mirror get slots, which halves
  every bitset directory without changing a single state or count.
- **Streamed sequential passes.** Discovery seeding, resume counting and the
  drop-summary passes each walk a block once in slot order, so they read it
  in 256 MB chunks straight off the SSD. Only the ranked iteration
  random-accesses its own block, so only then is one directory resident.
- **Sparse rank directories.** One absolute count per eight words instead of
  one per word: an eighth of the overhead in place of double.

Checkpoints are `pair-<k>-<j>.bits` / `pair-<k>-<j>.values` per block; a
restarted run resumes at the first missing or damaged block. Compile and run
exactly like the layered solver (with `-static` under Windows MinGW, as noted
there):

```bash
mkdir -p generated
g++ -O3 -std=c++20 -pthread -o generated/chaos-paired native/perfect-chaos-paired.cpp
./generated/chaos-paired --rows 6 --columns 6 --connect 4 --threads 3 --verbose --output generated/solve-6x6
```

`tests/perfect-chaos-paired.test.js` locks its 4×4 connect 3, 4×4 connect 4
and 4×5 connect 3 counts, root values and index space on every test run. When it was written it
also reproduced the other solvers' 4×5 c4 and 5×5 c4 results exactly,
including root values, and a full 5×6 connect 4 re-solve reproduced the layered solver's 5,422,925,373-state result digit for digit — states, wins, draws, losses and the drawn root — in 4.1 hours on two idle-priority threads. For 6×6 connect 4 (solved 2026-08-27, a draw) the canonical index
space is 2,110,647,374,199 slots and the reachable canonical set came
out at 96,834,030,473 states — 4.6% slot occupancy, two and a half
times leaner than the 5×6-derived estimate — with block checkpoints
totalling 336 GB on disk and peak residency inside the 16 GB budget
throughout.

## Layered prefix safety certificate

`native/perfect-chaos-prefix.cpp` and `scripts/perfect-chaos-prefix.mjs` prove that a fixed strategy cannot lose from the empty standard board before a selected exact piece-count frontier. The safety game uses these rules:

- at an AI state, at least one selected action must remain outside the least loss attractor;
- at an opponent state, every legal action is explored;
- terminal AI losses are forbidden;
- terminal AI wins, terminal draws and the next exact frontier are safe exits;
- quotient cycles lift to finite real-board mirror orbits and therefore end under the actual threefold-repetition rule.

### Compositional boundaries

The committed linked segments are `0→8`, `8→10`, `10→12`, `12→14`, `14→16`. The output frontier from one segment is the exact sorted input-root set of the next. When a later segment proves an incoming root losing, the root is written to a rejection table and propagated backward until the earlier closure can no longer reach it.

The committed rejection accounting is:

- Red: 0 at 8, 80 at 10, 1,266 at 12, 8,020 at 14.
- Yellow: 94 at 8, 941 at 10, 7,786 at 12, 44,737 at 14.

### Verified 16-piece closure

The reference in `data/perfect-chaos-prefix/manifest.json` carries a SHA-256 digest for every policy, frontier and rejection table. `tests/perfect-chaos-prefix-manifest.test.js` checks them all, and the independent replay in CI follows every record against every reply, which proves the certificate.

For the AI playing Red:

| Segment | Input roots | Policy entries | Closure states | Output frontier |
|---|---:|---:|---:|---:|
| 0 → 8 | 1 | 1,299 | 3,161 | 1,477 |
| 8 → 10 | 1,477 | 5,058 | 13,404 | 6,919 |
| 10 → 12 | 6,919 | 22,831 | 57,688 | 28,561 |
| 12 → 14 | 28,561 | 92,200 | 221,708 | 105,254 |
| 14 → 16 | 105,254 | 326,031 | 747,775 | 339,682 |

For the AI playing Yellow:

| Segment | Input roots | Policy entries | Closure states | Output frontier |
|---|---:|---:|---:|---:|
| 0 → 8 | 1 | 3,863 | 9,581 | 4,522 |
| 8 → 10 | 4,522 | 15,112 | 40,223 | 20,619 |
| 10 → 12 | 20,619 | 67,605 | 174,087 | 87,073 |
| 12 → 14 | 87,073 | 281,707 | 696,282 | 337,197 |
| 14 → 16 | 337,197 | 1,059,068 | 2,498,257 | 1,164,120 |

Across the final segments, the independent replay follows 3,246,032 canonical closure states. Every policy record is reachable, every legal opponent action is explored, no AI-loss terminal is reachable, and both recomputed output frontiers are byte-for-byte identical to the committed tables.

The result is a **non-losing prefix certificate**, not by itself a full-game solution. Every adversarial line under the emitted strategy reaches an AI win, a terminal draw, a proved repetition draw, or an explicitly committed 16-piece frontier state. The complete standard 6×7 Chaos game is not yet claimed as solved.

### Why Brutal does not play it

Until December 2026 Brutal played its opening from this certificate. All it promises is that the AI does not lose before 16 pieces are placed, though: where it cannot win at once, its move is almost always simply the most central drop that keeps the promise. Such moves often lead to a bad position by the time Brutal's own search takes over. In 1,200 simulated rounds, against an opponent that searches like Brutal after one to four careful random moves:

| Brutal | Won | Drawn | Lost |
|---|---:|---:|---:|
| certified until 14 pieces are placed or it can force a win | 22.9% | 45.4% | 31.7% |
| certified until 8 pieces, likewise | 50.5% | 40.0% | 9.5% |
| searching from its first move | 66.4% | 29.8% | 3.8% |

Of these rounds, 808 were on 6×7, and 392 on 7×6 with Brutal starting. The second player's certificate covers those, because an opponent may turn the empty 6×7 board at once.

So Brutal searches from its first move, and the site does not ship these tables. They stay in the repository as a result, and as the first part of a complete solution ([below](#route-to-a-complete-perfect-chaos-release)). CI replays them before every release although no page uses them, because the replay is the proof: a digest shows only that the files have not changed.

### Deterministic sharding

Large frontier sets are divided into deterministic shards. Missing or malformed shards, state-limit exits, policy conflicts and incomplete accounting fail the segment. An incremental repair command, which reused byte-identical unaffected policy slices and re-solved only the roots a new counterexample touched, had no caller left; with no layer beyond 16 in progress it was retired on 2026-09-26, and commit 516e8dc has it.

### Verification commands

- `npm run chaos:prefix:verify` checks the native solver on deterministic small references, cross-checks the JavaScript transition model, and forces rejections at six pieces until they cost roots at four, through the native extension and the refinement loop.
- `npm run chaos:prefix:verify-reference` checks every committed artifact hash and independently replays the full 16-piece reference.
- `npm run chaos:prefix:generate` runs counterexample-guided generation through the configured frontier.
- `npm run chaos:prefix:reproduce` regenerates the committed segments from their rejection tables and compares the certificate files and summaries with the committed ones.

`generate` and `reproduce` write into a new or empty output directory, or into one an earlier generation left, which they clear first. They know such a directory by the `manifest.json` of a finished run, or by the `generating.json` that a run keeps there until its manifest is in place, which names the directory it was written for. A directory that holds anything else is refused. So are `red/` and `yellow/` with neither file beside them, as a separately kept seed set has them, and a copy of an unfinished output, whose `generating.json` names the original. If such a directory is an earlier run of this output after all, delete what it holds and run again. The output is compared with the seeds and the certificates it must not clear as a directory, whatever path or link leads to it. A run that was stopped is started again with the same command, and takes the segments it had finished from the journal beside its output (`<output>.journal`).

## Correctness coverage

The automated proof tooling covers:

- closed cycles resolving to draws;
- a finite terminal win taking priority over a cycle;
- losses being classified only after every action is proved losing;
- horizontal action symmetry, including rotation direction exchange;
- agreement with literal threefold-history minimax on complete tiny games;
- the exact value of empty 3×3 Connect-3 Chaos;
- strict rank reduction along selected endgame winning moves;
- fail-closed graph limits;
- deterministic and shard-complete frontier output;
- exact 6×7 endgame routing through the main AI entry point and a real browser worker;
- deterministic prefix-policy extraction for both starting roles;
- counterexample rejection propagation between piece-count layers;
- independent replay of every legal adversarial continuation in the committed prefix closure;
- exact frontier equality and artifact hashes;
- deterministic frontier splitting, shard policy/frontier merging and full merged-closure replay.

## Why the empty 6×7 board is not labelled Perfect yet

The empty standard Chaos position has a much larger reachable graph than classic Connect Four. Flip and rotation moves create large same-piece-count orbits, and rotations alternate between 6×7 and 7×6 orientations. The committed prefix reaches 16 placed pieces; the exact runtime endgame handoff begins at 36 pieces. The remaining certified gap runs from the committed 16-piece frontier to the exact ranked-retrograde endgame handoff at 36 placed pieces.

The final committed layer required 8,020 Red and 44,737 Yellow rejected roots at its incoming 14-piece boundary before both closures were safe. This is why later frontiers must continue exact counterexample-guided refinement rather than assuming every reachable state is safe.

The UI therefore keeps **Perfect** unavailable for standard 6×7 Chaos until both starting-role closures connect to the exact endgame region and pass the complete literal-threefold replay gate. Brutal labels its play there as bounded search.

## Route to a complete Perfect Chaos release

The cloud campaign that extended the prefix layer by layer - deterministic sharded rounds, independent audits and promotion - was retired on 2026-08-26. A complete release still needs:

1. The standard board solved past the 16-piece prefix for both starting roles. The pair-scheduled exact solver (`native/perfect-chaos-paired.cpp`) is now the route to larger boards, with rented server compute planned for the 6×7 endgame.
2. Every prefix frontier connected to exact values down to the endgame handoff at 36 placed pieces.
3. Both complete starting-role closures replayed independently under the literal threefold rule, with every runtime lookup verified.
4. Optimality as well as safety, as docs/PERFECT_CHAOS_OPTIMALITY.md sets out: an exact W/D/L optimality manifest and a gate that checks it.
5. Only then the Perfect option for standard 6×7 Chaos.

The standard 6×7 classic Perfect strategy is unaffected; docs/PERFECT_PLAY.md describes what its replay establishes.

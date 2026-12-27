# Neural play for variable boards and rules

One network plays Connect-k on any board up to 10×10, classic or Chaos.
It ships in the browser as the **Neural** opponent and is trained by an
AlphaZero-style loop on rented GPUs, anchored throughout by the exact
solver tables.

## What ships

- The network exported to ONNX in fp16 (106 MB), 20 residual blocks × 384
  channels, 53.2 million parameters. It is **not** in this repository: it
  lives in a Cloudflare R2 bucket, read through the Worker in
  `workers/model-cdn/`, and `assets/neural/model.json` names the object.
  `scripts/publish-model-r2.mjs` puts each export there under a key that
  carries its checkpoint and digest, so responses are immutable. A
  rollback points the site back at the previous key: the manifest, and
  `MODEL_OBJECT`, `MODEL_SHA256` and `DOWNLOAD_BYTES.model` in
  `src/neural-runtime.js` (docs/NEURAL_MODEL_RELEASES.md). Three reasons
  it moved: GitHub stores no file
  over 100 MB and Pages cannot serve Git LFS; each generation added its
  full size to git history for good; and at 53 MB a part it exceeded the
  ceiling Chromium puts on one disk-cache entry, so nothing was ever
  stored and every visit paid the whole download again - about 950 of
  them would have spent Pages' 100 GB monthly allowance. R2 charges
  nothing for egress. The object is stored gzipped (98.7 MB) because R2
  serves exactly the bytes it holds and compresses nothing on the fly.
- `src/neural-model-cache.js` keeps the downloaded model in Cache Storage,
  which has no per-entry ceiling: 106 MB writes in about 0.8 s and reads
  back in under 0.1 s, so a returning visitor makes no request at all.
  The page asks before that download and shows its progress
  (`src/download-gate.js`). The vendored ONNX runtime still ships here
  (WebGPU build plus its WebAssembly fallback). Nearly all of it is one
  WebAssembly file, whose size is `DOWNLOAD_BYTES.runtime` in
  `src/neural-runtime.js`: the page adds that to the model's in its
  prompt, and `tests/neural-assets.test.js` holds it to the file shipped.
- `src/neural-runtime.js` loads the model on WebGPU when the browser has
  a usable GPU and on WebAssembly otherwise, measures how fast one
  evaluation is, and sizes the search to about 1.5 s per move, up to 512
  simulations on a desktop GPU. No search runs fewer than its backend's
  minimum, though: 16 simulations on WebAssembly, and 64 on WebGPU, what
  eight of its batches hold ("How well it plays" has the measurements).
  WebAssembly fits about four into 1.5 s on one thread and nine on four,
  so a phone takes longer over its move instead: at most about 7 s on one
  thread and 3 s on four, and over a game against the site's other levels
  about 4.5 s and 2 s on average, since the search is spared a third of its
  calls. A GPU too slow for the budget takes longer as well: its minimum is
  up to nine or ten network calls a move, where the 16 simulations it was
  held to before took three or four. Neither a search
  that overruns nor Move now stops one before its minimum: pressed sooner,
  Move now plays once the search has it, and its button says at once that
  the move is coming, as the page tells a screen reader. A GPU that fails
  in a tab - it loses its device, fails a session or returns unusable
  outputs - moves the game to WebAssembly and is not tried again in that
  tab (`src/neural-gpu-guard.js`). A runtime file that fails to download
  is not held against the GPU: the runtime starts before either backend
  is tried, so that fails the load, and Retry repeats it. A GPU busy with
  other work is not avoided: its searches slow down, and the next move
  gets fewer simulations, down to its minimum. A crash that takes the page
  down leaves no record, so the GPU is tried again after the reload.
- `src/neural-search.js` runs the PUCT search over `src/engine.js`
  moves, so the browser player uses the same rules as the game. It asks
  the network only what it has to. A position whose player wins on the
  spot, or loses whatever they play, by the move itself or to the reply, is
  certain, and such results are passed up the tree as far as they decide
  anything. A lost move is not looked at again while another is left, a
  certain win is played the quickest way, and a lost position is held as
  long as it can be. And no position is asked for twice: lines that meet in
  one share its output, and a move starts from the outputs the last search
  used. Against an ordinary opponent that takes a third of the network's
  work away ("How well it plays"). The training search in
  `neural/gpu_mcts.py` does neither.
  Beside each value it keeps the win/draw/loss split the value sums up, and the
  analysis panel shows that split as the network's estimate: the search's
  for the position while the network thinks, then the chosen move's for
  the position the move made. A smaller line under it, "Network alone",
  gives the value head's split for the same position, before any search:
  the root's while the network thinks, then that of the position the
  chosen move leads to, for the AI. A move to a position the network never
  evaluated has no such line. Undo and a reload that go back to a position
  an AI move made show both again: the snapshot keeps them for that
  position. Until the network has spoken about the position on the board -
  after the human's move, or at the start of a round - the panel shows its
  heuristic. The splits never change which move is played.
- `src/neural-planes.js` encodes a position exactly as the trainer does;
  `tests/fixtures/neural-planes.json` pins that encoding from Python.

## Network

- Input canvas **10×10** (shape mask for smaller boards; Chaos rotations
  swap rows and columns mid-game, the canvas holds both orientations).
- Planes: mover pieces, opponent pieces, on-board mask, connect-length
  encoding (k ≤ 10), classic/Chaos flag, two repetition planes (the
  threefold rule is part of the game). Mover-relative throughout.
- Action head: **13 masked actions** = 10 drop columns + flip + two
  rotations. Value head: 3-way win/draw/loss softmax. A per-action Q head
  gives the search a first estimate for untried moves. The exact tables
  teach it on the solved boards; on the others self-play can, through the
  values its searches found for each move (`-ActionValueWeight`, below).
  Board-relative mirror augmentation, the game's only symmetry.

## Training loop

`neural/modal_loop.py` drives Modal H100 Functions (`neural/modal_app.py`):

- **Actors** (`neural/gpu_selfplay.py`, batched PUCT in
  `neural/gpu_mcts.py` over `neural/gpu_env.py` boards) play thousands
  of games in lockstep across all 412 board shapes from 4×1 to 10×10,
  classic and Chaos. Playout-cap randomisation: a quarter of plies get
  the deep search (256 simulations in the recipe), the rest a cheap one
  (32). With `-PolicyTarget gumbel`, used since generation 332, every ply
  teaches the policy through Gumbel MuZero's improved policy; with the
  default `visits`, only the deep plies do.
- **Learner** (`neural/distill.py`) trains on the exact-table shards
  (from `neural/build_dataset.py`; 35% of each batch at the recipe's
  replay fraction of 0.65) plus a replay window of the newest self-play
  positions, warm-starting from the previous generation. It leaves out the
  tenth of the positions that `neural/data_split.py` reserves for tests, on
  the boards that have an exact test set. Until 2026-12-22 it left them out
  on every board, for nothing on some 400 of them, and the position after a
  centre first drop on Chaos 6×7 was among them.
- **Arena** (`neural/arena.py`) plays each fifth generation against the
  one five back over every board shape. Games come in pairs: the second
  replays the first's opening with the colours swapped, so each network
  meets the same position from either side and a network against itself
  scores exactly 50%. Neither network picks the openings: every opening
  move is drawn from the mean of both networks' search policies. So naming
  the two the other way round plays the same games, and each board's result
  mirrors exactly (`neural/test_arena.py`). Until 2026-09-24 each side drew
  its own opening moves, so the first-named network chose every
  first-player move. A match also turns cuDNN autotuning off, so a seed
  replays the same games in any container. That costs up to 2% at 32
  simulations and 3-6% at 128. `neural/search_quality.py` measures blunder
  rates against the exact tables on held-out positions.

### Throughput

The training path keeps H100s busy rather than waiting on Python:

- **Search:** GPU MCTS runs in static workspaces padded to a few batch
  widths. A whole simulation is shape-static and sync-free, so it replays
  as one CUDA graph per width and depth bound. On an H100, 8,192 games
  took 240 s this way, 399 s eagerly and about 520 s before the rewrite.
- **Self-play records:** self-play keeps repetition history and replay
  records on the GPU, and compacts planes to uint8 before one host
  transfer per batch. Games that reach the ply cap are discarded, not
  scored as draws.
- **Shards:** replay shards omit the constant Q tensor (`q_default=3`),
  store their train/validation partition once, and keep the search's value
  of the position and of each move, with the visits behind it. Exact shards use the same
  uint8 planes. Actors gzip their shards at level 1.
- **Learner:** the learner keeps the corpus on the GPU when it fits, and
  otherwise copies each batch over from host memory. It trains in bf16 with
  channels-last convolutions and fused AdamW. The whole step (forward, loss, backward,
  optimizer) replays as one CUDA graph; `torch.compile` measured slower.
- **Optimizer state:** AdamW moments go to `<model>.opt` beside the
  checkpoint, so the next generation keeps its optimizer history without
  enlarging what actors download.

For local runs, `neural.gpu_selfplay` and `neural.distill` read switches
from the environment: `SELFPLAY_GRAPHS`, `SELFPLAY_CHANNELS_LAST`,
`SELFPLAY_FUSED`, `SELFPLAY_PROFILE`, `DISTILL_PROFILE_STEPS`,
`DISTILL_RESET_OPTIMIZER` and `DISTILL_PERSIST_OPTIMIZER`.

A Modal container does not inherit the caller's environment:
- `selfplay_gpu` sets the self-play switches from its `graphs`,
  `channels_last`, `fused` and `profile` arguments;
- `learn` sets `DISTILL_PROFILE_STEPS` from `profile_steps`;
- the other learner switches keep their defaults on Modal.

Every fast path has an eager or CPU fallback that the CPU tests exercise.

`neural/export_onnx.py` exports a checkpoint for the browser, and the
shipped model is replaced only at milestones.

## Resuming from the shipped network

Every PyTorch checkpoint went with the Modal Volume on 2026-09-15; the
newest weights left are the gen-504 export (`big504-808970a6d2.onnx`, fp16).
`neural/import_onnx.py` turns an export back into a trainable checkpoint.
The export has every BatchNorm folded into its convolution, so the import
rebuilds each one: the convolution gets the folded filters back at the size
they had in training, and the normalisation after it is set from the
per-channel mean and variance of that convolution's output over positions
from cheap tactical playouts on every board shape, which keeps eval mode
exact and makes train mode, which normalises by batch statistics, stay close
to it. The export is the verified
copy `scripts/model-source.mjs` keeps under its digest in `.model-cache/`,
fetched on first use by the strength test or the benchmark:

```sh
python -m neural.import_onnx .model-cache/48b111f07132a634dcc5fee9e3270dd527e8ee5f772d08ce8d8140f40b727728.onnx big504-808970a6d2.pt 4096
```

It checks all three heads against onnxruntime and reports how far train mode
moves them. On 2026-09-23 the gen-504 import (4,096 calibration positions,
about ten minutes on two CPU threads) matched onnxruntime to 1.0e-3 (policy),
1.2e-3 (W/D/L) and 2.3e-3 (Q) in probability, and matched the folded network
in eval mode to 1e-4 in logits. On a batch of 1,024 fresh positions, train
mode moved the probabilities by 0.5%, 1.2% and 1.1% on average and changed
the policy's top move on 2.3% of positions (0.7%, 1.6%, 1.8% and 4.7% on a
batch of 256); without the calibration, on the same 256, those figures were
18%, 44%, 33% and 77%. Imported again on 2026-12-22 with the filters at
their size in training, it matched onnxruntime to 2.7e-4, 1.9e-6 and
8.9e-4, and train mode changed the policy's top move on 2.3% of 256
positions. Twelve AdamW steps at 2e-4 then turned the tower's first
convolutions by 0.45 degrees; without the change they turned by 5.0.

The import carries no optimizer state, so the first generation starts AdamW
from nothing; `neural/distill.py` then ramps the learning rate up over a
fifth of the run (at most 1,000 steps) instead of taking full-size steps
before the moment estimates settle. `DISTILL_WARMUP_STEPS` sets another
length for a local `neural.distill` run, but not for the loop: a learner's
container does not see the environment the driver runs in, and neither the
driver nor `--task learn` passes `learn(warmup_steps=...)`. On Modal only a
direct call of `learn` changes it: `modal run neural/modal_app.py::learn
... --warmup-steps N`, or `learn.remote(..., warmup_steps=N)`. Unlike the
loop, such a call takes `learn`'s own default for each setting it is not
given, and starts at once: with `replay-gpu/` empty, it trains on the exact
rows alone. `modal run` also drops what `learn` returns, its failures
included, so it prints neither the new checkpoint's name nor the trainer's
error.

The 505-555 run (2026-09-23/24) resumed from that import with the recipe
in step 3 below and stopped itself at 555. No generation beat 504 in the
arena:
- Against 504 at 32 simulations, each generation scored 48.5-49.7%; 555
  scored 49.5%, and 49.8% at 128 simulations.
- The held-out blunder rates fell by about half over the run.

So 504 stays shipped. The run had handicaps that may explain this; none has
been tested:
- the import's optimizer reset;
- the missing Chaos 6×6 and 5×7 samples (next section);
- the size of the imported filters, found and fixed on 2026-12-22. Folding
  leaves the tower's first convolutions at an RMS of 0.012 and its second
  ones at 0.057, and the import kept them there. BatchNorm hides that from
  the output, but an Adam step has a fixed size: at the run's 2e-4 each one
  moved the first convolutions' weights by 1.6% of their size. How far the
  filters turned between generations 453 and 504, against how far the never
  folded linear heads moved, puts their size in training at 0.107 for both,
  so half of the tower trained at some ten times its old rate. The import
  now restores that size (`FILTER_RMS` in `neural/import_onnx.py`).

On 2026-09-25 everything from that run was deleted, on Modal and off it:
its checkpoints (555 included), the exact corpus (`datasets-v3/`) and its
replay (`replay-gpu/`). The Volume holds only `models/big504-808970a6d2.pt`.
To resume from it:

1. Rebuild the exact corpus (next section). The driver refuses to start
   while `datasets-v3/` holds no training shards.
2. Deploy, then run the GPU tests on it (`--task gpu-test`), since CI has
   no GPU:
   - `test_search_settings`, `test_search_history` and
     `test_distill_cuda` with `--args=""`;
   - `test_arena` with `--args cuda`;
   - `test_graph_search` with `--args models/big504-808970a6d2.pt`;
   - `test_gpu_mcts` with `--args "models/big504-808970a6d2.pt cuda 32"`.

   Only `gpu-test` takes such a path. `--task learn`, `selfplay-gpu`,
   `measure` and `arena` take a checkpoint's file name, as in `--model
   big504-808970a6d2.pt`, and refuse a path, or a name that is not in
   `models/`, before a container starts.
3. Start the loop with the recipe that trained 332 to 504:
   `scripts/launch-modal-loop.ps1 -Init big504-808970a6d2.pt -Gen 505 -K 4
   -Games 8192 -Lr 2e-4 -MinNew 1000000 -Sims 32 -TargetSims 256 -QSeed 1
   -ReplayFraction 0.65 -PolicyTarget gumbel -RootValueWeight 0.5 -UntilGen
   555`.
   - The launcher prints the driver's pid and returns. `modal-loop.log`
     under `C4_NEURAL_ROOT` then shows `loop start`, or `driver stopped:`
     with the reason when the driver refused to start: an argument or
     setting it cannot read, a checkpoint or corpus that is not on the
     Volume, a journal it will not take over, or an interpreter without
     `modal`.
   - `-ActionValueWeight 0.5` is worth adding. It teaches the Q head from
     the searches of self-play, by visits. Without it only the solved
     boards teach that head, though it seeds every untried move on all 412:
     in Chaos on 8×8, on 10×10 and on 8×8 at Connect 5 its error was larger
     than that of simply taking the parent's value. New on 2026-12-22, and
     not yet tried in a run.
   - With `replay-gpu/` empty, the first learner waits until the actors
     have written a whole replay window of 4 million positions: about
     twenty-one runs of 8192 games and $8. A learner with no replay would
     train on the exact rows alone, and one with a partial window would
     repeat it for many epochs. The driver waits only when `replay-gpu/` is
     empty at a run's start; it cannot count the positions in shards already
     there. One stray shard - a `--task selfplay-gpu` smoke run without
     `--out-subdir`, say, about 90,000 rows for 4096 games - starts the first
     learner at once, and at the recipe's settings that learner draws each of
     those rows about 45 times.
   - The journal, `modal-loop.calls.json` beside the log, is the run: the
     generation and checkpoint it has reached, the fresh positions counted,
     and every call in flight. To resume a run however it ended, start it
     with that generation and checkpoint. The driver refuses any other and
     names the two, so this command line cannot start again from 504 once
     the run has moved on, as it silently did until 2026-12-22. To start
     another run, remove the file.
   - The workspace's spend limit stops the loop like the stop file: the
     calls in flight are collected and nothing more is submitted.
   - `-UntilGen` stops the loop once that generation is published: the
     self-play still running is cancelled, and the arena due at that
     generation still plays.
   - An imported checkpoint has no lineage record, so it is a root. The
     first arena plays generation 510 against 505, and 504 itself is never
     an arena opponent: an arena looks five generations back, only at
     multiples of five. Compare a milestone against 504 by hand, with
     `--task arena --model <newer>.pt --subdir big504-808970a6d2.pt`,
     which plays the loop's arena (every board, 6 games each at 32
     simulations, seed 7) unless `--shapes`, `--games`, `--sims` or
     `--seed` say otherwise. The seed alone decides the openings, so it
     replays a pair the loop logged.

## The exact-table corpus

The learner reads its exact shards from one directory on the Modal Volume:
`datasets-v3` unless told otherwise (`learn(exact_subdir=...)`, the
driver's 21st argument, `scripts/launch-modal-loop.ps1 -ExactSubdir`,
`--exact-subdir` on `modal_app.py`). A learner whose directory is missing,
or holds no training rows, fails instead of quietly training on replay
alone with its Q loss at zero; `allow_no_exact` (`DISTILL_ALLOW_NO_EXACT=1`
for a local run) is the explicit way to do that on purpose.

The corpus that went with the Volume on 2026-09-15 was rebuilt on
2026-09-23/24 as `datasets-v3`, and deleted with the rest of the 505-555
run on 2026-09-25, so it has to be rebuilt before training resumes. That
rebuild covered thirteen of the fifteen solved boards, each sampled
uniformly over its reachable states, 25,000 positions to a shard:

| rule set | boards (Connect 4 unless marked) | shards |
| --- | --- | --- |
| classic | 4×4 c3, 4×4, 4×5, 4×6, 5×5, 5×6, 5×7, 6×6 | `-0000` to `-0015` each |
| chaos | 4×4 c3, 4×4, 4×5, 5×5, 5×6 | `-0000` to `-0015` each |

Chaos 6×6 (`-0000` to `-0015`) and 5×7 (`-0000` to `-0013`) were not drawn.
Sampling a 360-500 GB table through a 32 GB Modal container ran at a few
positions a second. The solved tables of all fifteen boards were kept off
Modal, and any of them can be sampled locally without solving it again, some
200 positions a second on one core (measured on Chaos 5×5):
1. Unpack the board, and rebuild any stale rank sidecars with
   `scripts/build-pair-rank-sidecars.py`.
2. Run `python -m neural.build_dataset <out> <samples> <dir>:R:C:K:M` from
   local SSD. `DATASET_START_INDEX` numbers the first shard. Stopped and
   started again, it goes on after the shards it has finished.
3. Upload each shard into the corpus with `modal volume put connect4-tables
   <shard> datasets-v3/`.

Shard `-0000` of each board is its held-out shard, sampled only from the
positions `neural/data_split.py` reserves; every later shard avoids them.
On Modal, the corpus is built per board in the order below. Every command is `modal run
neural/modal_app.py` from the Modal environment, and `M` is `chaos` or
`classic`:

1. Solve: `--task solve --rows R --columns C --connect K --mode M`, with
   `--threads 32` for the large boards. The pair tables land in
   `M-RxC-cK`. The September rebuild took 12 minutes on 32 threads for
   chaos 5×6, 4.1 hours for chaos 6×6 (71 minutes in an earlier run) and
   7.0 hours for chaos 5×7; on 8 threads 3 minutes for classic 5×6, 1.5
   hours for classic 6×6 and 3.2 hours for classic 5×7. The boards up to
   5×5 take a minute at most. For the hours-long ones use `modal run
   --detach neural/modal_app.py`: without `--detach` the app, and the solve
   with it, ends when the terminal that started it does.
2. Rank sidecars and the first 150,000 samples: `--task prepare --subdir
   M-RxC-cK --rows R --columns C --connect K --mode M --samples 150000
   --out-subdir datasets-v3` (shards `-0000` to `-0005`).
3. Ten more training shards: `--task dataset --subdir M-RxC-cK --rows R
   --columns C --connect K --mode M --samples 250000 --start-index 6
   --out-subdir datasets-v3` (shards `-0006` to `-0015`, 375,000 training
   positions a board), spawned for the thirteen boards in the table at once
   by a local script.

Each shard is drawn from a seed made of its board and number, so the same
tables give the same shards whoever draws them, and a call that Modal
preempts and starts again keeps the shards it had finished. Without
`--out-subdir` both `prepare` and `dataset` write to `datasets/`, which the
learner does not read unless pointed at it.

## How well it plays

Blunder rate is the share of positions where the move chosen is not exactly
optimal, measured against the solved tables on positions held out of
training since 2026-09-06. The distinction that matters is *what chooses the
move*: the policy head answers instantly from the current position, while
the search looks ahead, and only the search is what plays. On the same
network - the shipped generation 504 - on 2048 held-out positions per board
(the positions reserved by `neural/data_split.py`; the generations before
that date learned from a corpus without the split):

| board | policy head | 32 sims | 128 sims | 256 sims |
| --- | --- | --- | --- | --- |
| 6×6 classic | 0.34% | 0.00% | 0.00% | 0.00% |
| 5×7 classic | 0.88% | 0.15% | 0.05% | 0.05% |
| 5×6 classic | 0.34% | 0.05% | 0.05% | 0.00% |
| 4×6 classic | 0.24% | 0.00% | 0.00% | 0.00% |
| 6×6 chaos | 5.37% | 1.07% | 0.73% | 0.59% |
| 5×6 chaos | 3.71% | 0.59% | 0.20% | 0.20% |
| 5×5 chaos | 4.79% | 0.83% | 0.44% | 0.24% |
| 4×5 chaos | 4.54% | 0.88% | 0.44% | 0.34% |

Pooled over all fifteen solved boards the player misses 0.29% of positions
at 32 simulations, 0.16% at 128 and 0.11% at 256 (chaos 0.60 / 0.32 / 0.23%,
classic 0.02 / 0.01 / 0.01%). Chaos is harder for the same
network by roughly an order of magnitude, which is what the transforms
cost: they move material across the whole board, so a position's value can
turn on a line that a drop could never create.

These rates have barely moved for a hundred generations, and that is a
property of the boards they are measured on rather than of the training:
every solved board is small, and on small boards the arena finds nothing
left to win either - at 128 simulations generation 504 scores 50.1% against
the generation it replaced on boards of 30 cells or fewer, and 53.3% on
larger ones. Where the tables can see, the player is already close to
exact; the boards a person actually plays on are the ones only the arena
reaches.

The positions are drawn uniformly from all reachable ones, and most of those
allow no mistake. Of 2,000 drawn on Chaos 5×5, 56% had an immediate win and
22% no wrong move at all, which leaves 23% with a real decision. So 0.24% at
256 simulations is about one real decision in a hundred.

The figures in this paragraph date from 2026-09-03, from a network of about
generation 60 with 256 channels, and have not been measured since. Search
depth grows with the simulation count but slowly, since each doubling adds
about one ply to the principal line: 6 plies at 16 simulations, 9 at 64, 11
at 128, 12 at 256, 14 at 512. Doubling from 128 to 256 is worth only 2.4
points of playing strength head to head, and the exploration constant is flat
anywhere from 1.5 upward.

How many simulations fit in the budget is a separate question, and the
answer changed: the search evaluates a batch of leaves per network call
rather than one. A single position leaves the GPU almost idle - one costs
18.1 ms in a browser here and eight cost 20.2 ms - so batching cut the cost
of a simulation about fourfold and the budget now runs 512 simulations
where it ran 99. Each leaf on a collected path carries a virtual loss until
its result arrives, so a batch explores several lines instead of eight
copies of one.

A batch has a price of its own, which only a small search pays: its leaves
are chosen before any of them is evaluated, so a search of two batches
learns from its own results once. On the 60 positions of the benchmark
below, where the policy head alone finds 50 of the only winning moves, the
search plays this many (generation 504, measured 2026-12-22):

| simulations | one at a time | batches of 2 | batches of 4 | batches of 8 |
| --- | --- | --- | --- | --- |
| 4 | 54 | | | |
| 8 | 54 | | | |
| 16 | 56 | 58 | 54 | 50 |
| 32 | 57 | 57 | 58 | 55 |
| 64 | | | | 57 |

From 16 simulations up, a search of eight times its batch or more plays 56 to
58 whatever the batch, one of four times its batch 54 or 55, and 16
simulations in batches of eight play no more than the network does with no
search at all. So no search runs fewer than 16 simulations, and a backend
that evaluates in batches runs what eight full batches hold at least: 64
simulations on WebGPU (`minimumSimulations` in `src/neural-runtime.js`).
Smaller batches at the old minimum would have cost a GPU about as much:
every WebGPU call is padded to eight positions, so 16 simulations in twos
take eight calls after the root's, where 64 in eights take eight or nine,
for a quarter of the search.

What the minimum costs is time on a GPU too slow for it, or one that Move
now interrupts early: up to nine or ten network calls a move, where 16
simulations took three or four. The root's evaluation is one call and the
batches follow, the first holding only as many positions as the root has
moves. From the empty board ten moves fill it, on 10×10 or in Chaos on 6×7,
and 64 simulations take 9 calls against 3 for 16; the seven columns of
classic 6×7, or the five of 5×5, leave the last simulations a call of
their own, 10 against 4. Later in a game it is fewer, since a batch is
filled only with positions the rules leave open and the last search did not
ask for. One move escapes the floor
in batches, the one during which a GPU fails: its search ends on the CPU's
count, as few as 16, with the simulations the GPU gathered in eights
counted towards it - at worst the table's 16 in batches of eight - and
that is left alone, since it is one move for each failure, the restart on
WebAssembly has already made it late, and the fallback is better kept
simple.

What the rules prove and what is remembered are worth this much against the
search as it was before, with the same network and the same number of
simulations (measured 2026-12-22 on generation 504, over 300 random
openings, each played twice with the colours swapped; 50% is even, and the
brackets are 95% intervals):

| board | simulations | openings | score | positions evaluated a move |
| --- | --- | --- | --- | --- |
| Chaos 6×7 | 16 | 80 | 60.9% [56.9, 65.0] | 14.4 → 5.3 |
| Chaos 8×8 | 16 | 50 | 63.0% [57.0, 69.0] | 15.0 → 6.4 |
| Chaos 6×7 | 64 in eights | 30 | 55.8% [49.8, 61.9] | 51.9 → 19.4 |
| classic 6×7 | 16 | 80 | 50.0%, every opening even | 15.1 → 7.3 |
| classic 9×9 connect 5 | 16 | 30 | 50.0%, every opening even | 15.7 → 8.1 |
| classic 6×7 | 64 in eights | 30 | 50.8% [45.3, 56.3] | 54.3 → 24.7 |
| all | | 300 | 55.8% [54.0, 57.5] | 21.8 → 9.7 |

In Chaos one turn of the board can decide a round, and knowing a forced
result a move or two sooner is worth some 80 Elo at 16 simulations. In
classic the two searches part, at 16 simulations, only once the result is
settled. One leaf at a time each position is a network call; in eights a call
holds up to eight.

Those games overstate the calls a player's device is spared, because the
last search foresaw the replies of an opponent that plays like it. Against
Easy, Medium and Hard on 6×7, 16 simulations took 11.0 calls a move instead of
15.9, 31% fewer (266 moves, measured 2026-12-22): from 20% against Easy in
classic to 38% against Hard.

Batching is a GPU win only: WebAssembly is already busy with one position, and
a batch there merely makes a single call block that much longer. What helps a
phone is threads, and multi-threaded WebAssembly needs SharedArrayBuffer,
which only a cross-origin isolated page gets - declared by headers GitHub
Pages does not send. `cross-origin-isolation-worker.js` is a service worker
that adds them to what it serves, so a returning visitor's page is isolated
and inference spreads over four threads: one position costs 410 ms on one
thread and about 167 ms on four, so a move of the minimum 16 simulations takes
at most about 3 s instead of 7. It is registered without a reload, so the
visit that installs it is not interrupted. Only the neural opponent needs the
threads: a player who agrees to its download on that visit is told of one
reload that comes with it, and the round stays as it is. In WebKit on an Apple
M1 a move then came after 4.0 to 4.9 s instead of 7.6 to 9.8, and the first
one, with the download and the reload, after 14 to 16 s instead of 18 to 22
(measured 2026-12-27). The page does not ask for that where the network can
run on a GPU, where the browser would still not isolate it, or where a reload
would lose the round or the scores. `?coi=off` removes the worker and keeps it
off on later visits, until `?coi=on`.

`neural/search_quality.py` produces this table.

### The only-winning-move benchmark in CI

The table above is measured by hand, through the Python stack. What CI
measures is the network the page runs, through `src/neural-runtime.js` and
`src/neural-search.js`: `tests/strength/neural-strength.mjs` puts it to 60
positions in which exactly one legal move keeps a forced win and at least
one loses - 24 on standard 6×7, 12 on smaller classic boards (5×6, 6×5,
5×5) and 24 in Chaos (4×4 Connect 3; 4×4, 4×5, 5×4 and 5×5 Connect 4).
`scripts/neural-strength-positions.mjs` finds them in "sensible random"
games and proves every move's value with the exact solvers. It keeps a
position only when finding the winner takes lookahead: the move is not an
immediate win, nor merely the one move that parries a threat.

Each position goes to the policy head alone and to the search - 32
simulations, the leaves evaluated in batches of eight as on WebGPU - and
the search is scored twice: by the move it plays (the most visited) and by
the move its own values rate highest. Generation 504 finds:

| positions | policy head | search move | search values |
| --- | --- | --- | --- |
| 24 classic 6×7 | 19 | 19 | 22 |
| 12 smaller classic | 11 | 12 | 12 |
| 24 Chaos | 20 | 24 | 24 |
| all 60 | 50 | 55 | 58 |

The test fails when any figure in the last row drops by more than three, or
when the search plays fewer winning moves than the policy head finds, less
two. The move alone would not have caught the batch-packing slip of
September 2026. Put back, it still leaves the search playing 53 of these
moves: the root is evaluated on its own, so the prior steering the search
stays intact, and on tactical positions what the rules prove carries it. The
garbage reaches the search's values instead, which then rate the winner
highest in only 51, and the test fails.

The page plans no search this small in batches of eight: its WebGPU
minimum is 64 simulations, which play 57 of these moves (the table by
batch size above). The test keeps 32: it guards the batched path, and 32
simulations put the same eight-position tensors through the network in half
the time.

`npm run test:strength` runs it. It needs the model (`NEURAL_MODEL` set to
the `.onnx`, or `NEURAL_MODEL_DOWNLOAD=1`) and takes about four minutes on
three WebAssembly threads; `NEURAL_STRENGTH_THREADS` sets the count, which
is otherwise up to four. CI runs it as the `neural-strength` job, and Pages
waits for it. `node scripts/neural-strength-positions.mjs` regenerates the
positions, the same file every time, in under a minute on one core, and
`npm test` re-proves the cheapest 35 of them; new positions need
the numbers above measured again and written into the test's `CALIBRATED`.


## Open questions tracked

- Does ≤5×7 distillation + 6×7 self-play generalize, scored against the
  exact 6×6 table?
- Can the net serve as move-ordering for a future 6×7 winning-strategy
  certificate search (5×7's first-player win warns that 6×7 may be
  decided, in which case the draw-assuming certificate route cannot
  close it)?

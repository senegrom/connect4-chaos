"""Samples exactly-labelled training shards from solved pair tables.

Each shard is a torch .pt file: planes (N,7,10,10) uint8 holding ten
times the network's input (planes_scale 10), legal (N,13) bool, policy
(N,13) float32 (uniform over exactly-optimal actions), wdl (N,) uint8 (0
loss, 1 draw, 2 win) and q (N,13) uint8 (every legal action's exact
value for the mover in the same code, 3 for an illegal action), with the board's
config (rows, columns, connect), its split ("train" or "validation") and
split_version. Sampling is uniform over reachable states; labelling
evaluates every child against the table, so building shards is the
CPU-heavy step and training stays GPU-bound.

Usage:
  python -m neural.build_dataset <out_dir> <samples_per_config> \
      <dir:rows:cols:connect:mode> [...]   (mode: chaos | classic)

DATASET_START_INDEX numbers the first shard (default 0); set it past
the shards a config already has to extend it. A shard that is already there
is kept: a call that was interrupted - Modal restarts a preempted one from
the top - goes on after its last whole shard, and since each shard is drawn
from a seed of its own, it writes the corpus it would have written.
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import torch

from .chaos_game import ACTION_INDEX, to_planes, successors
from .pair_tables import PairTable
from .data_split import SPLIT_VERSION, state_is_validation

SHARD = 25_000


def build(out_dir: Path, samples: int, spec: str, start_index: int = 0) -> None:
    directory, rows, columns, connect, mode = spec.rsplit(":", 4)
    rows, columns, connect = int(rows), int(columns), int(connect)
    if mode not in ('classic', 'chaos'):
        raise ValueError("Dataset mode must be classic or chaos")
    chaos = mode == 'chaos'
    with PairTable(directory, rows, columns, connect, chaos=chaos) as table:
        table.validate()
        tag = f"{rows}x{columns}c{connect}{mode}"

        done = 0
        # Shards are numbered from start_index, so a later run extends a config
        # instead of rewriting it (shard 0000 of each config is the held-out
        # evaluation set and must never be regenerated). A shard's seed is its
        # board and number, but only the stable position partition makes
        # training shards disjoint from validation (including mirrors).
        shard_index = start_index
        started = time.time()
        while done < samples:
            out = out_dir / f"{tag}-{shard_index:04d}.pt"
            validation = shard_index == 0
            count = min(SHARD, samples - done)
            if out.exists():
                # Shards appear whole (see below), so this one is finished -
                # unless an earlier call ended on it with fewer rows.
                rows_there = len(torch.load(out, map_location="cpu", weights_only=True, mmap=True)["wdl"])
                if rows_there != count:
                    raise SystemExit(f"{out} already exists with {rows_there} rows, not {count}; "
                                     "set DATASET_START_INDEX past the existing shards")
                print(f"[{tag}] {out.name} is already there", flush=True)
                done += count
                shard_index += 1
                continue
            rng = random.Random(f"{tag}-{shard_index}")
            planes = torch.zeros((count, 7, 10, 10), dtype=torch.uint8)
            legal = torch.zeros((count, 13), dtype=torch.bool)
            policy = torch.zeros((count, 13), dtype=torch.float32)
            wdl = torch.zeros((count,), dtype=torch.uint8)
            # Exact value of every legal action for the mover (0 loss, 1 draw,
            # 2 win); 3 marks illegal actions and is ignored by the loss.
            q = torch.full((count, 13), 3, dtype=torch.uint8)
            for i in range(count):
                for _attempt in range(10_000):
                    state, value = table.sample_state(rng)
                    if state_is_validation(state, connect, chaos) == validation:
                        break
                else:
                    raise ValueError("Could not sample the requested position partition; check table coverage")
                edges = successors(state, connect, chaos=chaos)
                best = []
                for edge in edges:
                    for_mover = table.edge_value_for_mover(edge)
                    index = ACTION_INDEX[edge.action]
                    legal[i][index] = True
                    q[i][index] = for_mover + 1
                    if for_mover == value:
                        best.append(index)
                encoded = torch.tensor(to_planes(state, connect, chaos=chaos), dtype=torch.float32)
                planes[i] = (encoded * 10).round().to(torch.uint8)
                weight = 1.0 / len(best)
                for index in best:
                    policy[i][index] = weight
                wdl[i] = value + 1
            # Publish atomically: a trainer may be globbing this directory, and a
            # half-written shard read by torch.load is a broken run.
            tmp = out.with_suffix(".pt.tmp")
            torch.save({"planes": planes, "planes_scale": 10, "legal": legal, "policy": policy,
                        "wdl": wdl, "q": q, "config": (rows, columns, connect),
                        "split": "validation" if validation else "train",
                        "split_version": SPLIT_VERSION}, tmp)
            tmp.replace(out)
            done += count
            shard_index += 1
            rate = done / max(1.0, time.time() - started)
            print(f"[{tag}] {done}/{samples} ({rate:.0f} samples/s)", flush=True)


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = int(sys.argv[2])
    start_index = int(os.environ.get("DATASET_START_INDEX", "0"))
    for spec in sys.argv[3:]:
        build(out_dir, samples, spec, start_index)
    print("dataset complete")


if __name__ == "__main__":
    main()

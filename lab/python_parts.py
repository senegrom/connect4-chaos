"""What of the training runs on the processor, and how long it takes there: the exact samples, and an actor's last steps."""
import cProfile
import gzip
import io
import os
import pstats
import random
import sys
import time
from pathlib import Path

import torch

from neural import build_dataset
from neural.data_split import validation_mask

directory, rows, columns, samples = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(2)
out = Path('/tmp/shards')
out.mkdir(exist_ok=True)
spec = f'{directory}:{rows}:{columns}:4:chaos'
for path in out.glob('*'):
    path.unlink()
start = time.time()
table = build_dataset.PairTable(directory, rows, columns, 4)
table.validate()
print(f'{rows}x{columns}: the table checked in {time.time() - start:.1f} s')
table.close()

# The builder checks the table as well, once a call; the profile shows what a sample costs apart from that.
profile = cProfile.Profile()
start = time.time()
build_dataset.build(out, samples, spec, 1)
print(f'{rows}x{columns}: {samples} samples in {time.time() - start:.1f} s with the check of the table')
profile.enable()
build_dataset.build(out, samples, spec, 2)
profile.disable()
text = io.StringIO()
pstats.Stats(profile, stream=text).sort_stats('tottime').print_stats(16)
print('\n'.join(line[:150] for line in text.getvalue().splitlines()[4:26]))

# An actor's shard: 8,192 games give some 194,000 positions, whose split it hashes and which it packs.
count = 50_000
rng = random.Random(1)
planes = torch.zeros((count, 7, 10, 10), dtype=torch.uint8)
for i in range(count):
    r, c = rng.randint(4, 10), rng.randint(4, 10)
    planes[i, 2, :r, :c] = 10
    planes[i, 3] = 4
    planes[i, 4] = 10 * rng.randint(0, 1)
    for col in range(c):
        height = rng.randint(0, r)
        colours = torch.randint(0, 2, (height,), dtype=torch.uint8)
        planes[i, 0, :height, col] = 10 * colours
        planes[i, 1, :height, col] = 10 * (1 - colours)
start = time.time()
validation_mask(planes)
split = time.time() - start
torch.save({'planes': planes}, '/tmp/planes.pt')
start = time.time()
with open('/tmp/planes.pt', 'rb') as src, gzip.open('/tmp/planes.pt.gz', 'wb', compresslevel=1) as dst:
    dst.write(src.read())
packed = time.time() - start
start = time.time()
with gzip.open('/tmp/planes.pt.gz', 'rb') as src:
    src.read()
unpacked = time.time() - start
scale = 194_000 / count
print(f'an actor run of 194,000 positions: the split hashed in {split * scale:.1f} s, packed in {packed * scale:.1f} s, unpacked in {unpacked * scale:.1f} s'
      f' ({os.path.getsize("/tmp/planes.pt.gz") * scale / 1e6:.0f} MB, random boards pack worse than real ones)')

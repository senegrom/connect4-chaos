"""Adds up what the exact solvers printed: positions looked at and time, by board, and whether the outcomes agree."""
import sys
from collections import OrderedDict

runs = OrderedDict()
for argument in sys.argv[1:]:
    name, path = argument.split('=')
    rows = [line.split() for line in open(path) if line.strip()]
    runs[name] = [(r[0], int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6])) for r in rows]
first = next(iter(runs))
for name, rows in runs.items():
    assert len(rows) == len(runs[first]), (name, len(rows), len(runs[first]))
    wrong = [(a, b) for a, b in zip(rows, runs[first]) if a[2] != b[2]]
    print(f'{name}: {len(rows)} positions, outcomes that differ from {first}: {len(wrong)}', wrong[:3])
boards = list(OrderedDict.fromkeys(r[0] for r in runs[first])) + ['all']
print(f"{'board':8}" + ''.join(f'{name:>34}' for name in runs))
for board in boards:
    cells = []
    for rows in runs.values():
        picked = [r for r in rows if board in (r[0], 'all')]
        nodes, spent = sum(r[3] for r in picked), sum(r[5] - r[6] for r in picked)
        cells.append(f'{nodes / 1e6:9.2f} M {spent / 1e6:9.1f} ms {nodes / max(1, spent) * 1e3:6.1f}/us')
    print(f'{board:8}' + ''.join(f'{cell:>34}' for cell in cells))
print('making the table, ms a position:', {name: round(sum(r[6] for r in rows) / len(rows) / 1e6, 2) for name, rows in runs.items()})

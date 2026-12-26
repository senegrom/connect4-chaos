"""Classic positions for both exact solvers: "rows columns connect columns-played", the same file for all of them."""
import random
import sys


def line_through(cells, rows, cols, connect, row, col):
    who = cells[row, col]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            r, c = row + sign * dr, col + sign * dc
            while cells.get((r, c)) == who:
                count += 1
                r, c = r + sign * dr, c + sign * dc
        if count >= connect:
            return True
    return False


def random_round(rng, rows, cols, connect, pieces):
    """Random drops without a finished line."""
    while True:
        cells, heights, moves = {}, [0] * cols, []
        for ply in range(pieces):
            open_columns = [c for c in range(cols) if heights[c] < rows]
            rng.shuffle(open_columns)
            for col in open_columns:
                cells[heights[col], col] = ply % 2
                if line_through(cells, rows, cols, connect, heights[col], col):
                    del cells[heights[col], col]
                    continue
                heights[col] += 1
                moves.append(col + 1)
                break
            else:
                break
        if len(moves) == pieces:
            return ''.join(map(str, moves))


rng = random.Random(20261226)
for rows, cols in ((4, 4), (4, 5), (5, 4), (4, 6), (6, 4), (5, 5)):
    print(rows, cols, 4, '-')
for rows, cols, empty, count in ((5, 6, 24, 25), (6, 5, 24, 25), (6, 6, 26, 25), (5, 7, 26, 25), (7, 5, 26, 25),
                                 (6, 7, 27, 25), (7, 6, 27, 25), (7, 7, 29, 25)):
    for _ in range(count):
        print(rows, cols, 4, random_round(rng, rows, cols, 4, rows * cols - empty))

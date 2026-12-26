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
if len(sys.argv) == 1:  # many positions, most of them easy
    for rows, cols, empty in ((5, 5, 25), (5, 6, 28), (6, 5, 28), (6, 6, 30), (5, 7, 30), (7, 5, 30), (6, 7, 32), (7, 6, 32), (7, 7, 35)):
        for _ in range(1 if empty == 25 else 60):
            print(rows, cols, 4, random_round(rng, rows, cols, 4, rows * cols - empty) or '-')
else:  # of those, by the counts of a solver that has a limit, the first four a board that take 3 to 30 million positions
    taken = {}
    for line, result in zip(open(sys.argv[1]), open(sys.argv[2])):
        board, count = result.split()[0], int(result.split()[3])
        if board == '5x5' or 3_000_000 <= count <= 30_000_000 and taken.get(board, 0) < 4:
            taken[board] = taken.get(board, 0) + 1
            print(line.strip())

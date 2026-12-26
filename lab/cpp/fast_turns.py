"""A trial copy of the table solver's headers with the turns made the way of search/board.blood, but still in C++."""
import pathlib
import sys

source, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
for path in source.glob('*.[ch]pp'):
    (target / path.name).write_text(path.read_text())
path = target / 'chaos-layers.hpp'
text = path.read_text()
start = text.index('template <typename Visit>\nvoid forEachTransform(')
end = text.index("// Whichever of a board and its mirror image comes first")
path.write_text(text[:start] + '''// For each way a row can lie in a column of `rows` cells: the cells of the turned board (`columns` high) it can fall to.
struct TurnTable {
  std::uint64_t reached[8][8][2][128] = {};
  TurnTable() {
    for (int rows = 1; rows < 8; ++rows) {
      for (int columns = 1; columns < 8; ++columns) {
        for (int back = 0; back < 2; ++back) {
          for (int pattern = 0; pattern < 1 << rows; ++pattern) {
            for (int row = 0; row < rows; ++row) {
              if ((pattern >> row & 1) == 0) continue;
              const int column = back == 0 ? row : rows - 1 - row;
              reached[rows][columns][back][pattern] |= ((std::uint64_t{1} << columns) - 1) << (column * (columns + 1));
            }
          }
        }
      }
    }
  }
};
inline const TurnTable TURNS;

template <typename Visit>
void forEachTransform(const Masks& masks, const int* heights, int rows, int columns, Visit&& visit) {
  const int stride = rows + 1;
  {
    Masks flipped;
    for (int column = 0; column < columns; ++column) {
      const int height = heights[column];
      const int base = column * stride;
      const std::uint64_t occupied = (std::uint64_t{1} << height) - 1;
      const std::uint64_t reversed = REVERSE.table[height][(masks.mover >> base) & occupied];
      flipped.mover |= reversed << base;
      flipped.opponent |= (occupied ^ reversed) << base;
    }
    visit(flipped, heights, false);
  }
  const int targetStride = columns + 1;
  std::uint64_t bottoms = 0;
  for (int column = 0; column < rows; ++column) bottoms |= std::uint64_t{1} << (column * targetStride);
  const std::uint64_t cells = (std::uint64_t{1} << rows) - 1;
  for (int back = 0; back < 2; ++back) {
    const std::uint64_t* const reached = TURNS.reached[rows][columns][back];
    Masks rotated;
    std::uint64_t tops = bottoms;
    int at = back == 0 ? (columns - 1) * stride : 0;
    const int step = back == 0 ? -stride : stride;
    for (int column = 0; column < columns; ++column, at += step) {
      const std::uint64_t mover = reached[masks.mover >> at & cells], opponent = reached[masks.opponent >> at & cells];
      rotated.mover |= tops & mover;
      rotated.opponent |= tops & opponent;
      tops += tops & (mover | opponent);
    }
    int rotatedHeights[MAX_SIDE];
    for (int column = 0; column < rows; ++column) {
      rotatedHeights[column] = __builtin_ctzll(tops >> (column * targetStride));
    }
    visit(rotated, rotatedHeights, true);
  }
}

''' + text[end:])
path = target / 'chaos-layers.hpp'
text = path.read_text()
old = text[text.index('inline bool maskHasLine('):text.index('// Hands each transformation')] if '// Hands each transformation' in text else ''
assert old
path.write_text(text.replace(old, '''inline bool maskHasLine(std::uint64_t mask, int rows, int connect) {
  const int stride = rows + 1;
  if (connect == 4) {
    std::uint64_t found = 0;
    for (const int shift : {1, stride, stride + 1, stride - 1}) {
      const std::uint64_t pairs = mask & mask >> shift;
      found |= pairs & pairs >> (2 * shift);
    }
    return found != 0;
  }
  for (const int shift : {1, stride, stride + 1, stride - 1}) {
    std::uint64_t run = mask;
    for (int step = 1; step < connect && run != 0; ++step) run &= mask >> (shift * step);
    if (run != 0) return true;
  }
  return false;
}

'''))

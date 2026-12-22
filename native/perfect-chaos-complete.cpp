// Complete exact solver for small Chaos Mode boards.
//
// Chaos Mode is a directed graph rather than a tree: flips and rotations can
// revisit earlier positions, and a rotation transposes the board. This solves
// the whole reachable graph from the empty board by ranked retrograde
// analysis, using the same game model as src/chaos-solver.js:
//
//   * colours are normalised so the side to move is always "mover";
//   * horizontal reflection is canonicalised;
//   * terminal outcomes are edge labels, not nodes;
//   * a transformation that completes lines for both players loses for the
//     player who made it;
//   * closed unresolved cycles are draws, which is what the automatic
//     threefold-repetition rule produces from a fresh root.
//
// Memory is sized by the number of REACHABLE states, not by the index space.
// A dense mixed-radix index over every gravity-valid arrangement is used only
// as a key; a rank/select bitset maps it to a compact ordinal. That is what
// lets 10^9-state boards fit where the naive per-index arrays would not.
// Value resolution proceeds by rank iteration with successor lists
// regenerated on demand each round, so neither a forward-edge nor a
// reverse-edge list is ever materialised.
//
// Index: each column of an R-row board is a stack of height h with h colour
// bits, encoded as (2^h - 1) + colourBits, so a column takes 2^(R+1)-1 values
// and a board is a mixed-radix number over its columns. A board and its
// transpose share one index space laid out as two consecutive blocks.
//
// Certificates (C4CFUL1) are the closure a starting role actually reaches: one
// stored action per AI position, every legal opponent reply explored, with the
// mover-relative value of every AI position recorded. A drawn position prefers
// an action back into a state the closure already contains, which roughly
// halves the file; a won position keeps the rank-reducing action that makes
// the win finite. scripts/perfect-chaos-complete.mjs replays every certificate
// through the game's own engine.js before it is accepted.

#include <algorithm>
#include <array>
#include "atomic-load.hpp"
#include "checkpoint-io.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using connect4::VALUE_UNKNOWN;
using connect4::packValue;
using connect4::parseNumber;
using connect4::readExact;
using connect4::secondsSince;
using connect4::unpackValue;
using connect4::writeAll;

constexpr int WIN = 1;
constexpr int DRAW = 0;
constexpr int LOSS = -1;
constexpr int NOT_TERMINAL = 2;
constexpr std::uint8_t NO_ACTION = 0xffu;
constexpr int MAX_SIDE = 8;
constexpr int MAX_EDGES = MAX_SIDE + 3;   // every column plus flip and two rotations

constexpr int ACTION_DROP = 0;
constexpr int ACTION_FLIP = 1;
constexpr int ACTION_ROTATE_CW = 2;
constexpr int ACTION_ROTATE_CCW = 3;

// ---------------------------------------------------------------------------
// Board model
// ---------------------------------------------------------------------------

struct Board {
  int rows = 0;
  int columns = 0;
  // cells[row][column], row 0 at the bottom. 0 empty, 1 mover, 2 opponent.
  std::array<std::array<std::uint8_t, MAX_SIDE>, MAX_SIDE> cells{};

  void clear(int selectedRows, int selectedColumns) {
    rows = selectedRows;
    columns = selectedColumns;
    for (auto& row : cells) row.fill(0);
  }

  int height(int column) const {
    int count = 0;
    while (count < rows && cells[count][column] != 0) ++count;
    return count;
  }

  bool full() const {
    for (int column = 0; column < columns; ++column) {
      if (cells[rows - 1][column] == 0) return false;
    }
    return true;
  }
};

struct Layout {
  int rows = 0;
  int columns = 0;
  std::uint64_t radix = 0;
  std::uint64_t size = 0;
  std::uint64_t offset = 0;
};

struct Geometry {
  int connect = 0;
  std::array<Layout, 2> shapes{};
  int shapeCount = 0;
  std::uint64_t total = 0;

  const Layout& layoutFor(int rows, int columns) const {
    for (int index = 0; index < shapeCount; ++index) {
      if (shapes[index].rows == rows && shapes[index].columns == columns) return shapes[index];
    }
    throw std::runtime_error("board shape is outside the solved index space");
  }
};

Geometry makeGeometry(int rows, int columns, int connect) {
  if (rows < 1 || rows >= MAX_SIDE || columns < 1 || columns >= MAX_SIDE) {
    throw std::range_error("board dimensions are out of range");
  }
  if (connect < 1 || connect > std::max(rows, columns)) {
    throw std::range_error("connect length does not fit the board");
  }
  Geometry geometry;
  geometry.connect = connect;
  auto addShape = [&geometry](int shapeRows, int shapeColumns) {
    Layout layout;
    layout.rows = shapeRows;
    layout.columns = shapeColumns;
    layout.radix = (std::uint64_t{1} << (shapeRows + 1)) - 1;
    layout.size = 1;
    for (int index = 0; index < shapeColumns; ++index) {
      layout.size *= layout.radix;
      if (layout.size > (std::uint64_t{1} << 36)) {
        throw std::runtime_error("index space is too large for this solver");
      }
    }
    layout.offset = geometry.total;
    geometry.total += layout.size;
    geometry.shapes[geometry.shapeCount++] = layout;
  };
  addShape(rows, columns);
  if (rows != columns) addShape(columns, rows);
  return geometry;
}

std::uint64_t encode(const Geometry& geometry, const Board& board) {
  const Layout& layout = geometry.layoutFor(board.rows, board.columns);
  std::uint64_t index = 0;
  for (int column = board.columns - 1; column >= 0; --column) {
    const int height = board.height(column);
    std::uint64_t colour = 0;
    for (int row = 0; row < height; ++row) {
      if (board.cells[row][column] == 1) colour |= std::uint64_t{1} << row;
    }
    index = index * layout.radix + ((std::uint64_t{1} << height) - 1) + colour;
  }
  return layout.offset + index;
}

void decode(const Geometry& geometry, std::uint64_t global, Board& board) {
  int shape = 0;
  for (int index = geometry.shapeCount - 1; index >= 0; --index) {
    if (global >= geometry.shapes[index].offset) {
      shape = index;
      break;
    }
  }
  const Layout& layout = geometry.shapes[shape];
  std::uint64_t index = global - layout.offset;
  board.clear(layout.rows, layout.columns);
  for (int column = 0; column < layout.columns; ++column) {
    const std::uint64_t value = index % layout.radix;
    index /= layout.radix;
    int height = 0;
    while (((std::uint64_t{1} << (height + 1)) - 1) <= value) ++height;
    const std::uint64_t colour = value - ((std::uint64_t{1} << height) - 1);
    for (int row = 0; row < height; ++row) {
      board.cells[row][column] = ((colour >> row) & 1) != 0 ? 1 : 2;
    }
  }
}

Board mirror(const Board& board) {
  Board result;
  result.clear(board.rows, board.columns);
  for (int row = 0; row < board.rows; ++row) {
    for (int column = 0; column < board.columns; ++column) {
      result.cells[row][board.columns - 1 - column] = board.cells[row][column];
    }
  }
  return result;
}

std::uint64_t canonicalIndex(const Geometry& geometry, const Board& board) {
  return std::min(encode(geometry, board), encode(geometry, mirror(board)));
}

void applyGravity(Board& board) {
  for (int column = 0; column < board.columns; ++column) {
    std::array<std::uint8_t, MAX_SIDE> stack{};
    int count = 0;
    for (int row = 0; row < board.rows; ++row) {
      if (board.cells[row][column] != 0) stack[count++] = board.cells[row][column];
      board.cells[row][column] = 0;
    }
    for (int row = 0; row < count; ++row) board.cells[row][column] = stack[row];
  }
}

Board flipBoard(const Board& board) {
  Board result;
  result.clear(board.rows, board.columns);
  for (int row = 0; row < board.rows; ++row) {
    for (int column = 0; column < board.columns; ++column) {
      result.cells[board.rows - 1 - row][column] = board.cells[row][column];
    }
  }
  applyGravity(result);
  return result;
}

// Same orientation convention as engine.js rotateBoard; row 0 is the bottom
// here and the top there, hence the displayRow conversions.
Board rotateBoard(const Board& board, int direction) {
  Board result;
  result.clear(board.columns, board.rows);
  for (int row = 0; row < board.rows; ++row) {
    for (int column = 0; column < board.columns; ++column) {
      const int displayRow = board.rows - 1 - row;
      int targetDisplayRow;
      int targetColumn;
      if (direction == 1) {
        targetDisplayRow = column;
        targetColumn = board.rows - 1 - displayRow;
      } else {
        targetDisplayRow = board.columns - 1 - column;
        targetColumn = displayRow;
      }
      result.cells[result.rows - 1 - targetDisplayRow][targetColumn] = board.cells[row][column];
    }
  }
  applyGravity(result);
  return result;
}

bool winsThrough(const Board& board, int row, int column, int player, int connect) {
  static constexpr int directions[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
  for (const auto& direction : directions) {
    int count = 1;
    for (const int sign : {1, -1}) {
      int nextRow = row + sign * direction[0];
      int nextColumn = column + sign * direction[1];
      while (nextRow >= 0 && nextRow < board.rows && nextColumn >= 0 && nextColumn < board.columns
             && board.cells[nextRow][nextColumn] == player) {
        ++count;
        nextRow += sign * direction[0];
        nextColumn += sign * direction[1];
      }
    }
    if (count >= connect) return true;
  }
  return false;
}

bool hasLine(const Board& board, int player, int connect) {
  // Bitboard with one guard bit per column (bit column * (rows + 1) + row),
  // so vertical and diagonal shift chains cannot wrap between columns. The
  // geometry caps boards at 7x7, which fits 64 bits with the guards.
  const int stride = board.rows + 1;
  std::uint64_t mask = 0;
  for (int column = 0; column < board.columns; ++column) {
    for (int row = 0; row < board.rows; ++row) {
      if (board.cells[row][column] == player) {
        mask |= std::uint64_t{1} << (column * stride + row);
      }
    }
  }
  const int shifts[4] = {1, stride, stride + 1, stride - 1};
  for (const int shift : shifts) {
    std::uint64_t run = mask;
    for (int step = 1; step < connect && run != 0; ++step) {
      run &= mask >> (shift * step);
    }
    if (run != 0) return true;
  }
  return false;
}

struct Edge {
  std::uint8_t action;
  std::uint8_t column;
  std::int8_t terminal;      // WIN / DRAW / LOSS for the mover, or NOT_TERMINAL
  std::uint64_t next;        // canonical index of the child when non-terminal
};

struct EdgeList {
  std::array<Edge, MAX_EDGES> values{};
  int count = 0;
};

// Every legal action from a mover-relative position; children are
// re-normalised so the next player becomes the mover.
void successors(const Geometry& geometry, const Board& board, EdgeList& edges) {
  edges.count = 0;
  if (board.full()) return;

  auto settle = [&](Board next, int action, int column, bool dropWin) {
    int terminal = NOT_TERMINAL;
    if (action == ACTION_DROP) {
      if (dropWin) terminal = WIN;
      else if (next.full()) terminal = DRAW;
    } else {
      const bool moverLine = hasLine(next, 1, geometry.connect);
      const bool opponentLine = hasLine(next, 2, geometry.connect);
      if (moverLine && opponentLine) terminal = LOSS;
      else if (moverLine) terminal = WIN;
      else if (opponentLine) terminal = LOSS;
      else if (next.full()) terminal = DRAW;
    }
    std::uint64_t child = 0;
    if (terminal == NOT_TERMINAL) {
      for (int row = 0; row < next.rows; ++row) {
        for (int c = 0; c < next.columns; ++c) {
          const std::uint8_t cell = next.cells[row][c];
          if (cell != 0) next.cells[row][c] = cell == 1 ? 2 : 1;
        }
      }
      child = canonicalIndex(geometry, next);
    }
    edges.values[edges.count++] = Edge{
        static_cast<std::uint8_t>(action), static_cast<std::uint8_t>(column),
        static_cast<std::int8_t>(terminal), child};
  };

  for (int column = 0; column < board.columns; ++column) {
    const int height = board.height(column);
    if (height >= board.rows) continue;
    Board next = board;
    next.cells[height][column] = 1;
    settle(next, ACTION_DROP, column, winsThrough(next, height, column, 1, geometry.connect));
  }
  settle(flipBoard(board), ACTION_FLIP, 0, false);
  settle(rotateBoard(board, 1), ACTION_ROTATE_CW, 0, false);
  settle(rotateBoard(board, -1), ACTION_ROTATE_CCW, 0, false);
}

// ---------------------------------------------------------------------------
// Rank/select bitset: canonical index -> compact ordinal
// ---------------------------------------------------------------------------

// The bitset is cut into pages, and a page takes memory only once it holds a
// state. On a dense board that is nearly all of them; with connect 3, where
// one index in 430 (4x7) or 1,400 (5x6) is reachable, it is what lets the
// board fit.
class ReachableIndex {
 public:
  explicit ReachableIndex(std::uint64_t universe)
      : slots_((universe + PAGE_STATES - 1) / PAGE_STATES, NO_PAGE) {}

  bool test(std::uint64_t index) const {
    const std::uint32_t slot = slots_[index / PAGE_STATES];
    return slot != NO_PAGE && ((page(slot).words[wordOf(index)] >> (index & 63)) & 1) != 0;
  }

  void set(std::uint64_t index) {
    pageAt(index / PAGE_STATES).words[wordOf(index)] |= std::uint64_t{1} << (index & 63);
  }

  // Must be called once all bits are set: lists the used pages in index order
  // and gives each, and each of its words, the number of states before it.
  // Counts are 32-bit, which caps a solve at 2^32 - 1 reachable states;
  // anything near that could not hold its value arrays in memory anyway, and
  // overflow is refused rather than wrapped.
  void finalize() {
    used_.clear();
    count_ = 0;
    for (std::size_t number = 0; number < slots_.size(); ++number) {
      if (slots_[number] == NO_PAGE) continue;
      used_.push_back(static_cast<std::uint32_t>(number));
      Page& page = pageAt(number);
      page.before = static_cast<std::uint32_t>(count_);
      std::uint16_t inPage = 0;
      for (std::size_t word = 0; word < PAGE_WORDS; ++word) {
        page.beforeWord[word] = inPage;
        inPage = static_cast<std::uint16_t>(inPage + __builtin_popcountll(page.words[word]));
      }
      count_ += inPage;
      if (count_ > 0xffffffffull) {
        throw std::runtime_error("reachable states exceed the 32-bit rank directory");
      }
    }
  }

  // Ordinal of a successor: the number of reachable states before it. The
  // successor must be reachable itself: the count at a missing index is
  // silently the next state's ordinal, so a bitset that lost a state would
  // read another state's value; refuse instead.
  std::uint64_t rankOfSet(std::uint64_t index) const {
    if (!test(index)) throw std::runtime_error("a successor is missing from the reachable set");
    const Page& found = page(slots_[index / PAGE_STATES]);
    const std::size_t word = wordOf(index);
    const std::uint64_t below = found.words[word] & ((std::uint64_t{1} << (index & 63)) - 1);
    return std::uint64_t{found.before} + found.beforeWord[word]
        + static_cast<std::uint64_t>(__builtin_popcountll(below));
  }

  // Canonical index of the ordinal-th state; the inverse of rankOfSet().
  std::uint64_t select(std::uint64_t ordinal) const {
    const std::size_t at = pageHolding(ordinal);
    const Page& found = page(slots_[used_[at]]);
    const std::uint64_t inPage = ordinal - found.before;
    std::size_t word = PAGE_WORDS - 1;
    while (found.beforeWord[word] > inPage) --word;
    std::uint64_t bits = found.words[word];
    for (std::uint64_t skip = inPage - found.beforeWord[word]; skip != 0; --skip) bits &= bits - 1;
    return used_[at] * PAGE_STATES + word * 64 + static_cast<std::uint64_t>(__builtin_ctzll(bits));
  }

  std::uint64_t count() const { return count_; }

  // The used pages, in index order: a sweep deals out ranges of them.
  std::size_t pageCount() const { return used_.size(); }

  std::size_t pageHolding(std::uint64_t ordinal) const {
    const auto after = std::upper_bound(used_.begin(), used_.end(), ordinal,
        [this](std::uint64_t wanted, std::uint32_t number) {
          return wanted < page(slots_[number]).before;
        });
    return static_cast<std::size_t>(after - used_.begin()) - 1;
  }

  std::uint64_t firstOrdinal(std::size_t at) const { return page(slots_[used_[at]]).before; }

  // Visits the states of used pages [begin, end) in increasing index order.
  template <typename Visit>
  void forEachInPages(std::size_t begin, std::size_t end, Visit&& visit) const {
    for (std::size_t at = begin; at < end; ++at) {
      const Page& found = page(slots_[used_[at]]);
      const std::uint64_t base = used_[at] * PAGE_STATES;
      for (std::size_t word = 0; word < PAGE_WORDS; ++word) {
        for (std::uint64_t bits = found.words[word]; bits != 0; bits &= bits - 1) {
          visit(base + word * 64 + static_cast<std::uint64_t>(__builtin_ctzll(bits)));
        }
      }
    }
  }

  std::size_t bytes() const {
    return (slots_.size() + used_.size()) * sizeof(std::uint32_t)
        + chunks_.size() * CHUNK_PAGES * sizeof(Page);
  }

  // The pages as stored in a checkpoint: number, then words. A loader adds
  // them back and calls finalize() as if discovery had just finished.
  static constexpr std::uint64_t PAGE_STATES = 4096;
  static constexpr std::size_t PAGE_WORDS = PAGE_STATES / 64;
  using Words = std::array<std::uint64_t, PAGE_WORDS>;

  std::uint64_t pageNumber(std::size_t at) const { return used_[at]; }
  const Words& pageWords(std::size_t at) const { return page(slots_[used_[at]]).words; }
  std::uint64_t pageLimit() const { return slots_.size(); }
  void addPage(std::uint64_t number, const Words& words) { pageAt(number).words = words; }
  void clear() {
    std::fill(slots_.begin(), slots_.end(), NO_PAGE);
    chunks_.clear();
    pages_ = 0;
  }

 private:
  struct Page {
    Words words{};
    std::array<std::uint16_t, PAGE_WORDS> beforeWord{};
    std::uint32_t before = 0;
  };
  static constexpr std::uint32_t NO_PAGE = 0xffffffffu;
  static constexpr std::size_t CHUNK_PAGES = 1024;

  static std::size_t wordOf(std::uint64_t index) { return (index % PAGE_STATES) >> 6; }
  Page& page(std::uint32_t slot) const { return chunks_[slot / CHUNK_PAGES][slot % CHUNK_PAGES]; }

  Page& pageAt(std::uint64_t number) {
    std::uint32_t& slot = slots_[number];
    if (slot == NO_PAGE) {
      if (pages_ % CHUNK_PAGES == 0) chunks_.push_back(std::make_unique<Page[]>(CHUNK_PAGES));
      slot = pages_++;
    }
    return page(slot);
  }

  std::vector<std::uint32_t> slots_;                // page number -> its place in chunks_
  std::vector<std::unique_ptr<Page[]>> chunks_;
  std::uint32_t pages_ = 0;
  std::vector<std::uint32_t> used_;                 // used page numbers, ascending
  std::uint64_t count_ = 0;
};

// ---------------------------------------------------------------------------
// Solution over compact ordinals
// ---------------------------------------------------------------------------

struct Solution {
  ReachableIndex reachable;
  std::vector<std::uint8_t> value;          // ordinal -> LOSS/DRAW/WIN + 1, or VALUE_UNKNOWN
  std::vector<std::uint8_t> rank;           // ordinal -> attractor rank (0 for draws)
  std::vector<std::uint8_t> action;         // ordinal -> action | column << 2, or NO_ACTION
  std::uint64_t states = 0;
  std::uint64_t wins = 0;
  std::uint64_t draws = 0;
  std::uint64_t losses = 0;
  int maximumRank = 0;
  int rootValue = 0;
  std::uint64_t rootOrdinal = 0;

  explicit Solution(std::uint64_t universe) : reachable(universe) {}
};

// ---------------------------------------------------------------------------
// Checkpoints: <path>.bitset once after discovery, <path>.round per round.
// ---------------------------------------------------------------------------

constexpr char CHECKPOINT_MAGIC[8] = {'C', '4', 'C', 'K', 'P', 'T', '2', '\0'};
// Bump whenever a change can alter a stored bit, value, rank or action, or the
// layout of the files, so a resumed solve never continues from checkpoints
// written before it.
constexpr std::uint32_t CHECKPOINT_FORMAT_VERSION = 2;

struct CheckpointHeader {
  char magic[8];
  std::uint8_t rows;
  std::uint8_t columns;
  std::uint8_t connect;
  std::uint8_t zero;
  std::uint32_t version;
  std::uint64_t universe;
  std::uint32_t crc;   // CRC-32 of everything after the header
  std::uint32_t pad;
};
static_assert(sizeof(CheckpointHeader) == 32, "the header layout is part of the file format");

CheckpointHeader checkpointHeader(const Geometry& geometry, int rows, int columns) {
  CheckpointHeader header{};
  std::memcpy(header.magic, CHECKPOINT_MAGIC, sizeof(header.magic));
  header.rows = static_cast<std::uint8_t>(rows);
  header.columns = static_cast<std::uint8_t>(columns);
  header.connect = static_cast<std::uint8_t>(geometry.connect);
  header.version = CHECKPOINT_FORMAT_VERSION;
  header.universe = geometry.total;
  return header;
}

// Everything but the checksum, which is checked against the payload read.
bool headerMatches(const CheckpointHeader& seen, const CheckpointHeader& want) {
  return std::memcmp(seen.magic, want.magic, sizeof(want.magic)) == 0
      && seen.rows == want.rows && seen.columns == want.columns
      && seen.connect == want.connect && seen.universe == want.universe
      && seen.version == want.version;
}

// The pages are read straight into the solver's bitset, so a rejected file is
// cleared again: discovery would otherwise skip every state it had left set.
bool loadBitsetCheckpoint(const std::string& path, const CheckpointHeader& want,
                          ReachableIndex& reachable) {
  std::ifstream in(path + ".bitset", std::ios::binary);
  if (!in) return false;
  const auto reject = [&reachable](const char* reason) {
    std::cerr << "[chaos] bitset checkpoint rejected: " << reason << std::endl;
    reachable.clear();
    return false;
  };
  CheckpointHeader seen{};
  std::uint64_t pages = 0;
  if (!readExact(in, &seen, sizeof(seen))) return reject("truncated header");
  if (!headerMatches(seen, want)) return reject("header mismatch");
  if (!readExact(in, &pages, sizeof(pages))) return reject("truncated page count");
  if (pages > reachable.pageLimit()) return reject("page count mismatch");
  connect4::Crc32 crc;
  crc.update(&pages, sizeof(pages));
  std::uint64_t next = 0;
  for (std::uint64_t page = 0; page < pages; ++page) {
    std::uint64_t number = 0;
    ReachableIndex::Words words;
    if (!readExact(in, &number, sizeof(number)) || !readExact(in, words.data(), sizeof(words))) {
      return reject("short read of the bitset body");
    }
    if (number < next || number >= reachable.pageLimit()) return reject("page number out of order");
    next = number + 1;
    crc.update(&number, sizeof(number));
    crc.update(words.data(), sizeof(words));
    reachable.addPage(number, words);
  }
  if (crc.value() != seen.crc) return reject("checksum mismatch");
  std::cerr << "[chaos] bitset checkpoint loaded" << std::endl;
  return true;
}

void writeBitsetCheckpoint(const std::string& path, CheckpointHeader header,
                           const ReachableIndex& reachable) {
  const std::string target = path + ".bitset";
  const std::string temporary = target + ".tmp";
  std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("could not write the bitset checkpoint");
  const std::uint64_t pages = reachable.pageCount();
  connect4::Crc32 crc;
  crc.update(&pages, sizeof(pages));
  bool written = writeAll(out, &header, sizeof(header)) && writeAll(out, &pages, sizeof(pages));
  for (std::size_t at = 0; written && at < pages; ++at) {
    const std::uint64_t number = reachable.pageNumber(at);
    const ReachableIndex::Words& words = reachable.pageWords(at);
    crc.update(&number, sizeof(number));
    crc.update(words.data(), sizeof(words));
    written = writeAll(out, &number, sizeof(number)) && writeAll(out, words.data(), sizeof(words));
  }
  // The checksum is known only now: rewrite the header in place.
  header.crc = crc.value();
  out.seekp(0);
  if (!written || !writeAll(out, &header, sizeof(header))) {
    throw std::runtime_error("could not write the bitset checkpoint");
  }
  connect4::publishDurably(out, temporary, target);
}

struct RoundCheckpoint {
  int round = 0;
  std::uint64_t settledTotal = 0;
  std::uint64_t drawTotal = 0;
};

// The arrays are read straight into the solution, so a rejected file resets
// them: the rank iteration treats any settled-looking value as final.
bool loadRoundCheckpointFrom(const std::string& file, const CheckpointHeader& want,
                             std::uint64_t states, RoundCheckpoint& progress,
                             std::vector<std::uint8_t>& value,
                             std::vector<std::uint8_t>& rank,
                             std::vector<std::uint8_t>& action) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return false;
  CheckpointHeader seen{};
  std::int32_t round = 0;
  std::uint64_t settledTotal = 0;
  std::uint64_t drawTotal = 0;
  std::uint64_t n = 0;
  const auto reject = [&](const char* reason) {
    std::cerr << "[chaos] round checkpoint " << file << " rejected: " << reason << std::endl;
    std::fill(value.begin(), value.end(), VALUE_UNKNOWN);
    std::fill(rank.begin(), rank.end(), 0);
    std::fill(action.begin(), action.end(), NO_ACTION);
    return false;
  };
  if (!readExact(in, &seen, sizeof(seen)) || !headerMatches(seen, want)) return reject("header");
  if (!readExact(in, &round, sizeof(round)) || round <= 0) return reject("round");
  if (!readExact(in, &settledTotal, sizeof(settledTotal))) return reject("settled total");
  if (!readExact(in, &drawTotal, sizeof(drawTotal))) return reject("draw total");
  if (!readExact(in, &n, sizeof(n)) || n != states) return reject("state count");
  if (!readExact(in, value.data(), value.size())) return reject("value array");
  if (!readExact(in, rank.data(), rank.size())) return reject("rank array");
  if (!readExact(in, action.data(), action.size())) return reject("action array");
  connect4::Crc32 crc;
  crc.update(&round, sizeof(round));
  crc.update(&settledTotal, sizeof(settledTotal));
  crc.update(&drawTotal, sizeof(drawTotal));
  crc.update(&n, sizeof(n));
  crc.update(value.data(), value.size());
  crc.update(rank.data(), rank.size());
  crc.update(action.data(), action.size());
  if (crc.value() != seen.crc) return reject("checksum mismatch");
  // Mid-solve a value is LOSS, DRAW, WIN or still unknown; nothing else.
  for (const std::uint8_t packed : value) {
    if (packed > VALUE_UNKNOWN) return reject("value byte out of range");
  }
  std::cerr << "[chaos] round checkpoint loaded through round " << round << std::endl;
  progress.round = round;
  progress.settledTotal = settledTotal;
  progress.drawTotal = drawTotal;
  return true;
}

bool loadRoundCheckpoint(const std::string& path, const CheckpointHeader& want,
                         std::uint64_t states, RoundCheckpoint& progress,
                         std::vector<std::uint8_t>& value,
                         std::vector<std::uint8_t>& rank,
                         std::vector<std::uint8_t>& action) {
  return loadRoundCheckpointFrom(path + ".round", want, states, progress, value, rank, action)
      || loadRoundCheckpointFrom(path + ".round.tmp", want, states, progress, value, rank, action);
}

void writeRoundCheckpoint(const std::string& path, CheckpointHeader header,
                          const RoundCheckpoint& progress,
                          const std::vector<std::uint8_t>& value,
                          const std::vector<std::uint8_t>& rank,
                          const std::vector<std::uint8_t>& action) {
  const std::string target = path + ".round";
  const std::string temporary = target + ".tmp";
  std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("could not write the round checkpoint");
  const std::int32_t round = progress.round;
  const std::uint64_t n = value.size();
  connect4::Crc32 crc;
  crc.update(&round, sizeof(round));
  crc.update(&progress.settledTotal, sizeof(progress.settledTotal));
  crc.update(&progress.drawTotal, sizeof(progress.drawTotal));
  crc.update(&n, sizeof(n));
  crc.update(value.data(), value.size());
  crc.update(rank.data(), rank.size());
  crc.update(action.data(), action.size());
  header.crc = crc.value();
  if (!writeAll(out, &header, sizeof(header))
      || !writeAll(out, &round, sizeof(round))
      || !writeAll(out, &progress.settledTotal, sizeof(progress.settledTotal))
      || !writeAll(out, &progress.drawTotal, sizeof(progress.drawTotal))
      || !writeAll(out, &n, sizeof(n))
      || !writeAll(out, value.data(), value.size())
      || !writeAll(out, rank.data(), rank.size())
      || !writeAll(out, action.data(), action.size())) {
    throw std::runtime_error("could not write the round checkpoint");
  }
  connect4::publishDurably(out, temporary, target);
}

Solution solve(const Geometry& geometry, const Board& root, bool verbose,
               const std::string& checkpointPath, int threadCount,
               std::uint64_t maxStates) {
  const auto start = std::chrono::steady_clock::now();
  Solution solution(geometry.total);
  const CheckpointHeader header = checkpointHeader(geometry, root.rows, root.columns);

  // Phase 1: discovery. Only the bitset is sized by the universe. A matching
  // bitset checkpoint replaces the whole phase.
  const bool discoveredFromCheckpoint = !checkpointPath.empty()
      && loadBitsetCheckpoint(checkpointPath, header, solution.reachable);
  if (discoveredFromCheckpoint) {
    solution.reachable.finalize();
    solution.states = solution.reachable.count();
    if (verbose) {
      std::cerr << "[chaos] discovery loaded from checkpoint states=" << solution.states
                << " seconds=" << secondsSince(start) << std::endl;
    }
  } else {
    std::vector<std::uint64_t> stack;
    const std::uint64_t rootIndex = canonicalIndex(geometry, root);
    solution.reachable.set(rootIndex);
    stack.push_back(rootIndex);
    EdgeList edges;
    Board board;
    std::uint64_t discovered = 0;
    // The rank directory is 32-bit and the value arrays cost three bytes per
    // state, so a board that cannot fit should fail here, in minutes, rather
    // than after hours of paging.
    const std::uint64_t stateCeiling =
        maxStates != 0 && maxStates < 0xffffffffull ? maxStates : 0xffffffffull;
    while (!stack.empty()) {
      const std::uint64_t index = stack.back();
      stack.pop_back();
      ++discovered;
      if (discovered > stateCeiling) {
        throw std::runtime_error(
            "discovery exceeded " + std::to_string(stateCeiling)
            + " states; the board does not fit this solver's memory budget");
      }
      decode(geometry, index, board);
      successors(geometry, board, edges);
      for (int e = 0; e < edges.count; ++e) {
        const Edge& edge = edges.values[e];
        if (edge.terminal != NOT_TERMINAL || solution.reachable.test(edge.next)) continue;
        solution.reachable.set(edge.next);
        stack.push_back(edge.next);
      }
      if (verbose && (discovered & 0xfffff) == 0) {
        std::cerr << "[chaos] discovered=" << discovered << " seconds=" << secondsSince(start) << std::endl;
      }
    }
    solution.reachable.finalize();
    solution.states = solution.reachable.count();
    if (verbose) {
      std::cerr << "[chaos] discovery complete states=" << solution.states
                << " bitsetMB=" << (solution.reachable.bytes() >> 20)
                << " seconds=" << secondsSince(start) << std::endl;
    }
    if (!checkpointPath.empty()) {
      writeBitsetCheckpoint(checkpointPath, header, solution.reachable);
    }
  }

  const std::uint64_t n = solution.states;
  solution.value.assign(n, VALUE_UNKNOWN);
  solution.rank.assign(n, 0);
  solution.action.assign(n, NO_ACTION);

  // Phases 2 and 3 in one: rank iteration with successors regenerated on
  // demand. Materialised successor lists cost about five bytes per edge plus
  // eight bytes per state for an ordinal-to-index table - tens of gigabytes
  // at 10^9 states - while regenerating an edge costs one canonicalIndex and
  // one rank probe. Each round sweeps only the still-unresolved states.
  //
  // Terminal edges are labelled from the mover's perspective (WIN means the
  // mover wins by playing it) and non-terminal children from the child's
  // mover's perspective, so a child value of LOSS is a win for the parent.
  //   win  at rank r : some move wins now (rank 0) or reaches a lost child of rank r-1
  //   loss at rank r : every move loses now or reaches a won child, max child rank r-1
  // A state whose children have all settled with no win on offer can only
  // draw; settling it immediately keeps later sweeps off it. Such draws are
  // final (settled children never change), their drawing action is chosen
  // against settled values, and they never drive the round counter, so
  // win/loss ranks and the maximum rank are exactly the classical ones.
  // Chunk the ordinal space for the sweep threads: page ranges holding
  // roughly equal numbers of states, dealt through an atomic cursor.
  const int threads = threadCount > 1 ? threadCount : 1;
  std::vector<std::size_t> chunkPage{0};
  const std::uint64_t chunkTarget = static_cast<std::uint64_t>(threads) * 16;
  for (std::uint64_t chunk = 1; chunk < chunkTarget; ++chunk) {
    const std::size_t page = solution.reachable.pageHolding(chunk * n / chunkTarget);
    if (page > chunkPage.back()) chunkPage.push_back(page);
  }
  chunkPage.push_back(solution.reachable.pageCount());
  // Runs body(chunkIndex) across every chunk on the sweep threads and joins.
  const auto parallelChunks = [&](auto&& body) {
    if (threads == 1) {
      for (std::size_t chunk = 0; chunk + 1 < chunkPage.size(); ++chunk) body(chunk);
      return;
    }
    std::atomic<std::uint64_t> cursor{0};
    connect4::runThreads(threads, [&](int, const std::atomic<bool>& failed) {
      while (!failed.load(std::memory_order_relaxed)) {
        const std::uint64_t chunk = cursor.fetch_add(1, std::memory_order_relaxed);
        if (chunk + 1 >= chunkPage.size()) return;
        body(static_cast<std::size_t>(chunk));
      }
    });
  };

  RoundCheckpoint progress;
  if (!checkpointPath.empty()
      && loadRoundCheckpoint(checkpointPath, header, n, progress,
                             solution.value, solution.rank, solution.action)
      && verbose) {
    std::cerr << "[chaos] resumed after round=" << progress.round
              << " total=" << (progress.settledTotal + progress.drawTotal) << std::endl;
  }
  std::uint64_t settledTotal = progress.settledTotal;
  std::uint64_t drawTotal = progress.drawTotal;
  int round = progress.round + 1;
  {
    while (true) {
      std::atomic<std::uint64_t> settledShared{0};
      std::atomic<std::uint64_t> drawShared{0};
      parallelChunks([&](std::size_t chunk) {
        EdgeList edges;
        Board board;
        std::uint64_t localSettled = 0;
        std::uint64_t localDraws = 0;
        std::uint64_t ordinal = solution.reachable.firstOrdinal(chunkPage[chunk]);
        solution.reachable.forEachInPages(
            chunkPage[chunk], chunkPage[chunk + 1], [&](std::uint64_t index) {
          const std::uint64_t at = ordinal++;
          // Own slot: no thread but this one writes it, so a plain read is
          // race-free; other threads read it as a child through an acquire.
          if (solution.value[at] != VALUE_UNKNOWN) return;
          decode(geometry, index, board);
          successors(geometry, board, edges);
          if (edges.count == 0) return;

          bool win = false;
          std::uint8_t winAction = NO_ACTION;
          bool allLoss = true;
          int maxChildRank = -1;
          std::uint8_t lossAction = NO_ACTION;
          bool anyUnknown = false;
          bool anyWin = false;
          std::uint8_t drawAction = NO_ACTION;
          for (int e = 0; e < edges.count; ++e) {
            const Edge& edge = edges.values[e];
            int forMover;
            int childRank;
            if (edge.terminal != NOT_TERMINAL) {
              forMover = edge.terminal;   // already mover-relative
              childRank = 0;
            } else {
              const std::uint64_t child = solution.reachable.rankOfSet(edge.next);
              // Acquire pairs with the release below: a settled value seen
              // here guarantees the matching rank is visible too. A stale
              // UNKNOWN only defers the parent to the next round.
              const std::uint8_t packed = connect4::atomicLoad(solution.value[child], std::memory_order_acquire);
              if (packed == VALUE_UNKNOWN) {
                forMover = NOT_TERMINAL;
                childRank = 0;
              } else {
                const int fromChild = unpackValue(packed);
                forMover = fromChild == DRAW ? DRAW : -fromChild;
                childRank = connect4::atomicLoad(solution.rank[child], std::memory_order_relaxed);
              }
            }
            const std::uint8_t encoded =
                static_cast<std::uint8_t>(edge.action | (edge.column << 2));
            if (forMover == WIN && childRank == round - 1) {
              win = true;
              winAction = encoded;
              break;
            }
            if (forMover != LOSS) {
              allLoss = false;
            } else if (childRank > maxChildRank) {
              maxChildRank = childRank;
              lossAction = encoded;
            }
            if (forMover == NOT_TERMINAL) anyUnknown = true;
            else if (forMover == WIN) anyWin = true;
            else if (forMover == DRAW && drawAction == NO_ACTION) drawAction = encoded;
          }
          const auto publish = [&](int outcome, std::uint8_t stateRank, std::uint8_t action) {
            solution.action[at] = action;
            std::atomic_ref<std::uint8_t>(solution.rank[at])
                .store(stateRank, std::memory_order_relaxed);
            std::atomic_ref<std::uint8_t>(solution.value[at])
                .store(packValue(outcome), std::memory_order_release);
          };
          if (win) {
            publish(WIN, static_cast<std::uint8_t>(round), winAction);
            ++localSettled;
          } else if (allLoss && maxChildRank == round - 1) {
            publish(LOSS, static_cast<std::uint8_t>(round), lossAction);
            ++localSettled;
          } else if (!anyUnknown && !anyWin && !allLoss) {
            if (drawAction == NO_ACTION) {
              throw std::runtime_error("a drawn position has no drawing action");
            }
            publish(DRAW, 0, drawAction);
            ++localDraws;
          }
        });
        settledShared.fetch_add(localSettled, std::memory_order_relaxed);
        drawShared.fetch_add(localDraws, std::memory_order_relaxed);
      });
      const std::uint64_t settled = settledShared.load(std::memory_order_relaxed);
      const std::uint64_t drawSettled = drawShared.load(std::memory_order_relaxed);
      settledTotal += settled;
      drawTotal += drawSettled;
      if (verbose) {
        std::cerr << "[chaos] round=" << round << " settled=" << settled
                  << " draws=" << drawSettled
                  << " total=" << (settledTotal + drawTotal)
                  << " seconds=" << secondsSince(start) << std::endl;
      }
      if (settled == 0) break;
      if (!checkpointPath.empty()) {
        progress.round = round;
        progress.settledTotal = settledTotal;
        progress.drawTotal = drawTotal;
        writeRoundCheckpoint(checkpointPath, header, progress,
                             solution.value, solution.rank, solution.action);
      }
      ++round;
      if (round > 250) throw std::runtime_error("rank iteration did not converge");
    }
  }
  solution.maximumRank = round - 1;

  // Phase 4: everything still unresolved sits on a cycle and is a draw. Mark
  // them all first, then choose their drawing actions against final values;
  // the draws settled during the sweeps already carry final-value actions.
  {
    std::uint64_t cycleDraws = 0;
    for (std::uint64_t at = 0; at < n; ++at) {
      if (solution.value[at] == VALUE_UNKNOWN) {
        solution.value[at] = packValue(DRAW);
        solution.rank[at] = 0;
        solution.action[at] = NO_ACTION;
        ++cycleDraws;
      }
    }
    if (cycleDraws != 0) {
      // Values are final here, so the threads only race on their own action
      // slots and everything they read is settled.
      parallelChunks([&](std::size_t chunk) {
        EdgeList edges;
        Board board;
        std::uint64_t ordinal = solution.reachable.firstOrdinal(chunkPage[chunk]);
        solution.reachable.forEachInPages(
            chunkPage[chunk], chunkPage[chunk + 1], [&](std::uint64_t index) {
          const std::uint64_t at = ordinal++;
          if (solution.value[at] != packValue(DRAW) || solution.action[at] != NO_ACTION) {
            return;
          }
          decode(geometry, index, board);
          successors(geometry, board, edges);
          for (int e = 0; e < edges.count; ++e) {
            const Edge& edge = edges.values[e];
            const bool draws = edge.terminal == DRAW
                || (edge.terminal == NOT_TERMINAL
                    && solution.value[solution.reachable.rankOfSet(edge.next)] == packValue(DRAW));
            if (draws) {
              solution.action[at] =
                  static_cast<std::uint8_t>(edge.action | (edge.column << 2));
              break;
            }
          }
          if (solution.action[at] == NO_ACTION && edges.count != 0) {
            throw std::runtime_error("a drawn position has no drawing action");
          }
        });
      });
    }
  }
  for (std::uint64_t at = 0; at < n; ++at) {
    const std::uint8_t packed = solution.value[at];
    if (packed == packValue(WIN)) ++solution.wins;
    else if (packed == packValue(LOSS)) ++solution.losses;
    else ++solution.draws;
  }

  solution.rootOrdinal = solution.reachable.rankOfSet(canonicalIndex(geometry, root));
  solution.rootValue = unpackValue(solution.value[solution.rootOrdinal]);
  if (verbose) std::cerr << "[chaos] solved seconds=" << secondsSince(start) << std::endl;
  return solution;
}

// ---------------------------------------------------------------------------
// Certificates
// ---------------------------------------------------------------------------

struct PolicyRecord {
  std::uint64_t mover;
  std::uint64_t opponent;
  std::uint8_t rows;
  std::uint8_t columns;
  std::uint8_t action;
  std::uint8_t column;
  std::int8_t value;

  bool operator<(const PolicyRecord& other) const {
    if (rows != other.rows) return rows < other.rows;
    if (columns != other.columns) return columns < other.columns;
    if (mover != other.mover) return mover < other.mover;
    return opponent < other.opponent;
  }
};

void packBoard(const Board& board, std::uint64_t& mover, std::uint64_t& opponent) {
  const int stride = board.rows + 1;
  mover = 0;
  opponent = 0;
  for (int column = 0; column < board.columns; ++column) {
    for (int row = 0; row < board.rows; ++row) {
      const std::uint8_t cell = board.cells[row][column];
      if (cell == 0) continue;
      const std::uint64_t bit = std::uint64_t{1} << (column * stride + row);
      if (cell == 1) mover |= bit;
      else opponent |= bit;
    }
  }
}

struct ClosureStats {
  std::uint64_t states = 0;
  std::uint64_t aiStates = 0;
  std::uint64_t opponentStates = 0;
  std::uint64_t terminalAiWins = 0;
  std::uint64_t terminalAiLosses = 0;
  std::uint64_t terminalDraws = 0;
  std::uint64_t rankProgressChecked = 0;
  std::uint64_t drawSafetyChecked = 0;
  int rootValue = 0;
};

// Walks the closure a starting role reaches: the AI's one action at each of its
// own turns, every legal opponent reply. Verifies finite progress for wins and
// region safety for draws along the way, and emits a record per AI position.
ClosureStats closure(const Geometry& geometry, const Solution& solution, int role,
                     std::vector<PolicyRecord>& records) {
  ClosureStats stats;
  const std::uint64_t n = solution.states;
  const int moverValue = solution.rootValue;
  stats.rootValue = role == 1 ? moverValue : -moverValue;

  // Visit key: ordinal * 2 + aiTurn. A position can be reached with either side
  // to move after an odd chain of transformations. One bit per key.
  std::vector<std::uint64_t> visited((n * 2 + 63) / 64, 0);
  const auto testVisited = [&visited](std::uint64_t key) {
    return ((visited[key >> 6] >> (key & 63)) & 1) != 0;
  };
  const auto setVisited = [&visited](std::uint64_t key) {
    visited[key >> 6] |= std::uint64_t{1} << (key & 63);
  };
  std::vector<std::uint64_t> stack;
  const bool rootAi = role == 1;
  setVisited(solution.rootOrdinal * 2 + (rootAi ? 1 : 0));
  stack.push_back(solution.rootOrdinal * 2 + (rootAi ? 1 : 0));

  EdgeList edges;
  Board board;
  while (!stack.empty()) {
    const std::uint64_t key = stack.back();
    stack.pop_back();
    const std::uint64_t ordinal = key >> 1;
    const bool aiTurn = (key & 1) != 0;
    ++stats.states;

    decode(geometry, solution.reachable.select(ordinal), board);
    successors(geometry, board, edges);
    if (edges.count == 0) {
      ++stats.terminalDraws;
      continue;
    }

    auto follow = [&](const Edge& edge) {
      if (edge.terminal != NOT_TERMINAL) {
        if (edge.terminal == DRAW) ++stats.terminalDraws;
        else if ((edge.terminal == WIN) == aiTurn) ++stats.terminalAiWins;
        else ++stats.terminalAiLosses;
        return;
      }
      const std::uint64_t childKey = solution.reachable.rankOfSet(edge.next) * 2 + (aiTurn ? 0 : 1);
      if (testVisited(childKey)) return;
      setVisited(childKey);
      stack.push_back(childKey);
    };

    if (!aiTurn) {
      ++stats.opponentStates;
      for (int e = 0; e < edges.count; ++e) follow(edges.values[e]);
      continue;
    }

    ++stats.aiStates;
    const std::uint8_t packed = solution.value[ordinal];
    std::uint8_t action = solution.action[ordinal];
    // Drawn positions: prefer a drawing action into an already-visited state.
    // The visited bits let each position through once, so nothing needs to
    // remember the choice.
    if (packed == packValue(DRAW)) {
      int preferred = -1;
      int fallback = -1;
      for (int e = 0; e < edges.count; ++e) {
        const Edge& edge = edges.values[e];
        const bool safe = edge.terminal == DRAW
            || (edge.terminal == NOT_TERMINAL
                && solution.value[solution.reachable.rankOfSet(edge.next)] == packValue(DRAW));
        if (!safe) continue;
        if (fallback < 0) fallback = e;
        const bool known = edge.terminal == DRAW
            || testVisited(solution.reachable.rankOfSet(edge.next) * 2);
        if (known) {
          preferred = e;
          break;
        }
      }
      const int selected = preferred >= 0 ? preferred : fallback;
      if (selected >= 0) {
        action = static_cast<std::uint8_t>(
            edges.values[selected].action | (edges.values[selected].column << 2));
      }
    }
    if (action == NO_ACTION) throw std::runtime_error("closure reached an unsolved AI state");

    std::uint64_t mover = 0;
    std::uint64_t opponent = 0;
    packBoard(board, mover, opponent);
    records.push_back({mover, opponent,
                       static_cast<std::uint8_t>(board.rows), static_cast<std::uint8_t>(board.columns),
                       static_cast<std::uint8_t>(action & 3), static_cast<std::uint8_t>(action >> 2),
                       static_cast<std::int8_t>(unpackValue(packed))});

    bool matched = false;
    for (int e = 0; e < edges.count; ++e) {
      const Edge& edge = edges.values[e];
      if (edge.action != (action & 3) || ((action & 3) == ACTION_DROP && edge.column != (action >> 2))) {
        continue;
      }
      if (packed == packValue(WIN)) {
        // Finite progress: win outright, or hand over a lost position of
        // strictly smaller rank.
        if (edge.terminal != WIN) {
          if (edge.terminal != NOT_TERMINAL) throw std::runtime_error("winning action is not a win");
          const std::uint64_t c = solution.reachable.rankOfSet(edge.next);
          if (solution.value[c] != packValue(LOSS) || solution.rank[c] >= solution.rank[ordinal]) {
            throw std::runtime_error("winning action does not reduce the proof rank");
          }
        }
        ++stats.rankProgressChecked;
      } else if (packed == packValue(DRAW)) {
        const bool safe = edge.terminal == DRAW
            || (edge.terminal == NOT_TERMINAL
                && solution.value[solution.reachable.rankOfSet(edge.next)] == packValue(DRAW));
        if (!safe) throw std::runtime_error("drawing action leaves the drawn region");
        ++stats.drawSafetyChecked;
      }
      follow(edge);
      matched = true;
      break;
    }
    if (!matched) throw std::runtime_error("stored action is not legal in its own position");
  }
  return stats;
}

void writePolicy(const std::string& path, const Geometry& geometry, int rows, int columns, int role,
                 const ClosureStats& stats, std::vector<PolicyRecord>& records) {
  std::sort(records.begin(), records.end());
  for (std::size_t index = 1; index < records.size(); ++index) {
    if (!(records[index - 1] < records[index])) throw std::runtime_error("duplicate policy record");
  }
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("could not open the policy output");
  auto put = [&output](std::uint8_t value) { output.put(static_cast<char>(value)); };
  auto put32 = [&put](std::uint32_t value) { for (int s = 0; s < 4; ++s) put((value >> (s * 8)) & 0xff); };
  auto put64 = [&put](std::uint64_t value) { for (int s = 0; s < 8; ++s) put((value >> (s * 8)) & 0xff); };
  const char magic[8] = {'C', '4', 'C', 'F', 'U', 'L', '1', '\0'};
  output.write(magic, 8);
  put(1);
  put(static_cast<std::uint8_t>(rows));
  put(static_cast<std::uint8_t>(columns));
  put(static_cast<std::uint8_t>(geometry.connect));
  put(static_cast<std::uint8_t>(role));
  put(static_cast<std::uint8_t>(static_cast<std::int8_t>(stats.rootValue)));
  put(24);
  put(0);
  put32(static_cast<std::uint32_t>(records.size()));
  put32(static_cast<std::uint32_t>(stats.states));
  for (const PolicyRecord& record : records) {
    put64(record.mover);
    put64(record.opponent);
    put(record.rows);
    put(record.columns);
    put(record.action);
    put(record.column);
    put(static_cast<std::uint8_t>(record.value));
    put(0);
    put(0);
    put(0);
  }
  // The last block is written by the flush on close, so a full disk shows up
  // only there; the certificate is not reported written before it is.
  output.close();
  if (output.fail()) throw std::runtime_error("could not write the complete policy");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int rows = 4;
    int columns = 4;
    int connect = 4;
    bool verbose = false;
    std::string policyPrefix;
    std::string checkpointPath;
    // Leave the files to the caller: a resume test, or a generator that has
    // not yet accepted the certificates.
    bool keepCheckpoint = false;
    int threadCount = 1;
    std::uint64_t maxStates = 0;
    for (int index = 1; index < argc; ++index) {
      const std::string name = argv[index];
      auto next = [&]() -> std::string {
        if (index + 1 >= argc) throw std::runtime_error(name + " requires a value");
        return argv[++index];
      };
      if (name == "--rows") rows = parseNumber<int>(name, next());
      else if (name == "--columns") columns = parseNumber<int>(name, next());
      else if (name == "--connect") connect = parseNumber<int>(name, next());
      else if (name == "--verbose") verbose = true;
      else if (name == "--emit-policy") policyPrefix = next();
      else if (name == "--checkpoint") checkpointPath = next();
      else if (name == "--keep-checkpoint") keepCheckpoint = true;
      else if (name == "--threads") threadCount = parseNumber<int>(name, next());
      else if (name == "--max-states") maxStates = parseNumber<std::uint64_t>(name, next());
      else throw std::runtime_error("unknown argument: " + name);
    }

    const Geometry geometry = makeGeometry(rows, columns, connect);
    Board root;
    root.clear(rows, columns);
    const auto start = std::chrono::steady_clock::now();
    const Solution solution = solve(geometry, root, verbose, checkpointPath, threadCount, maxStates);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();

    std::cout << "{\"format\":\"connect4-chaos-exact-solution-v1\""
              << ",\"rows\":" << rows << ",\"columns\":" << columns << ",\"connect\":" << connect
              << ",\"indexSpace\":" << geometry.total
              << ",\"states\":" << solution.states
              << ",\"wins\":" << solution.wins << ",\"draws\":" << solution.draws
              << ",\"losses\":" << solution.losses
              << ",\"maximumRank\":" << solution.maximumRank
              << ",\"rootValue\":" << solution.rootValue
              << ",\"elapsedMs\":" << elapsed << "}\n";

    if (!policyPrefix.empty()) {
      for (const int role : {1, 2}) {
        std::vector<PolicyRecord> records;
        const ClosureStats stats = closure(geometry, solution, role, records);
        writePolicy(policyPrefix + "-role" + std::to_string(role) + ".bin",
                    geometry, rows, columns, role, stats, records);
        std::cout << "{\"format\":\"connect4-chaos-closure-v1\""
                  << ",\"rows\":" << rows << ",\"columns\":" << columns << ",\"connect\":" << connect
                  << ",\"role\":" << role << ",\"rootValue\":" << stats.rootValue
                  << ",\"closureStates\":" << stats.states
                  << ",\"aiStates\":" << stats.aiStates
                  << ",\"opponentStates\":" << stats.opponentStates
                  << ",\"terminalAiWins\":" << stats.terminalAiWins
                  << ",\"terminalAiLosses\":" << stats.terminalAiLosses
                  << ",\"terminalDraws\":" << stats.terminalDraws
                  << ",\"rankProgressChecked\":" << stats.rankProgressChecked
                  << ",\"drawSafetyChecked\":" << stats.drawSafetyChecked << "}\n";
      }
    }
    if (!checkpointPath.empty() && !keepCheckpoint) {
      std::remove((checkpointPath + ".bitset").c_str());
      std::remove((checkpointPath + ".bitset.tmp").c_str());
      std::remove((checkpointPath + ".round").c_str());
      std::remove((checkpointPath + ".round.tmp").c_str());
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

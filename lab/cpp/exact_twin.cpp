// The algorithm of search/exact.blood and search/grid.blood (its general form, not the standard board's) written line for
// line in C++. It looks at the same positions, so its time against Blood's is what the two languages make of one program.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using u64 = std::uint64_t;
using i64 = std::int64_t;
using Clock = std::chrono::steady_clock;

static long long ns(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count();
}
static inline u64 popcount(u64 x) { return static_cast<u64>(__builtin_popcountll(x)); }
static inline u64 zeros(u64 x) { return static_cast<u64>(__builtin_ctzll(x)); }

struct Stones { u64 own = 0, all = 0; };

struct Grid {
  u64 cols, stride, connect, bottoms = 0, cells = 0, ranked[8] = {}, lefts[3] = {}, ways[3] = {}, middle = 0;

  static u64 rank(u64 col, u64 cols) { return 2 * col + 1 < cols ? 9 + 2 * col - cols : 6 + cols - 2 * col; }

  Grid(u64 rows, u64 columns, u64 line) : cols(columns), stride(rows + 1), connect(line) {
    const u64 column = (u64{1} << rows) - 1;
    for (u64 col = 0; col < cols; ++col) {
      bottoms |= u64{1} << (col * stride);
      ranked[rank(col, cols)] = column << (col * stride);
    }
    const u64 whole = (u64{1} << stride) - 1;
    for (u64 i = 0; i < cols / 2; ++i) {
      lefts[i] = whole << (i * stride);
      ways[i] = (cols - 1 - 2 * i) * stride;
    }
    middle = cols % 2 == 1 ? whole << (cols / 2 * stride) : 0;
    cells = bottoms * column;
  }

  inline u64 landing(u64 all) const { return (all + bottoms) & cells; }

  __attribute__((always_inline)) static inline u64 foursBy(u64 pieces, u64 stride) {
    const u64 below = pieces << 1;
    u64 found = below & (pieces & below) << 2;
    for (const u64 step : {stride - 1, stride, stride + 1}) {
      const u64 after = pieces >> step;
      const u64 pair = pieces & after;
      found |= (pair >> step & (pieces >> (3 * step) | pieces << step)) | (pair << (2 * step) & (after | pieces << (3 * step)));
    }
    return found;
  }

  __attribute__((always_inline)) inline u64 fours(u64 pieces) const {
    u64 found;
    switch (stride) {
      case 5: found = foursBy(pieces, 5); break;
      case 6: found = foursBy(pieces, 6); break;
      case 7: found = foursBy(pieces, 7); break;
      case 8: found = foursBy(pieces, 8); break;
      default: found = foursBy(pieces, stride);
    }
    return found & cells;
  }

  static inline u64 safe(u64 landing, u64 threats) {
    const u64 forced = landing & threats;
    if ((forced & (forced - 1)) != 0) return 0;
    return (forced == 0 ? landing : forced) & ~(threats >> 1);
  }

  inline u64 mirrored(u64 word) const {
    u64 result = word & middle;
    for (int i = 0; i < 3; ++i) result |= (word & lefts[i]) << ways[i] | (word >> ways[i] & lefts[i]);
    return result;
  }

  static inline u64 place(u64 key, u64 size) { return (key ^ key >> 23 ^ key >> 41) & (size - 1); }

  u64 first(u64 some) const {
    u64 rank = 7;
    while ((some & ranked[rank]) == 0) --rank;
    return zeros(some & ranked[rank]) / stride;
  }
};

constexpr i64 NO_DROP = std::numeric_limits<i64>::min();

struct Tries {
  i64 most = NO_DROP;
  i64 weights[8] = {NO_DROP, NO_DROP, NO_DROP, NO_DROP, NO_DROP, NO_DROP, NO_DROP, NO_DROP};
  u64 lines[8] = {};
  inline void add(i64 weight, u64 line) {
    const u64 rank = static_cast<u64>(weight & 7);
    weights[rank] = weight;
    lines[rank] = line;
    most = std::max(most, weight);
  }
  inline u64 first() const { return static_cast<u64>(most & 7); }
  inline void next() {
    weights[first()] = NO_DROP;
    const i64* w = weights;
    const i64 left = std::max(w[1], std::max(w[2], w[3]));
    most = std::max(left, std::max(std::max(w[4], w[5]), std::max(w[6], w[7])));
  }
};

constexpr u64 NOTHING_KNOWN = 0b1000;

struct Exact {
  const Grid grid;
  u64 limit;
  i64 weights[2][64] = {};
  std::vector<u64> table;
  u64 nodes = 0, hits = 0, reports = 0;
  long long made = 0;   // nanoseconds for the empty table

  Exact(const Grid& g, u64 most) : grid(g), limit(most) {
    for (u64 col = 0; col < grid.cols; ++col) {
      const i64 points = 8 * i64(grid.cols) - 4 * std::abs(2 * i64(col) - (i64(grid.cols) - 1));
      for (u64 row = 0; row + 1 < grid.stride; ++row) {
        weights[0][col * grid.stride + row] = weights[1][col * grid.stride + row] = 8 * points + i64(Grid::rank(col, grid.cols));
      }
    }
  }

  inline void visit() {
    ++nodes;
    if (nodes > limit) throw std::runtime_error("limit");
    if (nodes % 65536 == 0) ++reports;
  }

  __attribute__((always_inline)) inline Tries tries(u64 own, u64 all, u64 safe) const {
    Tries tries;
    for (u64 left = safe; left != 0;) {
      const u64 cell = left & (0 - left);
      left ^= cell;
      const u64 lines = grid.fours(own | cell);
      const u64 open = grid.landing(all | cell);
      tries.add(weights[popcount(all) & 1][zeros(cell)] + 1024 * i64(popcount(lines & open)), lines);
    }
    return tries;
  }

  __attribute__((always_inline)) inline int search(u64 own, u64 all, u64 threats, int least) {
    visit();
    const u64 landing = grid.landing(all);
    if (landing == 0) return 0;
    const u64 safe = Grid::safe(landing, threats);
    if (safe == 0) return -1;
    if (popcount(grid.cells ^ all) <= 2) return 0;
    return expand(own, all, safe, least);
  }

  int expand(u64 own, u64 all, u64 safe, int least) {
    const u64 word = own + all;
    const u64 key = std::min(word, grid.mirrored(word));
    const u64 at = Grid::place(key, table.size());
    const u64 entry = table[at];
    if (entry >> 4 == key) {
      ++hits;
      const int most = int(entry >> 2 & 3) - 1;
      const int sure = int(entry & 3) - 1;
      if (sure > least) return sure;
      if (most <= least) return most;
    }
    Tries left = tries(own, all, safe);
    u64 tried = 0;
    while (tried != safe) {
      const u64 rank = left.first();
      const u64 cell = safe & grid.ranked[rank];
      const int score = -search(own ^ all, all | cell, left.lines[rank], -1 - least);
      if (score > least) {
        learn(popcount(all) & 1, tried, cell);
        table[at] = (known(at, key) & ~u64{3}) | u64(score + 1);
        return score;
      }
      tried |= cell;
      left.next();
    }
    table[at] = (known(at, key) & ~u64{12}) | u64(least + 1) << 2;
    return least;
  }

  inline void learn(u64 side, u64 tried, u64 cell) {
    for (u64 left = tried; left != 0; left &= left - 1) {
      weights[side][zeros(left)] -= 8;
      weights[side][zeros(cell)] += 8;
    }
  }

  inline u64 known(u64 at, u64 key) const {
    const u64 entry = table[at];
    return entry >> 4 == key ? entry : (key << 4 | NOTHING_KNOWN);
  }

  int solve(u64 own, u64 all, u64 threats, bool drawn) {
    if (!drawn) {
      const int score = search(own, all, threats, 0);
      if (score != 0) return score;
    }
    return search(own, all, threats, -1);
  }

  std::pair<int, int> run(Stones stones, u64 bits) {
    const u64 landing = grid.landing(stones.all);
    const u64 wins = landing & grid.fours(stones.own);
    if (wins != 0) return {int(grid.first(wins)), 1};
    const u64 safe = Grid::safe(landing, grid.fours(stones.own ^ stones.all));
    if (safe == 0) return {int(grid.first(landing)), -1};
    const auto start = Clock::now();
    table.assign(u64{1} << bits, 0);
    made = ns(start, Clock::now());
    Tries left = tries(stones.own, stones.all, safe);
    std::pair<int, int> best{-1, -2};
    while (left.first() != 0 && best.second < 1) {
      const u64 rank = left.first();
      const u64 cell = safe & grid.ranked[rank];
      const int theirs = solve(stones.own ^ stones.all, stones.all | cell, left.lines[rank], best.second == 0);
      if (-theirs > best.second) best = {int(grid.first(cell)), -theirs};
      left.next();
    }
    return best;
  }
};

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  std::ifstream file(argv[1]);
  const u64 bits = std::stoull(argv[2]), limit = argc > 3 ? std::stoull(argv[3]) : std::numeric_limits<u64>::max();
  u64 rows, columns, connect;
  std::string moves;
  while (file >> rows >> columns >> connect >> moves) {
    const Grid grid(rows, columns, connect);
    Stones stones;
    for (const char token : moves) {
      if (token == '-') continue;
      const u64 column = ((u64{1} << grid.stride) - 1) << ((token - '1') * grid.stride);
      const u64 cell = grid.landing(stones.all) & column;
      stones = {stones.own ^ stones.all, stones.all | cell};
    }
    const auto start = Clock::now();
    Exact solver(grid, limit);
    std::pair<int, int> best{-1, 0};
    try {
      best = solver.run(stones, bits);
    } catch (const std::runtime_error&) {}
    const auto [column, value] = best;
    const auto end = Clock::now();
    std::cout << rows << 'x' << columns << ' ' << column << ' ' << value << ' ' << solver.nodes << ' ' << solver.hits << ' '
              << ns(start, end) << ' ' << solver.made << '\n';
  }
}

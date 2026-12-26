// Turning a board: native/chaos-layers.hpp as the layer solvers call it, and the way of search/board.blood written in C++.
// Every position is flipped and turned both ways; "lines" also asks for both players' lines, as the solvers do after it.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "../../native/chaos-layers.hpp"

using u64 = std::uint64_t;
using Clock = std::chrono::steady_clock;

struct Mixer {
  u64 state;
  u64 next() {
    state += 0x9e3779b97f4a7c15u;
    u64 z = state;
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u;
    z = (z ^ z >> 27) * 0x94d049bb133111ebu;
    return z ^ z >> 31;
  }
};

static inline u64 rotl(u64 x, int by) { return x << by | x >> (64 - by); }
static inline void add(u64& sum, u64 mover, u64 opponent) { sum = sum * 0x9e3779b97f4a7c15u + (mover ^ rotl(opponent, 32)); }

struct Position { u64 mover, opponent; int heights[8]; };

// search/board.blood: the tables of one way round of the board, and the two turns.
struct Shape {
  u64 rows, cols, stride, last, bottoms = 0;
  std::vector<u64> turned[2];
  Shape(u64 r, u64 c) : rows(r), cols(c), stride(r + 1), last((c - 1) * (r + 1)) {
    for (u64 col = 0; col < cols; ++col) bottoms |= u64{1} << (col * stride);
    for (u64 back = 0; back < 2; ++back) {
      for (u64 pattern = 0; pattern < u64{1} << rows; ++pattern) {
        u64 reached = 0;
        for (u64 row = 0; row < rows; ++row) {
          const u64 column = back == 0 ? row : rows - 1 - row;
          if (pattern >> row & 1) reached |= ((u64{1} << cols) - 1) << (column * (cols + 1));
        }
        turned[back].push_back(reached);
      }
    }
  }
};

struct Tables {
  Shape one, other;
  std::vector<u64> flipped;
  Tables(u64 rows, u64 cols) : one(rows, cols), other(cols, rows) {
    for (u64 column = 0; column < 2048; ++column) {
      u64 result = 0;
      if (column >= 2) {
        const int height = 63 - __builtin_clzll(column);
        for (int bit = 0; bit < height; ++bit) if (column >> bit & 1) result |= u64{1} << (height - 1 - bit);
      }
      flipped.push_back(result);
    }
  }
  inline void flip(u64 red, u64 yellow, u64& nextRed, u64& nextYellow) const {
    const u64 tops = (red | yellow) + one.bottoms;
    red |= tops;
    yellow |= tops;
    nextRed = nextYellow = 0;
    const u64 column = (u64{1} << one.stride) - 1;
    for (u64 col = 0, at = 0; col < one.cols; ++col, at += one.stride) {
      nextRed |= flipped[red >> at & column] << at;
      nextYellow |= flipped[yellow >> at & column] << at;
    }
  }
  inline void rotate(u64 red, u64 yellow, u64 back, u64& nextRed, u64& nextYellow) const {
    u64 tops = other.bottoms;
    nextRed = nextYellow = 0;
    const u64 column = (u64{1} << one.rows) - 1;
    u64 at = back == 0 ? one.last : 0;
    for (u64 col = 0; col < one.cols; ++col) {
      const u64 a = one.turned[back][red >> at & column];
      const u64 b = one.turned[back][yellow >> at & column];
      nextRed |= tops & a;
      nextYellow |= tops & b;
      tops += tops & (a | b);
      at = back == 0 ? at - one.stride : at + one.stride;
    }
  }
};

static inline bool hasFour(u64 pieces, u64 stride) {
  u64 found = 0;
  for (const u64 step : {u64{1}, stride - 1, stride, stride + 1}) {
    const u64 pairs = pieces & pieces >> step;
    found |= pairs & pairs >> (2 * step);
  }
  return found != 0;
}

int main(int argc, char** argv) {
  const int rows = std::stoi(argv[1]), cols = std::stoi(argv[2]), rounds = argc > 3 ? std::stoi(argv[3]) : 500;
  constexpr int COUNT = 8192;
  std::vector<Position> positions(COUNT);
  Mixer random{20261226};
  for (Position& p : positions) {
    p.mover = p.opponent = 0;
    for (int col = 0; col < cols; ++col) {
      const int height = static_cast<int>(random.next() % static_cast<u64>(rows + 1));
      const u64 column = (u64{1} << height) - 1, colours = random.next() & column;
      p.heights[col] = height;
      p.mover |= colours << (col * (rows + 1));
      p.opponent |= (column ^ colours) << (col * (rows + 1));
    }
  }
  const Tables tables(static_cast<u64>(rows), static_cast<u64>(cols));
  for (const bool lines : {false, true}) {
    for (const bool twin : {false, true}) {
      u64 sum = 0, found = 0;
      const auto start = Clock::now();
      for (int round = 0; round < rounds; ++round) {
        for (const Position& p : positions) {
          if (twin) {
            for (int turn = 0; turn < 3; ++turn) {
              u64 a, b;
              if (turn == 0) tables.flip(p.mover, p.opponent, a, b);
              else tables.rotate(p.mover, p.opponent, static_cast<u64>(turn - 1), a, b);
              add(sum, a, b);
              if (lines) {
                const u64 stride = static_cast<u64>(turn == 0 ? rows : cols) + 1;
                found += hasFour(a, stride) + 2 * hasFour(b, stride);
              }
            }
          } else {
            connect4::forEachTransform({p.mover, p.opponent}, p.heights, rows, cols,
                                       [&](const connect4::Masks& next, const int*, bool rotated) {
              add(sum, next.mover, next.opponent);
              if (lines) {
                const int height = rotated ? cols : rows;
                found += connect4::maskHasLine(next.mover, height, 4) + 2 * connect4::maskHasLine(next.opponent, height, 4);
              }
            });
          }
        }
      }
      const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
      std::cout << rows << 'x' << cols << (twin ? " twin-of-blood " : " chaos-layers ") << (lines ? "turns+lines " : "turns ")
                << ns / (double(rounds) * COUNT) << " ns a position (three turns), sum " << std::hex << sum << std::dec << " lines " << found << '\n';
    }
  }
}

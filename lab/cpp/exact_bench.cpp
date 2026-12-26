// The exact classic solver of native/, as the policy generator uses it, timed on positions from a file.
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include "../../native/classic-exact.hpp"

using namespace connect4::classic;
using Clock = std::chrono::steady_clock;

static long long ns(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count();
}

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  std::ifstream file(argv[1]);
  const int bits = std::stoi(argv[2]);
  int rows, columns, connect;
  std::string moves;
  while (file >> rows >> columns >> connect >> moves) {
    const Geometry geometry(rows, columns, connect);
    Position position;
    for (const char token : moves) {
      if (token != '-') position = play(position, moveForColumn(geometry, position.mask, token - '1'));
    }
    const auto start = Clock::now();
    ExactSolver solver(geometry, bits, 0);
    const auto made = Clock::now();
    const auto [column, value] = solver.root(position);
    const auto end = Clock::now();
    std::cout << rows << 'x' << columns << ' ' << column << ' ' << value << ' ' << solver.nodes << ' '
              << solver.table().hits << ' ' << ns(start, end) << ' ' << ns(start, made) << '\n';
  }
}

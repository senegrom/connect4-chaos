// Where the pair-scheduled solver's time goes, by its own functions on random slots of one block.
#include <chrono>
#include <random>
#define main paired_main
#include "../../native/perfect-chaos-paired.cpp"
#undef main

int main(int argc, char** argv) {
  const int rows = std::stoi(argv[1]), columns = std::stoi(argv[2]), pieces = std::stoi(argv[3]), pair = std::stoi(argv[4]);
  (void)argc;
  const PairGeometry geometry = makePairGeometry(rows, columns, 4);
  const std::uint64_t slots = geometry.pairSlots(pieces, pair);
  std::mt19937_64 random(1);
  constexpr int COUNT = 1 << 14;
  std::vector<std::uint64_t> picked(COUNT);
  for (auto& slot : picked) slot = random() % slots;
  struct Decoded { Masks masks; int heights[MAX_SIDE]; int mover; int block; };
  std::vector<Decoded> decoded(COUNT);
  std::uint64_t sum = 0;
  const auto timed = [&](const char* name, auto&& body) {
    const auto start = std::chrono::steady_clock::now();
    for (int round = 0; round < 60; ++round) for (int i = 0; i < COUNT; ++i) body(i);
    std::cout << "  " << name << ": " << std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / (60.0 * COUNT) << " ns a state\n";
  };
  std::cout << rows << 'x' << columns << " block " << pieces << '-' << pair << ", " << slots << " slots\n";
  timed("decode the slot", [&](int i) {
    Decoded& d = decoded[static_cast<std::size_t>(i)];
    d.block = decodePairSlot(geometry, pieces, pair, picked[static_cast<std::size_t>(i)], d.masks, d.heights, d.mover);
    sum += d.masks.mover;
  });
  PairEdgeList edges;
  timed("all its moves", [&](int i) {
    const Decoded& d = decoded[static_cast<std::size_t>(i)];
    pairSuccessors(geometry, d.block, d.masks, d.heights, pieces, d.mover, edges);
    sum += static_cast<std::uint64_t>(edges.count) + edges.values[0].slot;
  });
  timed("  of it the three turns", [&](int i) {
    const Decoded& d = decoded[static_cast<std::size_t>(i)];
    const BlockShape& block = geometry.blocks[d.block];
    connect4::forEachTransform(d.masks, d.heights, block.rows, block.columns, [&](const Masks& next, const int*, bool) { sum += next.mover ^ next.opponent; });
  });
  timed("  the turns with their lines", [&](int i) {
    const Decoded& d = decoded[static_cast<std::size_t>(i)];
    const BlockShape& block = geometry.blocks[d.block];
    connect4::forEachTransform(d.masks, d.heights, block.rows, block.columns, [&](const Masks& next, const int*, bool rotated) {
      const int height = rotated ? block.columns : block.rows;
      sum += maskHasLine(next.mover, height, 4) + 2 * maskHasLine(next.opponent, height, 4);
    });
  });
  timed("  one slot of a board", [&](int i) {
    const Decoded& d = decoded[static_cast<std::size_t>(i)];
    sum += canonicalPairSlot(geometry, d.block, d.masks, d.heights, pieces, pair);
  });
  std::cout << "  (" << sum << ")\n";
}

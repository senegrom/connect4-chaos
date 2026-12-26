// The same work with the solvers' own means: atomic_ref on a vector, std::thread, and the files of checkpoint-io.hpp.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "../../native/atomic-load.hpp"
#include "../../native/checkpoint-io.hpp"

using u64 = std::uint64_t;

static inline u64 stirred(u64 x) {
  const u64 a = ((x + 0x9e3779b97f4a7c15u) ^ x >> 30) * 0xbf58476d1ce4e5b9u;
  const u64 b = (a ^ a >> 27) * 0x94d049bb133111ebu;
  return b ^ b >> 31;
}

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  const std::string what = argv[1];
  const auto now = [] { return std::chrono::steady_clock::now(); };
  if (what == "atomics") {
    const u64 megabytes = std::stoull(argv[2]), ops = std::stoull(argv[3]);
    const int workers = std::stoi(argv[4]);
    auto start = now();
    std::vector<u64> words(megabytes << 17);
    const double made = connect4::secondsSince(start);
    std::atomic<u64> added{0}, found{0};
    start = now();
    connect4::runThreads(workers, [&](int worker, const std::atomic<bool>&) {
      const u64 slots = words.size() * 64;
      u64 mine = 0;
      for (u64 i = 0; i < ops; ++i) {
        const u64 slot = stirred(static_cast<u64>(worker) << 40 | i) % slots, bit = u64{1} << (slot & 63);
        if ((std::atomic_ref<u64>(words[slot >> 6]).fetch_or(bit, std::memory_order_relaxed) & bit) == 0) ++mine;
      }
      added += mine;
    });
    const double set = connect4::secondsSince(start);
    start = now();
    connect4::runThreads(workers, [&](int worker, const std::atomic<bool>&) {
      const u64 step = words.size() / static_cast<u64>(workers), from = step * static_cast<u64>(worker);
      u64 mine = 0;
      for (u64 i = from; i < (worker + 1 == workers ? words.size() : from + step); ++i) {
        mine += static_cast<u64>(__builtin_popcountll(connect4::atomicLoad(words[i], std::memory_order_relaxed)));
      }
      found += mine;
    });
    std::cout << "c++: " << megabytes << " MB shared by " << workers << " threads: made in " << made << " s, " << ops * static_cast<u64>(workers)
              << " fetch_or in " << set << " s, " << added << " new, " << found << " counted in " << connect4::secondsSince(start) << " s";
    start = now();
    connect4::Crc32 crc;
    const std::size_t bytes = std::min<std::size_t>(words.size() * 8, std::size_t{2} << 30);
    for (std::size_t at = 0; at + (64u << 20) <= bytes; at += 64u << 20) crc.update(reinterpret_cast<const char*>(words.data()) + at, 64u << 20);
    std::cout << ", up to 2 GB of its bytes with their crc " << crc.value() << " in " << connect4::secondsSince(start) << " s\n";
    return 0;
  }
  const std::string path = argv[2], temporary = path + ".tmp";
  const u64 pieces = std::stoull(argv[3]) / 64;
  std::vector<unsigned char> piece(std::size_t{64} << 20);
  for (std::size_t i = 0; i < piece.size(); ++i) piece[i] = static_cast<unsigned char>(i * 31 >> 3);
  auto start = now();
  connect4::Crc32 crc, back;
  std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
  for (u64 i = 0; i < pieces; ++i) {
    piece[i] = 7;
    crc.update(piece.data(), piece.size());
    if (!connect4::writeAll(out, piece.data(), piece.size())) return 1;
  }
  const double wrote = connect4::secondsSince(start);
  start = now();
  connect4::publishDurably(out, temporary, path);
  const double flushed = connect4::secondsSince(start);
  start = now();
  std::ifstream in(path, std::ios::binary);
  for (u64 i = 0; i < pieces; ++i) {
    if (!connect4::readExact(in, piece.data(), piece.size())) return 1;
    back.update(piece.data(), piece.size());
  }
  std::cout << "c++: file, crc " << crc.value() << ": written in " << wrote << " s, flushed and renamed in " << flushed << " s, read back "
            << back.value() << " in " << connect4::secondsSince(start) << " s\n";
}

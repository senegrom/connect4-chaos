# A second pair: turning a board, C++ against Blood, one process alone.
set -e
if [ "$(uname -m)" = x86_64 ]; then ARCH=-march=x86-64-v3; else ARCH=-march=armv8.2-a+dotprod; fi
g++ -std=c++20 -O3 -pthread -o /tmp/turn lab/cpp/turn_bench.cpp
g++ -std=c++20 -O3 -pthread $ARCH -o /tmp/turn-new lab/cpp/turn_bench.cpp
clang++-21 -std=c++20 -O3 -pthread $ARCH -o /tmp/turn-clang lab/cpp/turn_bench.cpp
sed -i 's/"exactbench"/"exactbench", "turnbench"/' lab/ws/workspace.blood
(cd lab/ws && (blood check turnbench 2>&1 | tail -40 | cut -c1-300) && blood build turnbench.main -o /tmp/blood-turn 2>&1 | tail -30 | cut -c1-300)
for size in "6 7" "6 6" "5 7"; do
  for round in 1 2; do
    echo "- $size, round $round: g++ -O3, g++ -O3 $ARCH, clang++ -O3 $ARCH, Blood (its sum is decimal)"
    /tmp/turn $size 500; /tmp/turn-new $size 500; /tmp/turn-clang $size 500; /tmp/blood-turn $size 500
  done
done

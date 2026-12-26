# Part 3 of the task: the exact classic solver, C++ against Blood, one process alone.
set -e
python3 lab/positions.py > /tmp/positions.txt; wc -l /tmp/positions.txt
if [ "$(uname -m)" = x86_64 ]; then ARCH=-march=x86-64-v3; else ARCH=-march=armv8.2-a+dotprod; fi
CLANG=${BLOOD_CC:-clang}
g++ -std=c++20 -O3 -Wall -Wextra -o /tmp/cpp lab/cpp/exact_bench.cpp                 # as scripts/native-build.mjs builds it
g++ -std=c++20 -O3 $ARCH -o /tmp/cpp-new lab/cpp/exact_bench.cpp                     # for the processors Blood asks for
g++ -std=c++20 -O3 $ARCH -Wall -Wextra -o /tmp/twin lab/cpp/exact_twin.cpp
$CLANG++ -std=c++20 -O3 $ARCH -o /tmp/twin-clang lab/cpp/exact_twin.cpp 2>/dev/null || clang++-21 -std=c++20 -O3 $ARCH -o /tmp/twin-clang lab/cpp/exact_twin.cpp
g++ -std=c++20 -O3 -o /tmp/twin-old lab/cpp/exact_twin.cpp
(cd lab/ws && (blood check exactbench 2>&1 | tail -40 | cut -c1-300) && time blood build exactbench.main -o /tmp/blood-exact 2>&1 | tail -30 | cut -c1-300)
ls -la /tmp/blood-exact /tmp/cpp /tmp/twin
for round in 1 2; do
  /tmp/cpp /tmp/positions.txt 22 > /tmp/a-$round
  /tmp/cpp-new /tmp/positions.txt 22 > /tmp/b-$round
  /tmp/blood-exact /tmp/positions.txt 22 > /tmp/c-$round
  /tmp/blood-exact /tmp/positions.txt 23 > /tmp/d-$round
  /tmp/twin /tmp/positions.txt 22 > /tmp/e-$round
  /tmp/twin-clang /tmp/positions.txt 22 > /tmp/f-$round
  /tmp/twin-old /tmp/positions.txt 22 > /tmp/g-$round
  python3 lab/compare.py cpp=/tmp/a-$round cpp-new=/tmp/b-$round blood=/tmp/c-$round blood-same-bytes=/tmp/d-$round twin-gcc=/tmp/e-$round twin-clang=/tmp/f-$round twin-gcc-old-cpu=/tmp/g-$round
done

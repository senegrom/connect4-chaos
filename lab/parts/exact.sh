# Part 3 of the task: the exact classic solver, C++ against Blood, one process alone.
set -e
if [ "$(uname -m)" = x86_64 ]; then ARCH=-march=x86-64-v3; else ARCH=-march=armv8.2-a+dotprod; fi
CLANG=${BLOOD_CC:-clang}
g++ -std=c++20 -O3 -Wall -Wextra -o /tmp/cpp lab/cpp/exact_bench.cpp                 # as scripts/native-build.mjs builds it
g++ -std=c++20 -O3 $ARCH -o /tmp/cpp-new lab/cpp/exact_bench.cpp                     # for the processors Blood asks for
g++ -std=c++20 -O3 $ARCH -Wall -Wextra -o /tmp/twin lab/cpp/exact_twin.cpp
$CLANG++ -std=c++20 -O3 $ARCH -o /tmp/twin-clang lab/cpp/exact_twin.cpp 2>/dev/null || clang++-21 -std=c++20 -O3 $ARCH -o /tmp/twin-clang lab/cpp/exact_twin.cpp
g++ -std=c++20 -O3 -o /tmp/twin-old lab/cpp/exact_twin.cpp
(cd lab/ws && (blood check exactbench 2>&1 | tail -40 | cut -c1-300) && time blood build exactbench.main -o /tmp/blood-exact 2>&1 | tail -30 | cut -c1-300)
ls -la /tmp/blood-exact /tmp/cpp /tmp/twin
python3 lab/positions.py > /tmp/many.txt
/tmp/twin /tmp/many.txt 22 30000001 > /tmp/counts.txt
python3 lab/positions.py /tmp/many.txt /tmp/counts.txt > /tmp/positions.txt; wc -l /tmp/many.txt /tmp/positions.txt | head -2; cut -d' ' -f1,2 /tmp/positions.txt | sort | uniq -c | tr '\n' ';'; echo
for bits in 22 24; do
  echo "== 2^$bits entries: 16 bytes each in C++, 8 in Blood and in its C++ twin"
  /tmp/cpp /tmp/positions.txt $bits > /tmp/a
  /tmp/blood-exact /tmp/positions.txt $bits > /tmp/c
  /tmp/twin /tmp/positions.txt $bits > /tmp/e
  /tmp/twin-clang /tmp/positions.txt $bits > /tmp/f
  /tmp/twin-old /tmp/positions.txt $bits > /tmp/g
  /tmp/blood-exact /tmp/positions.txt $bits > /tmp/c2
  /tmp/twin /tmp/positions.txt $bits > /tmp/e2
  python3 lab/compare.py cpp=/tmp/a blood=/tmp/c blood-again=/tmp/c2 twin-gcc=/tmp/e twin-gcc-again=/tmp/e2 twin-clang=/tmp/f twin-gcc-old-cpu=/tmp/g
done
/tmp/cpp-new /tmp/positions.txt 22 > /tmp/b; /tmp/blood-exact /tmp/positions.txt 23 > /tmp/d
python3 lab/compare.py cpp-new-cpu=/tmp/b blood-same-bytes=/tmp/d | tail -3
cmp <(cut -d' ' -f1-5 /tmp/c) <(cut -d' ' -f1-5 /tmp/e) && echo "Blood and its twin: the same moves, outcomes, positions and table hits"

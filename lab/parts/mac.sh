# The two pairs on an Apple M1, one process alone. The C++ is built as the Darwin job of CI builds it.
export BLOOD_CC=$(xcrun -f clang); unset BLOOD_WASM_LD
sw_vers | tr '\n' ' '; clang++ --version | head -1
printf 'Workspace {\n    members: ["search", "exactbench", "turnbench"]\n    toolchain: "0.0.21"\n}\n' > lab/ws/workspace.blood
clang++ -std=c++20 -O3 -o /tmp/cpp lab/cpp/exact_bench.cpp && clang++ -std=c++20 -O3 -o /tmp/twin lab/cpp/exact_twin.cpp && clang++ -std=c++20 -O3 -o /tmp/turn lab/cpp/turn_bench.cpp || exit 1
(cd lab/ws && blood check 2>&1 | tail -3 && blood build exactbench.main -o /tmp/blood-exact 2>&1 | tail -3 && blood build turnbench.main -o /tmp/blood-turn 2>&1 | tail -3)
python3 lab/positions.py > /tmp/many.txt
/tmp/twin /tmp/many.txt 22 30000001 > /tmp/counts.txt
python3 lab/positions.py /tmp/many.txt /tmp/counts.txt > /tmp/positions.txt; wc -l /tmp/positions.txt
for bits in 22 24; do
  /tmp/cpp /tmp/positions.txt $bits > /tmp/a; /tmp/blood-exact /tmp/positions.txt $bits > /tmp/c; /tmp/twin /tmp/positions.txt $bits > /tmp/e
  /tmp/blood-exact /tmp/positions.txt $bits > /tmp/c2; /tmp/twin /tmp/positions.txt $bits > /tmp/e2
  echo "== 2^$bits entries"; python3 lab/compare.py cpp=/tmp/a blood=/tmp/c blood-again=/tmp/c2 twin-clang=/tmp/e twin-clang-again=/tmp/e2
done
for size in "6 7" "6 6" "5 7"; do for round in 1 2; do echo "- $size"; /tmp/turn $size 500; /tmp/blood-turn $size 500; done; done

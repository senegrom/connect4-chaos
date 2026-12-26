# What the layer solvers need: shared memory, large files, checks, sanitizers.
if [ "$(uname -m)" = x86_64 ]; then ARCH=-march=x86-64-v3; else ARCH=-march=armv8.2-a+dotprod; fi
g++ -std=c++20 -O3 -pthread $ARCH -o /tmp/big lab/cpp/big_bench.cpp
sed -i 's/"exactbench"/"bigbench"/' lab/ws/workspace.blood; sed -i 's/"search", //' lab/ws/workspace.blood
cat lab/ws/workspace.blood; df -h /tmp | tail -1
(cd lab/ws && (blood check bigbench 2>&1 | tail -60 | cut -c1-400) && blood build bigbench.main -o /tmp/blood-big 2>&1 | tail -30 | cut -c1-300)
echo "- small, then large"; /tmp/blood-big atomics 64 2000000 4; /tmp/big atomics 64 2000000 4
for round in 1 2; do /usr/bin/time -f "%M KB at most, %e s" /tmp/blood-big atomics 11000 40000000 4; /usr/bin/time -f "%M KB at most, %e s" /tmp/big atomics 11000 40000000 4; done
/tmp/blood-big atomics 4096 40000000 1; /tmp/big atomics 4096 40000000 1
echo "- a file of 6 GB"; /tmp/blood-big file /tmp/x.bin 6144; rm -f /tmp/x.bin; /tmp/big file /tmp/x.bin 6144; rm -f /tmp/x.bin
echo "- checks in a release build"
for what in "index 2" "index 3" "overflow 0" "overflow 1" "shift 63" "shift 64"; do /tmp/blood-big $what 2>&1 | head -4 | cut -c1-200; echo "  $what: exit ${PIPESTATUS[0]}"; done
echo "- a data race"
sed -i 's/"bigbench"/"bigbench", "racebench"/' lab/ws/workspace.blood
(cd lab/ws && blood check racebench 2>&1 | head -20 | cut -c1-400)
echo "- ThreadSanitizer"
(cd lab/ws && blood build bigbench.main --tsan -o /tmp/blood-tsan 2>&1 | tail -12 | cut -c1-400)
[ -x /tmp/blood-tsan ] && BLOOD_RT_NOCACHE=1 /tmp/blood-tsan atomics 16 200000 4 2>&1 | head -30 | cut -c1-200
nm /tmp/blood-tsan 2>/dev/null | grep -c __tsan_
(cd lab/ws && blood build -h 2>&1 | grep -E -i "san|opt|lto|pgo|cpu" | cut -c1-200)

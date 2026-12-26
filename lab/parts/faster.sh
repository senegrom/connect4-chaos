# Is there anything in the table solver for a better algorithm, in C++ as it is? The counts have to stay the same.
set -e
if [ "$(uname -m)" = x86_64 ]; then ARCH=-march=x86-64-v3; else ARCH=-march=armv8.2-a+dotprod; fi
python3 lab/cpp/fast_turns.py native /tmp/native-fast
sed "s#../../native/#/tmp/native-fast/#" lab/cpp/paired_parts.cpp > /tmp/paired_parts_fast.cpp
g++ -std=c++20 -O3 -pthread -o /tmp/paired native/perfect-chaos-paired.cpp
g++ -std=c++20 -O3 -pthread $ARCH -o /tmp/paired-cpu native/perfect-chaos-paired.cpp
g++ -std=c++20 -O3 -pthread $ARCH -o /tmp/paired-turns /tmp/native-fast/perfect-chaos-paired.cpp
g++ -std=c++20 -O3 -pthread $ARCH -o /tmp/parts-fast /tmp/paired_parts_fast.cpp
/tmp/parts-fast 6 6 18 10
for round in 1 2; do for program in paired paired-cpu paired-turns; do
  rm -rf /tmp/t; mkdir -p /tmp/t; echo "$program, 1 thread: $(/tmp/$program --rows 4 --columns 5 --connect 4 --threads 1 --output /tmp/t)"
done; done
for program in paired paired-cpu paired-turns; do rm -rf /tmp/t; mkdir -p /tmp/t; echo "$program, 4 threads: $(/tmp/$program --rows 5 --columns 5 --connect 4 --threads 4 --output /tmp/t)"; done
if [ "$(uname -m)" = x86_64 ]; then
  echo "- an array of 40 GB, most of it never touched"
  sudo sysctl -qw vm.overcommit_memory=1
  (cd lab/ws && printf 'Workspace {\n    members: ["bigbench"]\n    toolchain: "0.0.21"\n}\n' > workspace.blood && blood build bigbench.main -o /tmp/blood-big 2>&1 | tail -3)
  /tmp/blood-big atomics 40000 200000 4
fi

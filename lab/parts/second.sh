# The page's own Chaos solver, in Blood, on whole boards: does it find what the C++ solvers found, and how fast?
printf 'Workspace {\n    members: ["search", "tablebench"]\n    toolchain: "0.0.21"\n}\n' > lab/ws/workspace.blood
(cd lab/ws && (blood check tablebench 2>&1 | tail -40 | cut -c1-300) && blood build tablebench.main -o /tmp/blood-table 2>&1 | tail -5 | cut -c1-300)
g++ -std=c++20 -O3 -pthread -o /tmp/complete native/perfect-chaos-complete.cpp
time="/usr/bin/time -f %MKB_at_most"
$time /tmp/blood-table 4 4 3 40000; $time /tmp/blood-table 4 4 4 250000
for connect in 3 4 5; do
  most=$([ $connect = 5 ] && echo 18700000 || echo 8400000)
  $time /tmp/blood-table 4 5 $connect $most
  $time /tmp/complete --rows 4 --columns 5 --connect $connect --threads 1 | cut -c1-260
done
$time /tmp/blood-table 5 5 3 3100000; $time /tmp/blood-table 5 5 4 99000000
$time /tmp/complete --rows 5 --columns 5 --connect 4 --threads 4 | cut -c1-260
$time /tmp/blood-table 4 6 4 164000000; echo "4x6: exit $?"

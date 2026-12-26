#!/usr/bin/env bash
# The parts of the measurement, by machine: see lab/parts/.
set -u
export BLOOD_QUERY_V2_COLD=1
uname -srm; nproc; free -g 2>/dev/null | head -2 | tail -1
grep -m1 "model name" /proc/cpuinfo || lscpu 2>/dev/null | grep -E "Model name|Vendor" | head -2 || sysctl -n machdep.cpu.brand_string
g++ --version | head -1; ${BLOOD_CC:-clang} --version | head -1
mkdir -p lab/ws/search && cp search/*.blood lab/ws/search/ && rm -f lab/ws/search/*_tests.blood lab/ws/search/workspace.blood
source lab/parts/${PART}.sh

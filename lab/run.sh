#!/usr/bin/env bash
set -uo pipefail
echo "PART $PART on $(uname -m), $(nproc) processors, $(free -m | awk 'NR==2 {print $2}') MB, node $(node --version)"
lscpu | grep -E 'Model name|Thread|L2 cache|L3 cache'
[ -x /usr/bin/time ] || sudo apt-get install -y time > /dev/null
node lab/patch.mjs hook
timed() { local start=$SECONDS; /usr/bin/time -f 'MEASURED %e s wall, %U s user, %S s system, %M KB at most' "$@"; local code=$?; echo "exit $code after $((SECONDS - start)) s: ${*:0:9}"; }
profile() { local folder; folder=$(mktemp -d); local count=$1 group=$2; shift 2; timed node --cpu-prof --cpu-prof-dir="$folder" "$@"; node lab/profile-summary.mjs "$folder" "$count" "$group"; }
source "lab/part-$PART.sh"

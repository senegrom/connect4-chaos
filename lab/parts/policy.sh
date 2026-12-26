# How long the classic generator takes for a board, if it ever has to run again. Four at once, so the times are rough.
g++ -std=c++20 -O3 -o /tmp/policy native/perfect-classic-policy.cpp
one() { local start=$(date +%s); timeout 1200 /tmp/policy generate --rows $1 --columns $2 --role $3 --handoff-remaining 24 --output /tmp/$1x$2-$3.bin > /tmp/$1x$2-$3.log 2>&1
  local code=$?; echo "$1x$2 role $3: exit $code after $(( $(date +%s) - start )) s, $(grep -o -E '"(entryCount|closureStates|nodes|elapsedMs)":[0-9]+' /tmp/$1x$2-$3.log | tr '\n' ' ') $(cmp /tmp/$1x$2-$3.bin data/perfect-classic/$1x$2-c4-role$3.bin > /dev/null 2>&1 && echo the committed file, byte for byte)"; }
one 5 6 1 & one 5 6 2 & one 6 5 1 & one 6 5 2 & wait
one 5 7 1 & one 5 7 2 & one 7 5 1 & one 6 6 1 & wait

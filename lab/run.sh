#!/usr/bin/env bash
# The measurements of one machine; JOB says which.
set -u
uname -sm; (grep -m1 'model name' /proc/cpuinfo || lscpu 2>/dev/null | grep -m1 'Model name' || sysctl -n machdep.cpu.brand_string) 2>/dev/null; node --version
mkdir -p person && cp -r src person/src
LIVE=https://senegrom.github.io/connect4-chaos/
case "$JOB" in
  node)
    echo "== the profiler's word on the same share"
    for group in 'classic67 hard' 'classic67 brutal' 'classic67 perfect' 'classicOther brutal' 'chaos67 medium' 'chaos67 brutal' 'chaosOther brutal'; do
      rm -rf prof; node --cpu-prof --cpu-prof-dir=prof --cpu-prof-interval=100 lab/moves.mjs src 500 7 "$group" | cut -c1-330; node lab/profile.mjs prof
    done
    echo "== the steps once more, base64 with a plain loop too"; node lab/start.mjs 9 | head -1
    ;;
  page)
    bash scripts/build-site.sh _site > /dev/null && node lab/site.mjs _site _site_lab && node lab/site.mjs _site _site_early early
    for i in 1 2 3; do for kind in chaos classic; do echo "look $kind"; python lab/live-look.py $LIVE "$ENGINE" look.png $kind; done; done
    ONLY='chaos brutal,classic perfect' python lab/page.py first "$ENGINE" 7 lab=_site_lab early=_site_early
    ISOLATED=1 python lab/page.py turns "$ENGINE" 4 _site_lab
    python lab/page.py steps "$ENGINE" 7 _site_lab | head -2
    ;;
  load)
    bash scripts/build-site.sh _site > /dev/null && node lab/site.mjs _site _site_lab
    for engine in chromium webkit; do
      echo "== $engine, nothing else running"; ONLY='chaos brutal' python lab/page.py first $engine 5 lab=_site_lab live=$LIVE
      echo "== $engine, six busy programs for every core"
      busy=(); for i in $(seq 1 $((6 * $(nproc)))); do (while :; do :; done) & busy+=($!); done
      ONLY='chaos brutal' python lab/page.py first $engine 5 lab=_site_lab live=$LIVE
      for i in 1 2; do python lab/live-look.py $LIVE $engine look.png chaos; done
      kill "${busy[@]}"; wait "${busy[@]}" 2> /dev/null
    done
    ;;
esac
